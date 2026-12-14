#!/usr/bin/env python3
"""Smoke and parity tests for rollout_protocol.py and policy_server.py."""

from __future__ import annotations

import ast
import socket
import sys
import threading
import unittest
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import (
    DiffusionPolicy,
    _make_noise_scheduler,
)
from lerobot.policies.factory import make_pre_post_processors

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rollout_protocol as proto  # noqa: E402
from policy_server import DEFAULT_CHECKPOINT, PolicyEngine, run_server  # noqa: E402


class TestRolloutProtocol(unittest.TestCase):
    def test_no_pickle_or_ml_imports(self) -> None:
        tree = ast.parse((REPO_ROOT / "rollout_protocol.py").read_text())
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        for forbidden in ("pickle", "torch", "lerobot"):
            self.assertNotIn(forbidden, imported)

    def test_observation_round_trip_and_non_contiguous_slice(self) -> None:
        rng = np.random.default_rng(123)
        ctx = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        wrist_bgr = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        wrist_rgb_view = wrist_bgr[:, :, ::-1]  # non-C-contiguous view
        self.assertFalse(wrist_rgb_view.flags["C_CONTIGUOUS"])
        state = rng.normal(size=(7,)).astype(np.float32)

        header, payload = proto.pack_observation(
            ctx, wrist_rgb_view, state, cmd="OBSERVE", step=5
        )
        self.assertEqual(header["cmd"], "OBSERVE")
        self.assertEqual(header["step"], 5)
        self.assertEqual(len(payload), proto.OBS_PAYLOAD_NBYTES)

        u_ctx, u_wrist, u_state = proto.unpack_observation(header, payload)
        self.assertEqual(u_ctx.shape, (200, 320, 3))
        self.assertEqual(u_ctx.dtype, np.uint8)
        self.assertTrue(u_ctx.flags["C_CONTIGUOUS"])
        self.assertTrue(u_ctx.flags["WRITEABLE"])

        self.assertEqual(u_wrist.shape, (200, 320, 3))
        self.assertEqual(u_wrist.dtype, np.uint8)
        self.assertTrue(u_wrist.flags["C_CONTIGUOUS"])
        self.assertTrue(u_wrist.flags["WRITEABLE"])

        self.assertEqual(u_state.shape, (7,))
        self.assertEqual(u_state.dtype, np.float32)
        self.assertTrue(u_state.flags["C_CONTIGUOUS"])
        self.assertTrue(u_state.flags["WRITEABLE"])

        np.testing.assert_array_equal(u_ctx, ctx)
        np.testing.assert_array_equal(u_wrist, wrist_rgb_view)
        np.testing.assert_array_equal(u_state, state)

    def test_observation_validation_errors(self) -> None:
        valid_img = np.zeros((200, 320, 3), dtype=np.uint8)
        valid_state = np.zeros((7,), dtype=np.float32)

        with self.assertRaises(ValueError):
            proto.pack_observation(np.zeros((3, 200, 320), dtype=np.uint8), valid_img, valid_state)
        with self.assertRaises(ValueError):
            proto.pack_observation(valid_img, np.zeros((200, 320, 3), dtype=np.float32), valid_state)
        with self.assertRaises(ValueError):
            proto.pack_observation(valid_img, valid_img, np.zeros((7,), dtype=np.float64))
        with self.assertRaises(ValueError):
            proto.pack_observation(valid_img, valid_img, np.zeros((6,), dtype=np.float32))

        header, payload = proto.pack_observation(valid_img, valid_img, valid_state)
        with self.assertRaises(ValueError):
            proto.unpack_observation(header, payload[:-1])
        bad_header = dict(header, context_shape=[240, 320, 3])
        with self.assertRaises(ValueError):
            proto.unpack_observation(bad_header, payload)

    def test_actions_round_trip_and_validation(self) -> None:
        actions = np.linspace(-1.0, 1.0, 56, dtype=np.float32).reshape(8, 7)
        payload = proto.pack_actions(actions)
        self.assertEqual(len(payload), proto.ACTION_NBYTES)

        unpacked = proto.unpack_actions(payload)
        self.assertEqual(unpacked.shape, (8, 7))
        self.assertEqual(unpacked.dtype, np.float32)
        self.assertTrue(unpacked.flags["C_CONTIGUOUS"])
        self.assertTrue(unpacked.flags["WRITEABLE"])
        np.testing.assert_array_equal(unpacked, actions)

        with self.assertRaises(ValueError):
            proto.pack_actions(np.zeros((8, 6), dtype=np.float32))
        with self.assertRaises(ValueError):
            proto.pack_actions(np.zeros((8, 7), dtype=np.float64))
        with self.assertRaises(ValueError):
            proto.unpack_actions(payload[:-4])

    def test_socket_framing_and_guards(self) -> None:
        s1, s2 = socket.socketpair()
        try:
            ctx = np.full((200, 320, 3), 42, dtype=np.uint8)
            wrist = np.full((200, 320, 3), 99, dtype=np.uint8)
            state = np.arange(7, dtype=np.float32)
            header, payload = proto.pack_observation(ctx, wrist, state, cmd="PREDICT", step=0)

            # Send in a thread so a 384 KB payload does not block on AF_UNIX SO_SNDBUF.
            send_exc: list[BaseException] = []

            def _sender() -> None:
                try:
                    proto.send_message(s1, header, payload)
                except BaseException as exc:  # pragma: no cover
                    send_exc.append(exc)

            t = threading.Thread(target=_sender)
            t.start()
            r_header, r_payload = proto.recv_message(s2)
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(send_exc, [])
            self.assertEqual(r_header, header)
            self.assertEqual(r_payload, payload)

            # Frame size guard on send
            with self.assertRaises(ValueError):
                proto.send_message(s1, {"cmd": "PING"}, b"x" * (proto.MAX_FRAME_BYTES + 1))

            # Truncated mid-frame raises ConnectionError
            s1.sendall(b"\x00\x00\x01\x00partial")
            s1.close()
            with self.assertRaises(ConnectionError):
                proto.recv_message(s2)
        finally:
            s1.close()
            s2.close()

        # Clean EOF when peer closes before next frame
        s3, s4 = socket.socketpair()
        try:
            s3.close()
            with self.assertRaises(EOFError):
                proto.recv_message(s4)
        finally:
            s3.close()
            s4.close()


class TestPolicyEngineDirect(unittest.TestCase):
    engine: PolicyEngine
    device: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = "mps" if torch.backends.mps.is_available() else "cpu"
        cls.engine = PolicyEngine(
            checkpoint=DEFAULT_CHECKPOINT,
            device=cls.device,
            num_inference_steps=10,
            warmup_runs=1,
            seed=42,
        )

    def test_ping_reset_observe_predict_and_error(self) -> None:
        rng = np.random.default_rng(7)
        ctx0 = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        wrist0 = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        state0 = np.zeros((7,), dtype=np.float32)

        ctx1 = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        wrist1 = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        state1 = np.ones((7,), dtype=np.float32) * 0.1

        # PING
        resp_h, resp_p = self.engine.handle_request({"cmd": "PING"}, b"")
        self.assertTrue(resp_h["ok"])
        self.assertEqual(resp_h["cmd"], "PING")
        self.assertEqual(resp_h["device"], self.device)
        self.assertEqual(resp_h["num_inference_steps"], 10)
        self.assertEqual(resp_h["n_obs_steps"], 2)
        self.assertEqual(resp_h["n_action_steps"], 8)
        self.assertEqual(resp_p, b"")

        # RESET
        resp_h, resp_p = self.engine.handle_request({"cmd": "RESET", "seed": 42}, b"")
        self.assertEqual(resp_h, {"ok": True, "cmd": "RESET"})
        self.assertEqual(len(self.engine.obs_history), 0)

        # OBSERVE frame 0 -> duplicates to history_len=2 without running diffusion
        h0, p0 = proto.pack_observation(ctx0, wrist0, state0, cmd="OBSERVE", step=0)
        resp_h, resp_p = self.engine.handle_request(h0, p0)
        self.assertTrue(resp_h["ok"])
        self.assertEqual(resp_h["cmd"], "OBSERVE")
        self.assertEqual(resp_h["history_len"], 2)
        self.assertGreaterEqual(resp_h["preprocess_ms"], 0.0)
        self.assertEqual(resp_p, b"")
        self.assertTrue(
            torch.equal(self.engine.obs_history[0][1], self.engine.obs_history[1][1])
        )

        # OBSERVE frame 1 -> distinct entries, history_len=2
        h1, p1 = proto.pack_observation(ctx1, wrist1, state1, cmd="OBSERVE", step=1)
        resp_h, _ = self.engine.handle_request(h1, p1)
        self.assertTrue(resp_h["ok"])
        self.assertEqual(resp_h["history_len"], 2)
        self.assertFalse(
            torch.equal(self.engine.obs_history[0][1], self.engine.obs_history[1][1])
        )

        # PREDICT frame 2
        h2, p2 = proto.pack_observation(ctx1, wrist1, state1, cmd="PREDICT", step=2)
        resp_h, resp_p = self.engine.handle_request(h2, p2)
        self.assertTrue(resp_h["ok"])
        self.assertEqual(resp_h["cmd"], "PREDICT")
        self.assertEqual(resp_h["shape"], [8, 7])
        self.assertEqual(resp_h["history_len"], 2)
        self.assertGreater(resp_h["infer_ms"], 0.0)
        self.assertGreaterEqual(resp_h["total_ms"], resp_h["infer_ms"])
        actions = proto.unpack_actions(resp_p)
        self.assertEqual(actions.shape, (8, 7))
        self.assertTrue(np.isfinite(actions).all())

        # Invalid command returns ok=False without crashing
        resp_h, resp_p = self.engine.handle_request({"cmd": "BOGUS"}, b"")
        self.assertFalse(resp_h["ok"])
        self.assertIn("error", resp_h)
        self.assertEqual(resp_p, b"")

    def test_parity_with_select_action_on_episode_14(self) -> None:
        dataset_root = REPO_ROOT / "first_dataset"
        if not dataset_root.is_dir():
            self.skipTest("first_dataset not present")

        ds = LeRobotDataset(
            repo_id="local/sockball_bowl_20261212",
            root=str(dataset_root),
            video_backend="pyav",
        )
        ep_meta = ds.meta.episodes[14]
        start_idx = int(ep_meta["dataset_from_index"])

        ref_policy = DiffusionPolicy.from_pretrained(str(DEFAULT_CHECKPOINT))
        ref_policy.eval()
        ref_policy.to(self.device)
        cfg = ref_policy.config
        ref_policy.diffusion.noise_scheduler = _make_noise_scheduler(
            "DDIM",
            num_train_timesteps=cfg.num_train_timesteps,
            beta_start=cfg.beta_start,
            beta_end=cfg.beta_end,
            beta_schedule=cfg.beta_schedule,
            clip_sample=cfg.clip_sample,
            clip_sample_range=cfg.clip_sample_range,
            prediction_type=cfg.prediction_type,
        )
        ref_policy.diffusion.num_inference_steps = 10
        ref_pre, ref_post = make_pre_post_processors(
            policy_cfg=ref_policy.config,
            pretrained_path=str(DEFAULT_CHECKPOINT),
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )

        frames_tensor = []
        frames_wire = []
        for offset in range(9):
            sample = ds[start_idx + offset]
            obs = {
                "observation.images.context": sample["observation.images.context"],
                "observation.images.wrist": sample["observation.images.wrist"],
                "observation.state": sample["observation.state"],
            }
            frames_tensor.append(obs)
            ctx_u8 = np.clip(
                np.round(obs["observation.images.context"].permute(1, 2, 0).numpy() * 255.0),
                0,
                255,
            ).astype(np.uint8)
            wrist_u8 = np.clip(
                np.round(obs["observation.images.wrist"].permute(1, 2, 0).numpy() * 255.0),
                0,
                255,
            ).astype(np.uint8)
            state_f32 = obs["observation.state"].numpy().astype(np.float32)
            frames_wire.append((ctx_u8, wrist_u8, state_f32))

        torch.manual_seed(42)
        np.random.seed(42)
        ref_policy.reset()
        ref_actions = []
        for step in range(16):
            obs = frames_tensor[min(step, 8)]
            batch = ref_pre(obs)
            with torch.no_grad():
                action_norm = ref_policy.select_action(batch)
            action = ref_post(action_norm).squeeze(0).cpu().numpy()
            ref_actions.append(action)
        ref_arr = np.stack(ref_actions, axis=0)

        resp_h, _ = self.engine.handle_request({"cmd": "RESET", "seed": 42}, b"")
        self.assertTrue(resp_h["ok"])

        h0, p0 = proto.pack_observation(*frames_wire[0], cmd="PREDICT", step=0)
        resp_h, resp_p = self.engine.handle_request(h0, p0)
        self.assertTrue(resp_h["ok"])
        tcp_chunk0 = proto.unpack_actions(resp_p)

        for step in range(1, 8):
            hs, ps = proto.pack_observation(*frames_wire[step], cmd="OBSERVE", step=step)
            resp_h, _ = self.engine.handle_request(hs, ps)
            self.assertTrue(resp_h["ok"])

        h8, p8 = proto.pack_observation(*frames_wire[8], cmd="PREDICT", step=8)
        resp_h, resp_p = self.engine.handle_request(h8, p8)
        self.assertTrue(resp_h["ok"])
        tcp_chunk1 = proto.unpack_actions(resp_p)

        max_diff_0 = float(np.max(np.abs(tcp_chunk0 - ref_arr[:8])))
        max_diff_1 = float(np.max(np.abs(tcp_chunk1 - ref_arr[8:16])))
        self.assertLess(max_diff_0, 1e-3, f"Chunk 0 parity diff too large: {max_diff_0}")
        self.assertLess(max_diff_1, 1e-3, f"Chunk 1 parity diff too large: {max_diff_1}")


class TestPolicyServerTCP(unittest.TestCase):
    engine: PolicyEngine
    device: str
    stop_event: threading.Event
    server_thread: threading.Thread
    port: int

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = "mps" if torch.backends.mps.is_available() else "cpu"
        cls.engine = PolicyEngine(
            checkpoint=DEFAULT_CHECKPOINT,
            device=cls.device,
            num_inference_steps=10,
            warmup_runs=1,
            seed=42,
        )
        cls.stop_event = threading.Event()
        ready_event = threading.Event()
        bound_port_holder: list[int] = []

        def on_ready(addr: tuple[str, int]) -> None:
            bound_port_holder.append(addr[1])
            ready_event.set()

        cls.server_thread = threading.Thread(
            target=run_server,
            kwargs={
                "engine": cls.engine,
                "host": "127.0.0.1",
                "port": 0,
                "stop_event": cls.stop_event,
                "ready_callback": on_ready,
            },
            daemon=True,
        )
        cls.server_thread.start()
        assert ready_event.wait(timeout=10.0), "Server failed to bind in time"
        cls.port = bound_port_holder[0]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stop_event.set()
        cls.server_thread.join(timeout=5.0)

    def test_tcp_loopback_roundtrip_and_reconnect_reset(self) -> None:
        rng = np.random.default_rng(11)
        ctx = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        wrist = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        state = np.zeros((7,), dtype=np.float32)

        with socket.create_connection(("127.0.0.1", self.port), timeout=15.0) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            proto.send_message(sock, {"cmd": "PING"})
            resp_h, _ = proto.recv_message(sock)
            self.assertTrue(resp_h["ok"])
            self.assertEqual(resp_h["cmd"], "PING")

            proto.send_message(sock, {"cmd": "RESET", "seed": 42})
            resp_h, _ = proto.recv_message(sock)
            self.assertTrue(resp_h["ok"])

            h_obs, p_obs = proto.pack_observation(ctx, wrist, state, cmd="OBSERVE", step=0)
            proto.send_message(sock, h_obs, p_obs)
            resp_h, _ = proto.recv_message(sock)
            self.assertTrue(resp_h["ok"])
            self.assertEqual(resp_h["history_len"], 2)

            h_pred, p_pred = proto.pack_observation(ctx, wrist, state, cmd="PREDICT", step=1)
            proto.send_message(sock, h_pred, p_pred)
            resp_h, resp_p = proto.recv_message(sock)
            self.assertTrue(resp_h["ok"])
            actions = proto.unpack_actions(resp_p)
            self.assertEqual(actions.shape, (8, 7))
            self.assertTrue(np.isfinite(actions).all())

            # Invalid command stays alive
            proto.send_message(sock, {"cmd": "INVALID"})
            resp_h, _ = proto.recv_message(sock)
            self.assertFalse(resp_h["ok"])

        # Reconnect after disconnect: server resets obs_history cleanly
        with socket.create_connection(("127.0.0.1", self.port), timeout=15.0) as sock2:
            proto.send_message(sock2, {"cmd": "PING"})
            resp_h, _ = proto.recv_message(sock2)
            self.assertTrue(resp_h["ok"])
            self.assertEqual(len(self.engine.obs_history), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
