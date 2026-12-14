#!/usr/bin/env python3
"""Unit tests for rollout/piper_safety.py and rollout/rollout_client.py.

Hardware-free: runs on both Mac (.venv) and Jetson (orbbec_env).
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_CANDIDATE_ROOTS = [
    _THIS_DIR,
    _THIS_DIR.parent,
    _THIS_DIR.parent / "rollout",
]
for _p in _CANDIDATE_ROOTS:
    _s = str(_p)
    if _p.is_dir() and _s not in sys.path:
        sys.path.insert(0, _s)

import rollout_protocol as proto  # noqa: E402
import piper_safety as ps  # noqa: E402
import rollout_client as rc  # noqa: E402


REAL_IP_LINK_CAN0_UP = """\
2: can0: <NOARP,UP,LOWER_UP,ECHO> mtu 16 qdisc pfifo_fast state UP mode DEFAULT group default qlen 10
    link/can  promiscuity 0 minmtu 0 maxmtu 0 
    can state ERROR-ACTIVE restart-ms 0 
\t  bitrate 1000000 sample-point 0.750 
\t  tq 62 prop-seg 5 phase-seg1 6 phase-seg2 4 sjw 1
\t  gs_usb: tseg1 1..16 tseg2 1..8 sjw 1..4 brp 1..1024 brp-inc 1
"""


class _PiperSpy:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def MotionCtrl_2(self, *args) -> None:
        self.calls.append(("MotionCtrl_2", args))

    def JointCtrl(self, *args) -> None:
        self.calls.append(("JointCtrl", args))

    def GripperCtrl(self, *args) -> None:
        self.calls.append(("GripperCtrl", args))

    def MotionCtrl_1(self, *args) -> None:
        self.calls.append(("MotionCtrl_1", args))


class TestUnitConversions(unittest.TestCase):
    def test_round_trip_policy_piper(self) -> None:
        joints_deg = np.array([-30.0, 45.0, -60.0, 10.5, 25.0, 72.0], dtype=np.float64)
        gripper_mm = 87.5
        vec = ps.piper_deg_mm_to_policy(joints_deg, gripper_mm)
        self.assertEqual(vec.shape, (7,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(vec.flags["C_CONTIGUOUS"])

        out_deg, out_mm = ps.policy_to_piper_deg_mm(vec)
        np.testing.assert_allclose(out_deg, joints_deg, atol=1e-4)
        self.assertAlmostEqual(out_mm, gripper_mm, places=3)

    def test_sdk_integer_conversions(self) -> None:
        mdeg = ps.deg_to_sdk_mdeg(np.array([1.2346, -2.5, 0.0, 10.0, -70.0, 120.0]))
        self.assertEqual(mdeg, [1235, -2500, 0, 10000, -70000, 120000])
        self.assertEqual(ps.mm_to_sdk_um(99.2346), 99235)

    def test_non_finite_and_shape_errors(self) -> None:
        with self.assertRaises(ps.SafetyViolation):
            ps.policy_to_piper_deg_mm(np.array([0, 0, 0, 0, 0, 0, np.nan]))
        with self.assertRaises(ps.SafetyViolation):
            ps.policy_to_piper_deg_mm(np.array([np.inf, 0, 0, 0, 0, 0, 0]))
        with self.assertRaises(ps.SafetyViolation):
            ps.policy_to_piper_deg_mm(np.zeros(6))


class TestCANDiscovery(unittest.TestCase):
    def _make_can_sysfs(self, root: Path, mapping: dict[str, str]) -> None:
        for iface, content in mapping.items():
            uevent = root / iface / "device" / "uevent"
            uevent.parent.mkdir(parents=True, exist_ok=True)
            uevent.write_text(content, encoding="utf-8")

    def test_discover_gs_usb_swapped_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            net = Path(tmp)
            self._make_can_sysfs(
                net,
                {
                    "can0": "DRIVER=mttcan\nOF_NAME=mttcan\n",
                    "can1": "DEVTYPE=usb_interface\nDRIVER=gs_usb\nPRODUCT=1d50/606f/0\n",
                },
            )
            self.assertEqual(ps.find_gs_usb_can_interfaces(net), ["can1"])

            def fake_run(cmd, **_kwargs):
                self.assertEqual(cmd, ["ip", "-details", "link", "show", "can1"])
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=REAL_IP_LINK_CAN0_UP.replace("can0:", "can1:"), stderr=""
                )

            iface, info = ps.discover_and_verify_can(net_root=net, runner=fake_run)
            self.assertEqual(iface, "can1")
            self.assertTrue(info["is_up"])
            self.assertEqual(info["bitrate"], 1_000_000)
            self.assertFalse(info["listen_only_on"])

    def test_discover_errors_when_missing_or_ambiguous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            net = Path(tmp)
            self._make_can_sysfs(net, {"can0": "DRIVER=mttcan\n"})
            with self.assertRaises(RuntimeError):
                ps.discover_and_verify_can(net_root=net)

        with tempfile.TemporaryDirectory() as tmp:
            net = Path(tmp)
            self._make_can_sysfs(
                net,
                {
                    "can0": "DRIVER=gs_usb\nPRODUCT=1d50/606f/0\n",
                    "can1": "DRIVER=gs_usb\nPRODUCT=1d50/606f/0\n",
                },
            )
            with self.assertRaises(RuntimeError):
                ps.discover_and_verify_can(net_root=net)

    def test_verify_can_link_rejects_bad_states(self) -> None:
        bad_cases = [
            REAL_IP_LINK_CAN0_UP.replace("UP,LOWER_UP,", "").replace("state UP", "state DOWN"),
            REAL_IP_LINK_CAN0_UP.replace("bitrate 1000000", "bitrate 500000"),
            REAL_IP_LINK_CAN0_UP + "\t  listen-only on\n",
        ]
        for bad_out in bad_cases:
            with self.assertRaises(RuntimeError):
                ps.verify_can_link(
                    "can0",
                    runner=lambda cmd, **_kw: subprocess.CompletedProcess(
                        cmd, 0, stdout=bad_out, stderr=""
                    ),
                )


class TestSafetyPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.hw_lo = np.array([-150.0, 0.0, -170.0, -100.0, -70.0, -180.0])
        self.hw_hi = np.array([150.0, 180.0, 0.0, 100.0, 70.0, 180.0])

    def test_j6_conservative_and_excursion_and_dataset_bounds(self) -> None:
        q0 = np.array([10.0, 35.0, -25.0, 0.0, 10.0, 75.0])
        bounds = ps.compute_effective_bounds(
            self.hw_lo,
            self.hw_hi,
            100.0,
            start_q_deg=q0,
            max_excursion_deg=15.0,
            clamp_dataset_bounds=True,
        )
        self.assertGreaterEqual(bounds.lower_deg[5], -120.0)
        self.assertLessEqual(bounds.upper_deg[5], 120.0)
        # Excursion cap intersects with dataset bounds.
        self.assertTrue(np.all(bounds.lower_deg >= q0 - 15.0 - 1e-9))
        self.assertTrue(np.all(bounds.upper_deg <= q0 + 15.0 + 1e-9))
        ds_hi_deg, ds_hi_mm = ps.policy_to_piper_deg_mm(ps.DATASET_ACTION_MAX_RAD_M)
        self.assertTrue(np.all(bounds.upper_deg <= ds_hi_deg + 1e-9))
        self.assertLessEqual(bounds.gripper_max_mm, ds_hi_mm + 1e-9)

    def test_safety_filter_clamps_ramps_and_blocks_low_fk(self) -> None:
        q0 = np.array([0.0, 30.0, -30.0, 0.0, 10.0, 75.0])
        bounds = ps.compute_effective_bounds(self.hw_lo, self.hw_hi, 100.0)

        # Fake FK: height drops below 140mm whenever J2 > 45 deg.
        def fake_fk(q_deg: np.ndarray) -> float:
            return 200.0 - max(0.0, float(q_deg[1]) - 40.0) * 12.0

        filt = ps.SafetyFilter(
            q0,
            bounds,
            flange_height_fn=fake_fk,
            max_speed_deg=15.0,
            max_accel_deg=60.0,
        )

        # Target beyond J6 conservative limit (+150 deg) and gripper > 100mm -> clamped + slewed.
        bad_target = ps.piper_deg_mm_to_policy(np.array([0.0, 30.0, -30.0, 0.0, 10.0, 150.0]), 120.0)
        res = filt.step(bad_target, dt=0.05, measured_deg=q0)
        self.assertTrue(res.clamped)
        self.assertFalse(res.workspace_blocked)
        self.assertEqual(res.gripper_mm, 100.0)
        # In 0.05s at max_accel=60 deg/s^2, max first step is <= 15 * 0.05 = 0.75 deg.
        self.assertLessEqual(abs(res.command_deg[5] - q0[5]), 0.75 + 1e-6)

        # Now command J2 = 60 deg repeatedly until FK hits < 140 mm (around J2=45 deg).
        low_target = ps.piper_deg_mm_to_policy(np.array([0.0, 60.0, -30.0, 0.0, 10.0, 75.0]), 50.0)
        blocked_seen = False
        for _ in range(100):
            r = filt.step(low_target, dt=0.05)
            self.assertGreaterEqual(r.flange_height_mm, 140.0)
            if r.workspace_blocked:
                blocked_seen = True
                self.assertTrue(r.clamped)
                break
        self.assertTrue(blocked_seen)

        # Measured pose below 140 mm raises SafetyViolation.
        with self.assertRaises(ps.SafetyViolation):
            filt.step(low_target, dt=0.05, measured_deg=np.array([0.0, 50.0, -30.0, 0.0, 10.0, 75.0]))

    def test_command_latch_and_stall_guard(self) -> None:
        spy = _PiperSpy()
        latch = ps.CommandLatch(spy, np.zeros(6), speed_percent=100, gripper_mm=50.0)
        self.assertTrue(latch.send(np.array([1.0, 2.0, -3.0, 4.0, 5.0, 60.0]), gripper_mm=80.0))
        self.assertEqual(spy.calls[0], ("MotionCtrl_2", (1, 1, 100, 0)))
        self.assertEqual(spy.calls[1], ("JointCtrl", (1000, 2000, -3000, 4000, 5000, 60000)))
        self.assertEqual(spy.calls[2], ("GripperCtrl", (80000, 500, 1, 0)))

        latch.freeze("fault", measured=np.array([1.5, 2.0, -3.0, 4.0, 5.0, 60.0]), gripper_measured=79.0)
        self.assertTrue(latch.latched)
        self.assertFalse(latch.send(np.ones(6), gripper_mm=10.0))
        # Ensure MotionCtrl_1 (quick-stop) was NEVER called.
        self.assertFalse(any(name == "MotionCtrl_1" for name, _ in spy.calls))
        self.assertEqual(spy.calls[-2], ("JointCtrl", (1500, 2000, -3000, 4000, 5000, 60000)))
        self.assertEqual(spy.calls[-1], ("GripperCtrl", (79000, 500, 1, 0)))

        guard = ps.StallGuard()
        guard.check(np.zeros(6), np.array([10.0, 0, 0, 0, 0, 0]), 0.0)
        guard.check(np.zeros(6), np.array([10.0, 0, 0, 0, 0, 0]), 1.4)
        with self.assertRaises(RuntimeError):
            guard.check(np.zeros(6), np.array([10.0, 0, 0, 0, 0, 0]), 1.6)

    def test_initial_resting_sag_clamp_and_bounded_engage_freeze(self) -> None:
        q0_sag = np.array([6.773, -2.426, 2.223, 0.0, 18.605, 72.574])
        hw_bounds = ps.compute_effective_bounds(self.hw_lo, self.hw_hi, 100.0)
        holding = ps.clamp_initial_resting_pose(q0_sag, hw_bounds.lower_deg, hw_bounds.upper_deg)
        np.testing.assert_allclose(holding, [6.773, 0.0, 0.0, 0.0, 18.605, 72.574])

        # Also works when combined with dataset bounds + excursion cap.
        eff = ps.compute_effective_bounds(
            self.hw_lo,
            self.hw_hi,
            100.0,
            start_q_deg=holding,
            max_excursion_deg=15.0,
            clamp_dataset_bounds=True,
        )
        holding_eff = ps.clamp_initial_resting_pose(q0_sag, eff.lower_deg, eff.upper_deg)
        self.assertTrue(np.all(holding_eff >= eff.lower_deg))
        self.assertTrue(np.all(holding_eff <= eff.upper_deg))

        # Reject >3 deg on J2/J3 and reject any excess on J1/J4/J5/J6.
        with self.assertRaises(ps.SafetyViolation):
            ps.clamp_initial_resting_pose(
                np.array([6.773, -3.1, 0.0, 0.0, 18.605, 72.574]),
                hw_bounds.lower_deg,
                hw_bounds.upper_deg,
            )
        with self.assertRaises(ps.SafetyViolation):
            ps.clamp_initial_resting_pose(
                np.array([6.773, -1.0, 1.0, 0.0, 18.605, 120.5]),
                hw_bounds.lower_deg,
                hw_bounds.upper_deg,
            )

        # engage_piper_control and _freeze_bounded must never send out-of-bounds JointCtrl.
        class _EngageSpy(_PiperSpy):
            def EnableArm(self, _val: int) -> None:
                self.calls.append(("EnableArm", (_val,)))

        class _FeedbackStub:
            def __init__(self) -> None:
                self.n = 0

            def snapshot(self, require_enabled: bool = False, require_can: bool = False):
                self.n += 1
                enabled = self.n >= 2
                if require_enabled and not enabled:
                    raise RuntimeError("not enabled")
                return q0_sag.copy(), enabled

        spy = _EngageSpy()
        fb = _FeedbackStub()
        latch = rc.engage_piper_control(
            piper=spy,
            feedback=fb,
            q0_deg=q0_sag,
            gripper0_mm=50.0,
            speed_percent=100,
            lower_deg=eff.lower_deg,
            upper_deg=eff.upper_deg,
        )
        joint_cmds = [np.array(args, dtype=float) / 1000.0 for name, args in spy.calls if name == "JointCtrl"]
        self.assertGreaterEqual(len(joint_cmds), 2)
        for cmd in joint_cmds:
            self.assertTrue(np.all(cmd >= eff.lower_deg - 1e-3), f"Out-of-bounds low cmd: {cmd}")
            self.assertTrue(np.all(cmd <= eff.upper_deg + 1e-3), f"Out-of-bounds high cmd: {cmd}")

        rc._freeze_bounded(latch, eff, "test stop", measured=q0_sag, gripper_measured=50.0)
        last_joint_cmd = np.array(
            [args for name, args in spy.calls if name == "JointCtrl"][-1], dtype=float
        ) / 1000.0
        self.assertTrue(np.all(last_joint_cmd >= eff.lower_deg - 1e-3))
        self.assertTrue(np.all(last_joint_cmd <= eff.upper_deg + 1e-3))


class TestCameraAndChunkQueue(unittest.TestCase):
    def test_preprocess_bgr_to_rgb_and_staleness(self) -> None:
        # Pure red in BGR is (0, 0, 255) -> in RGB should be (255, 0, 0).
        bgr = np.zeros((800, 1280, 3), dtype=np.uint8)
        bgr[:, :, 2] = 255
        rgb = rc.preprocess_camera_frame(bgr, width=320, height=200)
        self.assertEqual(rgb.shape, (200, 320, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(rgb.flags["C_CONTIGUOUS"])
        self.assertTrue(np.all(rgb[:, :, 0] == 255))
        self.assertTrue(np.all(rgb[:, :, 1:] == 0))

        class _FakeStream:
            def __init__(self):
                self.lock = threading.Lock()
                self.role = "context"
                self.serial = "TEST"
                self.latest = (bgr, 1_000_000_000)

        s = _FakeStream()
        frame, _ = rc.grab_latest_frame(s, max_age_s=0.25, now_ns=1_100_000_000)
        self.assertIs(frame, bgr)
        with self.assertRaises(RuntimeError):
            rc.grab_latest_frame(s, max_age_s=0.25, now_ns=1_400_000_000)

    def test_action_queue_continuous_merge_and_empty_recovery(self) -> None:
        q = rc.ActionQueue()
        c0 = np.stack([np.full(7, float(i), dtype=np.float32) for i in range(8)], axis=0)
        inserted0 = q.merge_chunk(0, c0, current_step=0, rtt_ms=50.0)
        self.assertEqual(inserted0, 8)
        self.assertEqual(q.last_queued_step, 7)

        for s in range(4):
            act, rem, _ = q.pop_step(s)
            self.assertIsNotNone(act)
            self.assertEqual(float(act[0]), float(s))
            self.assertEqual(rem, 7 - s)

        # Queue now has steps 4,5,6,7 (len=4). Prefetch chunk starting at step 3 covers 3..10.
        # Only steps > last_queued_step (8,9,10) must be inserted!
        c1 = np.stack([np.full(7, float(100 + i), dtype=np.float32) for i in range(8)], axis=0)
        inserted1 = q.merge_chunk(3, c1, current_step=4, rtt_ms=55.0)
        self.assertEqual(inserted1, 3)
        self.assertEqual(q.last_queued_step, 10)

        for s in range(4, 8):
            act, _, _ = q.pop_step(s)
            self.assertEqual(float(act[0]), float(s))
        for s, expected in [(8, 105.0), (9, 106.0), (10, 107.0)]:
            act, _, _ = q.pop_step(s)
            self.assertEqual(float(act[0]), expected)

        # Queue is now empty. If a chunk starting at step 9 arrives at current_step=11,
        # steps >= 11 (11..16) are kept.
        c2 = np.stack([np.full(7, float(200 + i), dtype=np.float32) for i in range(8)], axis=0)
        inserted2 = q.merge_chunk(9, c2, current_step=11, rtt_ms=60.0)
        self.assertEqual(inserted2, 6)
        act11, _, _ = q.pop_step(11)
        self.assertEqual(float(act11[0]), 202.0)

    def test_inference_worker_chronological_observe_predict(self) -> None:
        client_sock, server_sock = socket.socketpair()
        received_cmds: list[tuple[str, int]] = []
        server_stop = threading.Event()

        def mock_server() -> None:
            server_sock.settimeout(2.0)
            while not server_stop.is_set():
                try:
                    hdr, payload = proto.recv_message(server_sock)
                except (EOFError, OSError):
                    break
                cmd = hdr["cmd"]
                step = hdr["step"]
                received_cmds.append((cmd, step))
                proto.unpack_observation(hdr, payload)
                if cmd == "PREDICT":
                    chunk = np.stack(
                        [np.full(7, float(step + k), dtype=np.float32) for k in range(8)],
                        axis=0,
                    )
                    proto.send_message(
                        server_sock,
                        {"ok": True, "cmd": "PREDICT", "infer_ms": 5.0},
                        proto.pack_actions(chunk),
                    )
                else:
                    proto.send_message(server_sock, {"ok": True, "cmd": "OBSERVE"}, b"")

        srv_thread = threading.Thread(target=mock_server, daemon=True)
        srv_thread.start()

        q = rc.ActionQueue()
        cur_step = [0]
        stop_evt = threading.Event()
        worker = rc.InferenceWorker(
            client_sock,
            q,
            get_current_step=lambda: cur_step[0],
            prefetch_threshold=4,
            stop_event=stop_evt,
        )
        worker.start()

        try:
            ctx = np.zeros((200, 320, 3), dtype=np.uint8)
            wrist = np.zeros((200, 320, 3), dtype=np.uint8)
            for s in range(12):
                cur_step[0] = s
                state = np.full(7, float(s), dtype=np.float32)
                worker.submit_observation(s, ctx, wrist, state)
                act, _, _ = q.pop_step(s, timeout_s=1.0, stop_event=stop_evt)
                self.assertIsNotNone(act, f"Missing action for step {s}")
                self.assertEqual(float(act[0]), float(s))
                time.sleep(0.01)

            # Give worker a moment to finish any trailing OBSERVE.
            time.sleep(0.05)
            self.assertIsNone(worker.error)
            self.assertEqual([step for _, step in received_cmds], list(range(12)))
            self.assertGreaterEqual(worker.predict_count, 2)
            self.assertGreaterEqual(worker.observe_count, 1)
        finally:
            server_stop.set()
            worker.stop(1.0)
            client_sock.close()
            server_sock.close()
            srv_thread.join(1.0)


class TestCLIDefaultsAndStopFile(unittest.TestCase):
    def test_defaults_and_refuse_execute_if_stop_file_exists(self) -> None:
        args = rc.parse_args([])
        self.assertFalse(args.execute)
        self.assertEqual(args.fps, 15.0)
        self.assertEqual(args.control_hz, 15.0)
        self.assertEqual(args.max_speed_deg, 15.0)
        self.assertEqual(args.min_flange_height_mm, 140.0)

        with tempfile.TemporaryDirectory() as tmp:
            stop_file = Path(tmp) / "STOP"
            stop_file.write_text("stop\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                rc.main(["--execute", "--stop-file", str(stop_file)])
            self.assertIn("stop file already exists", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
