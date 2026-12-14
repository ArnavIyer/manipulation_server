#!/usr/bin/env python3
"""Mac Mini Diffusion Policy TCP inference server for real-robot rollout."""

from __future__ import annotations

import argparse
import logging
import selectors
import signal
import socket
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.policies.diffusion.modeling_diffusion import (
    DiffusionPolicy,
    _make_noise_scheduler,
)
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

from rollout_protocol import (
    ACTION_SHAPE,
    IMAGE_SHAPE,
    STATE_SHAPE,
    pack_actions,
    recv_message,
    send_message,
    unpack_observation,
)

DEFAULT_CHECKPOINT = (
    "/Users/arnav/diffpol/outputs/train/sockball_bowl_dp_all16/"
    "checkpoints/last/pretrained_model"
)
DEFAULT_HOST = "10.10.10.1"
DEFAULT_PORT = 8080
DEFAULT_NUM_INFERENCE_STEPS = 10
DEFAULT_WARMUP_RUNS = 3
DEFAULT_SEED = 42

logger = logging.getLogger("policy_server")


def _default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _image_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Convert ``(H, W, 3)`` uint8 RGB numpy array to ``(3, H, W)`` float32 in ``[0, 1]``."""
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(dtype=torch.float32).div_(255.0)


class PolicyEngine:
    """Wraps DiffusionPolicy, pre/postprocessors, DDIM scheduler, and obs_history."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
        warmup_runs: int = DEFAULT_WARMUP_RUNS,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps', but torch.backends.mps.is_available() is False")
        if num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be > 0, got {num_inference_steps}")
        if warmup_runs < 0:
            raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs}")

        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint}")

        self.device = device
        self.seed = int(seed)

        logger.info("Loading DiffusionPolicy from %s onto device=%s", self.checkpoint, self.device)
        self.policy = DiffusionPolicy.from_pretrained(str(self.checkpoint))
        self.policy.eval()
        self.policy.to(self.device)

        cfg = self.policy.config
        self.policy.diffusion.noise_scheduler = _make_noise_scheduler(
            "DDIM",
            num_train_timesteps=cfg.num_train_timesteps,
            beta_start=cfg.beta_start,
            beta_end=cfg.beta_end,
            beta_schedule=cfg.beta_schedule,
            clip_sample=cfg.clip_sample,
            clip_sample_range=cfg.clip_sample_range,
            prediction_type=cfg.prediction_type,
        )
        self.policy.diffusion.num_inference_steps = int(num_inference_steps)

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=str(self.checkpoint),
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )

        self.n_obs_steps = int(self.policy.config.n_obs_steps)
        self.n_action_steps = int(self.policy.config.n_action_steps)
        self.image_feature_keys = list(self.policy.config.image_features)
        if self.image_feature_keys != [
            "observation.images.context",
            "observation.images.wrist",
        ]:
            raise ValueError(
                f"Unexpected policy.config.image_features={self.image_feature_keys}; "
                "expected ['observation.images.context', 'observation.images.wrist']"
            )

        self.obs_history: deque[tuple[torch.Tensor, torch.Tensor]] = deque(
            maxlen=self.n_obs_steps
        )

        if warmup_runs > 0:
            self._run_warmup(warmup_runs)

        self.reset(seed=self.seed)
        logger.info(
            "PolicyEngine ready: scheduler=%s num_inference_steps=%d n_obs_steps=%d n_action_steps=%d seed=%d",
            type(self.policy.diffusion.noise_scheduler).__name__,
            self.policy.diffusion.num_inference_steps,
            self.n_obs_steps,
            self.n_action_steps,
            self.seed,
        )

    def _run_warmup(self, warmup_runs: int) -> None:
        logger.info("Running %d warmup forward pass(es) on %s...", warmup_runs, self.device)
        dummy_ctx = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
        dummy_wrist = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
        dummy_state = np.zeros(STATE_SHAPE, dtype=np.float32)

        self.reset(seed=None)
        for idx in range(warmup_runs):
            _, metrics = self.predict(dummy_ctx, dummy_wrist, dummy_state)
            logger.info(
                "Warmup %d/%d: infer=%.1f ms total=%.1f ms",
                idx + 1,
                warmup_runs,
                metrics["infer_ms"],
                metrics["total_ms"],
            )
        if self.device == "mps":
            torch.mps.synchronize()
        self.obs_history.clear()

    def reset(self, seed: int | None = None) -> None:
        """Clear observation history and optionally re-seed RNGs."""
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(f"seed must be an integer or None, got {seed!r}")
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.obs_history.clear()

    def observe(
        self,
        context_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state: np.ndarray,
    ) -> tuple[int, float]:
        """Preprocess an observation and push it into ``obs_history`` without running diffusion."""
        t0 = time.perf_counter()
        raw_obs = {
            "observation.images.context": _image_to_tensor(context_rgb),
            "observation.images.wrist": _image_to_tensor(wrist_rgb),
            "observation.state": torch.from_numpy(state),
        }
        batch = self.preprocessor(raw_obs)
        stacked_images = torch.stack(
            [batch[k] for k in self.image_feature_keys], dim=-4
        )  # (1, 2, 3, 200, 320)
        state_tensor = batch[OBS_STATE]  # (1, 7)

        entry = (stacked_images, state_tensor)
        if len(self.obs_history) == 0:
            while len(self.obs_history) < self.n_obs_steps:
                self.obs_history.append(entry)
        else:
            self.obs_history.append(entry)

        preprocess_ms = (time.perf_counter() - t0) * 1000.0
        return len(self.obs_history), preprocess_ms

    def predict(
        self,
        context_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Update ``obs_history`` and run diffusion inference to produce ``(8, 7)`` actions."""
        t_total0 = time.perf_counter()
        history_len, preprocess_ms = self.observe(context_rgb, wrist_rgb, state)

        model_batch = {
            OBS_IMAGES: torch.stack([item[0] for item in self.obs_history], dim=1),
            OBS_STATE: torch.stack([item[1] for item in self.obs_history], dim=1),
        }

        t_inf0 = time.perf_counter()
        with torch.no_grad():
            actions_norm = self.policy.diffusion.generate_actions(model_batch)
            if self.device == "mps":
                torch.mps.synchronize()
            t_inf1 = time.perf_counter()
            actions_unnorm = self.postprocessor(actions_norm)

        actions_np = np.ascontiguousarray(
            actions_unnorm.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        )
        if actions_np.shape != ACTION_SHAPE:
            raise RuntimeError(
                f"Expected predicted action shape {ACTION_SHAPE}, got {actions_np.shape}"
            )
        if not np.isfinite(actions_np).all():
            raise RuntimeError("Policy produced non-finite (NaN/Inf) actions")

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        infer_ms = (t_inf1 - t_inf0) * 1000.0
        return actions_np, {
            "preprocess_ms": preprocess_ms,
            "infer_ms": infer_ms,
            "total_ms": total_ms,
            "history_len": history_len,
        }

    def handle_request(
        self, header: dict[str, Any], payload: bytes
    ) -> tuple[dict[str, Any], bytes]:
        """Dispatch one protocol request and return ``(response_header, response_payload)``."""
        try:
            cmd = header.get("cmd")
            if not isinstance(cmd, str):
                raise ValueError(f"Missing or non-string header['cmd']: {cmd!r}")

            if cmd == "PING":
                return (
                    {
                        "ok": True,
                        "cmd": "PING",
                        "server_time": time.time(),
                        "device": self.device,
                        "num_inference_steps": int(
                            self.policy.diffusion.num_inference_steps
                        ),
                        "n_obs_steps": self.n_obs_steps,
                        "n_action_steps": self.n_action_steps,
                    },
                    b"",
                )

            if cmd == "RESET":
                seed = header.get("seed", None)
                self.reset(seed=seed)
                logger.info("RESET completed (seed=%r)", seed)
                return ({"ok": True, "cmd": "RESET"}, b"")

            if cmd == "OBSERVE":
                ctx, wrist, state = unpack_observation(header, payload)
                history_len, preprocess_ms = self.observe(ctx, wrist, state)
                logger.debug(
                    "OBSERVE step=%r history_len=%d preprocess=%.2f ms",
                    header.get("step"),
                    history_len,
                    preprocess_ms,
                )
                return (
                    {
                        "ok": True,
                        "cmd": "OBSERVE",
                        "history_len": history_len,
                        "preprocess_ms": round(preprocess_ms, 3),
                    },
                    b"",
                )

            if cmd == "PREDICT":
                ctx, wrist, state = unpack_observation(header, payload)
                actions_np, metrics = self.predict(ctx, wrist, state)
                action_payload = pack_actions(actions_np)
                logger.info(
                    "PREDICT step=%r infer=%.2f ms total=%.2f ms history_len=%d",
                    header.get("step"),
                    metrics["infer_ms"],
                    metrics["total_ms"],
                    metrics["history_len"],
                )
                return (
                    {
                        "ok": True,
                        "cmd": "PREDICT",
                        "shape": list(actions_np.shape),
                        "infer_ms": round(metrics["infer_ms"], 3),
                        "total_ms": round(metrics["total_ms"], 3),
                        "history_len": metrics["history_len"],
                    },
                    action_payload,
                )

            raise ValueError(f"Unknown command: {cmd!r}")

        except Exception as exc:
            logger.exception("Error handling command %r", header.get("cmd"))
            return ({"ok": False, "error": str(exc)}, b"")


def _serve_client(
    client_sock: socket.socket,
    client_addr: tuple[str, int],
    engine: PolicyEngine,
    stop_event: threading.Event,
) -> None:
    """Handle one sequential client connection until EOF, error, or shutdown."""
    client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    client_sock.settimeout(10.0)
    sel = selectors.DefaultSelector()
    sel.register(client_sock, selectors.EVENT_READ)

    logger.info("Client connected from %s:%d", client_addr[0], client_addr[1])
    try:
        while not stop_event.is_set():
            events = sel.select(timeout=0.5)
            if not events:
                continue
            try:
                header, payload = recv_message(client_sock)
            except EOFError:
                logger.info(
                    "Client %s:%d disconnected cleanly", client_addr[0], client_addr[1]
                )
                break
            except (ConnectionError, TimeoutError, OSError, ValueError) as exc:
                logger.warning(
                    "Client %s:%d recv error: %s", client_addr[0], client_addr[1], exc
                )
                break

            resp_header, resp_payload = engine.handle_request(header, payload)
            try:
                send_message(client_sock, resp_header, resp_payload)
            except (ConnectionError, TimeoutError, OSError) as exc:
                logger.warning(
                    "Client %s:%d send error: %s", client_addr[0], client_addr[1], exc
                )
                break
    finally:
        sel.close()
        try:
            client_sock.close()
        except OSError:
            pass
        engine.reset(seed=None)
        logger.info(
            "Closed client %s:%d and reset obs_history", client_addr[0], client_addr[1]
        )


def run_server(
    engine: PolicyEngine,
    host: str,
    port: int,
    stop_event: threading.Event | None = None,
    ready_callback: Any | None = None,
) -> None:
    """Bind TCP socket and accept sequential client connections until stopped."""
    if stop_event is None:
        stop_event = threading.Event()

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((host, port))
    server_sock.listen(4)
    server_sock.setblocking(False)
    bound_host, bound_port = server_sock.getsockname()[:2]

    sel = selectors.DefaultSelector()
    sel.register(server_sock, selectors.EVENT_READ)

    logger.info("Policy server listening on %s:%d", bound_host, bound_port)
    if ready_callback is not None:
        ready_callback((bound_host, bound_port))

    try:
        while not stop_event.is_set():
            events = sel.select(timeout=0.5)
            if not events:
                continue
            try:
                client_sock, client_addr = server_sock.accept()
            except BlockingIOError:
                continue
            except OSError as exc:
                if stop_event.is_set():
                    break
                logger.warning("Accept error: %s", exc)
                continue

            client_sock.setblocking(True)
            _serve_client(client_sock, client_addr, engine, stop_event)
    finally:
        sel.close()
        try:
            server_sock.close()
        except OSError:
            pass
        logger.info("Policy server shut down cleanly")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mac Mini Diffusion Policy TCP inference server."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help="Path to pretrained_model directory.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help="TCP bind host (e.g., 10.10.10.1, 127.0.0.1, or 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="TCP bind port (default: 8080).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=_default_device(),
        choices=["mps", "cpu"],
        help="Torch device for inference.",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=DEFAULT_NUM_INFERENCE_STEPS,
        help="Number of DDIM denoising steps.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=DEFAULT_WARMUP_RUNS,
        help="Number of dummy warmup passes before accepting clients.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="RNG seed applied after warmup.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d (%s), shutting down...", signum, signal.Signals(signum).name)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    engine = PolicyEngine(
        checkpoint=args.checkpoint,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
        warmup_runs=args.warmup_runs,
        seed=args.seed,
    )
    run_server(engine=engine, host=args.host, port=args.port, stop_event=stop_event)


if __name__ == "__main__":
    main()
