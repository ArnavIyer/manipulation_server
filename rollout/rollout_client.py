#!/usr/bin/env python3
"""Jetson Rollout Client for AgileX Piper + dual Orbbec Gemini 305 + Mac Policy Server.

Dry-run by default (`--execute` required to enable/command motors).
Never calls `MotionCtrl_1(1, 0, 0)` on timeout or fault; always holds measured
pose safely via `CommandLatch.freeze()`.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

# Ensure both `rollout/rollout_protocol.py` (Jetson deploy) and
# `../rollout_protocol.py` (Mac repo layout) are importable, plus Jetson helpers.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _candidate in (
    _THIS_DIR,
    _REPO_ROOT,
    _REPO_ROOT / "calibration",
    _REPO_ROOT / "data_collection",
):
    _s = str(_candidate)
    if _candidate.is_dir() and _s not in sys.path:
        sys.path.insert(0, _s)

import rollout_protocol as proto  # noqa: E402
from piper_safety import (  # noqa: E402
    CommandLatch,
    ProcessFeedback,
    SDK_CAN_RX_FILTER_IDS,
    SafetyBounds,
    SafetyFilter,
    SafetyViolation,
    StallGuard,
    clamp_initial_resting_pose,
    compute_effective_bounds,
    deg_to_sdk_mdeg,
    discover_and_verify_can,
    load_dataset_action_bounds_rad_m,
    make_piper_fk_height_fn,
    piper_deg_mm_to_policy,
)

DEFAULT_HOST = "10.10.10.1"
DEFAULT_PORT = 8080
DEFAULT_FPS = 15.0
DEFAULT_CONTROL_HZ = 15.0
DEFAULT_PREFETCH_THRESHOLD = 4
DEFAULT_MAX_STEPS = 300
DEFAULT_MAX_SPEED_DEG = 15.0
DEFAULT_MAX_ACCEL_DEG = 60.0
DEFAULT_SPEED_PERCENT = 100
DEFAULT_MIN_FLANGE_HEIGHT_MM = 140.0
DEFAULT_STOP_FILE = Path("/home/arnav/diffpol/STOP")
DEFAULT_LOG_DIR = Path("/home/arnav/diffpol/rollout/logs")
DEFAULT_CONTEXT_SERIAL = "CV2L7610012F"
DEFAULT_WRIST_SERIAL = "CV2L7610005W"
DEFAULT_CAM_WIDTH = 1280
DEFAULT_CAM_HEIGHT = 800
DEFAULT_CAM_FPS = 30
DEFAULT_WARMUP_SECONDS = 3.0
DEFAULT_FRAME_STALE_S = 0.25
DEFAULT_WATCHDOG_TIMEOUT_S = 0.30
DEFAULT_SOCKET_TIMEOUT_S = 5.0
DEFAULT_FIRST_CHUNK_TIMEOUT_S = 3.0

logger = logging.getLogger("rollout_client")


def preprocess_camera_frame(
    bgr: np.ndarray,
    width: int = 320,
    height: int = 200,
) -> np.ndarray:
    """Convert BGR `(H, W, 3)` image to contiguous RGB `(height, width, 3)` `uint8`."""
    import cv2

    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image (H, W, 3), got {getattr(bgr, 'shape', None)}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def grab_latest_frame(
    stream: Any,
    max_age_s: float,
    now_ns: int | None = None,
) -> tuple[np.ndarray, int]:
    """Read `(bgr, host_ns)` under `stream.lock` and verify freshness."""
    with stream.lock:
        latest = stream.latest
    if latest is None:
        raise RuntimeError(f"Camera {stream.role} ({stream.serial}) has not produced a frame yet")
    bgr, host_ns = latest
    ref_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
    age_s = (ref_ns - int(host_ns)) / 1e9
    if age_s > max_age_s:
        raise RuntimeError(
            f"Camera {stream.role} ({stream.serial}) frame is stale ({age_s:.3f}s > {max_age_s:.3f}s)"
        )
    return bgr, int(host_ns)


class ActionQueue:
    """Thread-safe step-indexed action chunk queue for async policy prefetching."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._actions: dict[int, np.ndarray] = {}
        self._last_queued_step: int | None = None
        self._last_rtt_ms: float | None = None
        self._last_infer_ms: float | None = None
        self._closed = False

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def last_queued_step(self) -> int | None:
        with self._lock:
            return self._last_queued_step

    def remaining_count(self, current_step: int) -> int:
        with self._lock:
            return sum(1 for k in self._actions if k >= current_step)

    def update_rtt(self, rtt_ms: float) -> None:
        with self._lock:
            self._last_rtt_ms = float(rtt_ms)

    def metrics(self) -> tuple[float | None, float | None]:
        with self._lock:
            return self._last_rtt_ms, self._last_infer_ms

    def merge_chunk(
        self,
        chunk_start_step: int,
        chunk: np.ndarray,
        current_step: int,
        rtt_ms: float | None = None,
        infer_ms: float | None = None,
    ) -> int:
        """Merge an `(8, 7)` chunk into the queue with continuous step alignment.

        When the queue already holds pending steps (`>= current_step`), only steps
        strictly after `last_queued_step` are inserted. When the queue is empty,
        all steps `>= current_step` are inserted.
        """
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.shape != proto.ACTION_SHAPE:
            raise ValueError(f"Expected chunk shape {proto.ACTION_SHAPE}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise SafetyViolation("Policy returned non-finite (NaN/Inf) action chunk")

        inserted = 0
        with self._cond:
            stale = [k for k in self._actions if k < current_step]
            for k in stale:
                del self._actions[k]

            was_empty = len(self._actions) == 0
            if not was_empty and self._last_queued_step is not None:
                min_step = max(int(current_step), self._last_queued_step + 1)
            else:
                min_step = int(current_step)

            for offset in range(arr.shape[0]):
                step_i = int(chunk_start_step) + offset
                if step_i < min_step:
                    continue
                self._actions[step_i] = arr[offset].copy()
                if self._last_queued_step is None or step_i > self._last_queued_step:
                    self._last_queued_step = step_i
                inserted += 1

            if rtt_ms is not None:
                self._last_rtt_ms = float(rtt_ms)
            if infer_ms is not None:
                self._last_infer_ms = float(infer_ms)
            self._cond.notify_all()
        return inserted

    def pop_step(
        self,
        step_idx: int,
        timeout_s: float = 0.0,
        stop_event: threading.Event | None = None,
    ) -> tuple[np.ndarray | None, int, float | None]:
        """Pop the action for `step_idx`, optionally waiting up to `timeout_s`."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while step_idx not in self._actions and not self._closed:
                if stop_event is not None and stop_event.is_set():
                    break
                remaining_wait = deadline - time.monotonic()
                if remaining_wait <= 0.0:
                    break
                self._cond.wait(timeout=min(remaining_wait, 0.05))

            stale = [k for k in self._actions if k < step_idx]
            for k in stale:
                del self._actions[k]

            action = self._actions.pop(step_idx, None)
            q_len = len(self._actions)
            rtt_ms = self._last_rtt_ms
            return (action.copy() if action is not None else None), q_len, rtt_ms


class InferenceWorker:
    """Single-socket background thread serializing chronological OBSERVE/PREDICT RPCs."""

    def __init__(
        self,
        sock: socket.socket,
        action_queue: ActionQueue,
        get_current_step: Callable[[], int],
        prefetch_threshold: int = DEFAULT_PREFETCH_THRESHOLD,
        stop_event: threading.Event | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        self.sock = sock
        self.action_queue = action_queue
        self._get_current_step = get_current_step
        self.prefetch_threshold = int(prefetch_threshold)
        self.stop_event = stop_event or threading.Event()
        self._on_error = on_error

        self._inbox: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._inbox_cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self.observe_count = 0
        self.predict_count = 0

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("InferenceWorker already started")
        self._thread = threading.Thread(target=self._run, name="rollout-net", daemon=True)
        self._thread.start()

    def submit_observation(
        self,
        step_idx: int,
        context_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state_rad_m: np.ndarray,
    ) -> None:
        """Enqueue one 15 Hz observation in strict chronological order."""
        with self._inbox_cond:
            self._inbox.append(
                (
                    int(step_idx),
                    np.ascontiguousarray(context_rgb, dtype=np.uint8),
                    np.ascontiguousarray(wrist_rgb, dtype=np.uint8),
                    np.ascontiguousarray(state_rad_m, dtype=np.float32),
                )
            )
            self._inbox_cond.notify()

    def stop(self, timeout_s: float = 1.0) -> None:
        self.stop_event.set()
        self.action_queue.close()
        with self._inbox_cond:
            self._inbox_cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                with self._inbox_cond:
                    while not self._inbox and not self.stop_event.is_set():
                        self._inbox_cond.wait(timeout=0.05)
                    if self.stop_event.is_set():
                        return
                    step_idx, ctx, wrist, state = self._inbox.popleft()
                    backlog = len(self._inbox)

                current_step = self._get_current_step()
                rem = self.action_queue.remaining_count(current_step)
                need_predict = (rem <= self.prefetch_threshold or self.action_queue.last_queued_step is None)
                # If newer observations are already queued and we still have queued actions,
                # flush older frames via OBSERVE first so PREDICT runs on the freshest frame.
                if backlog > 0 and rem > 0:
                    need_predict = False

                cmd = "PREDICT" if need_predict else "OBSERVE"
                header, payload = proto.pack_observation(ctx, wrist, state, cmd=cmd, step=step_idx)

                t0 = time.perf_counter()
                proto.send_message(self.sock, header, payload)
                resp_header, resp_payload = proto.recv_message(self.sock)
                rtt_ms = (time.perf_counter() - t0) * 1000.0

                if not resp_header.get("ok"):
                    raise RuntimeError(
                        f"Policy server rejected {cmd} at step {step_idx}: {resp_header.get('error')}"
                    )

                if cmd == "PREDICT":
                    chunk = proto.unpack_actions(resp_payload)
                    self.action_queue.merge_chunk(
                        chunk_start_step=step_idx,
                        chunk=chunk,
                        current_step=self._get_current_step(),
                        rtt_ms=rtt_ms,
                        infer_ms=resp_header.get("infer_ms"),
                    )
                    self.predict_count += 1
                else:
                    self.action_queue.update_rtt(rtt_ms)
                    self.observe_count += 1
        except BaseException as exc:
            self.error = exc
            self.stop_event.set()
            self.action_queue.close()
            if self._on_error is not None:
                self._on_error(exc)


def connect_policy_server(
    host: str,
    port: int,
    timeout_s: float = DEFAULT_SOCKET_TIMEOUT_S,
    seed: int | None = None,
) -> tuple[socket.socket, dict[str, Any]]:
    """Connect TCP socket to policy server, verify `PING`, and issue `RESET`."""
    sock = socket.create_connection((host, int(port)), timeout=float(timeout_s))
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(float(timeout_s))

        proto.send_message(sock, {"cmd": "PING"})
        ping_resp, _ = proto.recv_message(sock)
        if not ping_resp.get("ok"):
            raise RuntimeError(f"Policy server PING failed: {ping_resp}")
        if int(ping_resp.get("n_obs_steps", -1)) != 2:
            raise RuntimeError(f"Unexpected server n_obs_steps={ping_resp.get('n_obs_steps')}; expected 2")
        if int(ping_resp.get("n_action_steps", -1)) != 8:
            raise RuntimeError(f"Unexpected server n_action_steps={ping_resp.get('n_action_steps')}; expected 8")

        reset_hdr: dict[str, Any] = {"cmd": "RESET"}
        if seed is not None:
            reset_hdr["seed"] = int(seed)
        proto.send_message(sock, reset_hdr)
        reset_resp, _ = proto.recv_message(sock)
        if not reset_resp.get("ok"):
            raise RuntimeError(f"Policy server RESET failed: {reset_resp}")
        return sock, ping_resp
    except BaseException:
        sock.close()
        raise


def query_live_piper_limits(
    piper: Any,
    feedback: Any,
    require_enabled: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Query live joint angle/speed limits and gripper stroke from Piper."""
    missing = list(range(1, 7))
    limits = None
    for _ in range(3):
        for i in missing:
            piper.SearchMotorMaxAngleSpdAccLimit(i, 1)
            time.sleep(0.05)
        time.sleep(0.3)
        feedback.snapshot(require_enabled=require_enabled, require_can=False)
        limits = piper.GetAllMotorAngleLimitMaxSpd().all_motor_angle_limit_max_spd.motor
        missing = [i for i in range(1, 7) if limits[i].motor_num != i]
        if not missing:
            break
    if missing or limits is None:
        raise RuntimeError(
            f"Missing live motor limits for joints {missing} (is the Piper arm powered on?)"
        )

    hw_lower_deg = np.array([limits[i].min_angle_limit / 10.0 for i in range(1, 7)], dtype=np.float64)
    hw_upper_deg = np.array([limits[i].max_angle_limit / 10.0 for i in range(1, 7)], dtype=np.float64)
    live_speeds_deg_s = np.degrees([limits[i].max_joint_spd * 0.001 for i in range(1, 7)])
    if not np.isfinite(live_speeds_deg_s).all() or float(np.min(live_speeds_deg_s)) <= 0.0:
        raise RuntimeError(f"Invalid live motor speed limits: {live_speeds_deg_s.tolist()}")

    max_gripper_mm: float | None = None
    for _ in range(3):
        piper.ArmParamEnquiryAndConfig(param_enquiry=4)
        time.sleep(0.15)
        val = (
            piper.GetGripperTeachingPendantParamFeedback()
            .arm_gripper_teaching_param_feedback.max_range_config
        )
        if val in (70, 100):
            max_gripper_mm = float(val)
            break
    if max_gripper_mm is None:
        raise RuntimeError(
            "Missing/unsupported live gripper stroke (expected 70 or 100 mm; is the arm powered on?)"
        )

    return hw_lower_deg, hw_upper_deg, live_speeds_deg_s, max_gripper_mm


def engage_piper_control(
    piper: Any,
    feedback: Any,
    q0_deg: np.ndarray,
    gripper0_mm: float,
    speed_percent: int,
    require_enabled: bool = False,
    lower_deg: np.ndarray | None = None,
    upper_deg: np.ndarray | None = None,
) -> CommandLatch:
    """Install bounded holding target, enable arm if allowed, enter MOVE-J, return CommandLatch."""
    if lower_deg is not None and upper_deg is not None:
        holding_q = clamp_initial_resting_pose(q0_deg, lower_deg, upper_deg)
        clip_fn = lambda q: np.clip(q, lower_deg, upper_deg)
    else:
        holding_q = np.asarray(q0_deg, dtype=np.float64)
        clip_fn = lambda q: np.asarray(q, dtype=np.float64)

    piper.JointCtrl(*deg_to_sdk_mdeg(holding_q))
    deadline = time.monotonic() + 5.0
    current_q, enabled = feedback.snapshot(require_enabled=require_enabled, require_can=False)
    while not enabled:
        if require_enabled:
            raise RuntimeError("Motors are disabled and --require-enabled was set")
        piper.EnableArm(7)
        time.sleep(0.02)
        current_q, enabled = feedback.snapshot(require_enabled=False, require_can=False)
        if float(np.max(np.abs(current_q - q0_deg))) > 3.0:
            raise RuntimeError("Unexpected arm movement (>3 deg) during EnableArm")
        if time.monotonic() > deadline:
            raise RuntimeError("Motor enable timeout (5s)")

    piper.MotionCtrl_2(1, 1, int(speed_percent), 0)
    piper.JointCtrl(*deg_to_sdk_mdeg(clip_fn(current_q)))

    mode_deadline = time.monotonic() + 1.0
    while True:
        try:
            q_ready, _ = feedback.snapshot(require_enabled=True, require_can=True)
            break
        except RuntimeError:
            if time.monotonic() > mode_deadline:
                raise
            piper.MotionCtrl_2(1, 1, int(speed_percent), 0)
            time.sleep(0.02)

    return CommandLatch(
        piper=piper,
        command=clip_fn(q_ready),
        speed_percent=int(speed_percent),
        gripper_mm=float(gripper0_mm),
    )


def _freeze_bounded(
    commands: CommandLatch | None,
    bounds: SafetyBounds | None,
    reason: str,
    measured: np.ndarray | None,
    gripper_measured: float | None,
) -> None:
    """Latch CommandLatch freeze while keeping any fallback pose inside effective joint bounds."""
    if commands is None:
        return
    bounded_measured = measured
    if measured is not None and bounds is not None:
        bounded_measured = np.clip(measured, bounds.lower_deg, bounds.upper_deg)
    bounded_gripper = gripper_measured
    if gripper_measured is not None and bounds is not None:
        bounded_gripper = float(np.clip(gripper_measured, bounds.gripper_min_mm, bounds.gripper_max_mm))
    commands.freeze(
        reason,
        measured=bounded_measured,
        gripper_measured=bounded_gripper,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Default mode: run cameras, passive CAN, and inference without commanding motors.",
    )
    mode_group.add_argument(
        "--execute",
        action="store_true",
        help="Actually enable/command Piper motors (requires safety preflight pass).",
    )
    parser.add_argument("--host", type=str, default=DEFAULT_HOST, help="Mac policy server IP/host.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Mac policy server TCP port.")
    parser.add_argument(
        "--can",
        type=str,
        default=None,
        help="Optional CAN interface override (default: auto-discover gs_usb 1d50:606f).",
    )
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="Policy observation rate (Hz).")
    parser.add_argument(
        "--control-hz",
        type=float,
        default=DEFAULT_CONTROL_HZ,
        help="Inner safety/actuation loop rate in Hz (e.g. 15 or 50; must be >= --fps).",
    )
    parser.add_argument(
        "--prefetch-threshold",
        type=int,
        default=DEFAULT_PREFETCH_THRESHOLD,
        help="Trigger PREDICT when queued remaining steps <= threshold.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Maximum 15 Hz rollout steps (0 = unlimited until STOP or Ctrl-C).",
    )
    parser.add_argument(
        "--max-speed-deg",
        type=float,
        default=DEFAULT_MAX_SPEED_DEG,
        help="Maximum setpoint slew rate in deg/s.",
    )
    parser.add_argument(
        "--max-accel-deg",
        type=float,
        default=DEFAULT_MAX_ACCEL_DEG,
        help="Maximum setpoint acceleration in deg/s^2.",
    )
    parser.add_argument(
        "--speed-percent",
        type=int,
        default=DEFAULT_SPEED_PERCENT,
        help="Piper MotionCtrl_2 speed percentage [1..100].",
    )
    parser.add_argument(
        "--max-excursion-deg",
        type=float,
        default=None,
        help="Optional per-joint excursion limit (deg) around starting pose q0.",
    )
    parser.add_argument(
        "--clamp-dataset-bounds",
        action="store_true",
        help="Clamp targets to first_dataset action min/max envelope.",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=None,
        help="Optional path to stats.json for --clamp-dataset-bounds (defaults to built-in first_dataset stats).",
    )
    parser.add_argument(
        "--min-flange-height-mm",
        type=float,
        default=DEFAULT_MIN_FLANGE_HEIGHT_MM,
        help="Minimum allowed Piper flange Z height in mm.",
    )
    parser.add_argument(
        "--require-enabled",
        action="store_true",
        help="In --execute mode, refuse to call EnableArm and require motors already enabled.",
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=DEFAULT_STOP_FILE,
        help="Emergency/clean STOP trigger file path.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory for per-step JSONL and session metadata logs.",
    )
    parser.add_argument("--context-serial", type=str, default=DEFAULT_CONTEXT_SERIAL)
    parser.add_argument("--wrist-serial", type=str, default=DEFAULT_WRIST_SERIAL)
    parser.add_argument("--cam-width", type=int, default=DEFAULT_CAM_WIDTH)
    parser.add_argument("--cam-height", type=int, default=DEFAULT_CAM_HEIGHT)
    parser.add_argument("--cam-fps", type=int, default=DEFAULT_CAM_FPS)
    parser.add_argument("--warmup-seconds", type=float, default=DEFAULT_WARMUP_SECONDS)
    parser.add_argument(
        "--no-lock-auto",
        action="store_true",
        help="Disable locking Orbbec auto-exposure and auto-white-balance after warmup.",
    )
    parser.add_argument(
        "--frame-stale-s",
        type=float,
        default=DEFAULT_FRAME_STALE_S,
        help="Maximum allowed camera frame age in seconds.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed sent in RESET.")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    execute = bool(args.execute)
    dry_run = not execute

    if args.fps <= 0 or args.control_hz < args.fps:
        raise ValueError("--fps must be > 0 and --control-hz must be >= --fps")
    if args.max_steps < 0:
        raise ValueError("--max-steps must be >= 0")
    if not 1 <= args.speed_percent <= 100:
        raise ValueError("--speed-percent must be in [1, 100]")
    if args.max_speed_deg <= 0 or args.max_accel_deg <= 0:
        raise ValueError("--max-speed-deg and --max-accel-deg must be > 0")
    if args.prefetch_threshold < 0:
        raise ValueError("--prefetch-threshold must be >= 0")

    if execute and args.stop_file.exists():
        raise RuntimeError(
            f"Refusing to start --execute because stop file already exists: {args.stop_file}"
        )

    if ProcessFeedback is None:
        raise RuntimeError(
            "ProcessFeedback could not be imported from calibration/process_feedback.py"
        )

    from piper_sdk import C_PiperInterface_V2  # type: ignore[import-not-found]
    from record_episodes import OrbbecCameraSession  # type: ignore[import-not-found]

    stop_event = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d (%s); stopping rollout", signum, signal.Signals(signum).name)
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    mode_tag = "execute" if execute else "dryrun"
    jsonl_path = args.log_dir / f"rollout_{stamp}_{mode_tag}.jsonl"
    meta_path = args.log_dir / f"rollout_{stamp}_{mode_tag}_meta.json"

    can_iface, can_info = discover_and_verify_can(can_override=args.can)
    logger.info("Using CAN interface %s (bitrate=%s)", can_iface, can_info["bitrate"])

    feedback = None
    piper = None
    cameras = None
    sock = None
    worker = None
    bounds: SafetyBounds | None = None
    commands: CommandLatch | None = None
    watchdog_stop = threading.Event()
    watchdog_thread: threading.Thread | None = None
    watchdog_faults: list[str] = []
    heartbeat = [time.monotonic()]
    last_measured = [None]
    last_gripper = [None]
    session_meta: dict[str, Any] = {
        "utc_start": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "execute": execute,
        "can_iface": can_iface,
        "can_info": can_info,
        "host": args.host,
        "port": args.port,
        "fps": args.fps,
        "control_hz": args.control_hz,
        "max_steps": args.max_steps,
        "max_speed_deg": args.max_speed_deg,
        "max_accel_deg": args.max_accel_deg,
        "max_excursion_deg": args.max_excursion_deg,
        "clamp_dataset_bounds": args.clamp_dataset_bounds,
        "min_flange_height_mm": args.min_flange_height_mm,
        "stop_file": str(args.stop_file),
        "jsonl_path": str(jsonl_path),
    }

    try:
        feedback = ProcessFeedback(can_iface)
        piper = C_PiperInterface_V2(can_name=can_iface)
        piper.ConnectPort(piper_init=False)
        piper.GetCanBus().bus.set_filters(
            [{"can_id": cid, "can_mask": 0x7FF, "extended": False} for cid in SDK_CAN_RX_FILTER_IDS]
        )
        time.sleep(0.5)

        req_enabled = args.require_enabled if execute else False
        q0_deg, enabled0 = feedback.snapshot(require_enabled=req_enabled, require_can=False)
        grip0 = feedback.gripper_snapshot(require_enabled=req_enabled)
        gripper0_mm = float(grip0["aperture_mm"])
        last_measured[0] = q0_deg.copy()
        last_gripper[0] = gripper0_mm

        hw_lower_deg, hw_upper_deg, live_speeds_deg_s, max_gripper_mm = query_live_piper_limits(
            piper, feedback, require_enabled=req_enabled
        )

        ds_min_rad_m, ds_max_rad_m = load_dataset_action_bounds_rad_m(args.stats_json)
        hw_bounds = compute_effective_bounds(
            hw_lower_deg,
            hw_upper_deg,
            max_gripper_mm,
            min_flange_height_mm=args.min_flange_height_mm,
        )
        q0_holding_deg = clamp_initial_resting_pose(q0_deg, hw_bounds.lower_deg, hw_bounds.upper_deg)
        bounds = compute_effective_bounds(
            hw_lower_deg,
            hw_upper_deg,
            max_gripper_mm,
            start_q_deg=q0_holding_deg,
            max_excursion_deg=args.max_excursion_deg,
            clamp_dataset_bounds=args.clamp_dataset_bounds,
            dataset_min_rad_m=ds_min_rad_m,
            dataset_max_rad_m=ds_max_rad_m,
            min_flange_height_mm=args.min_flange_height_mm,
        )
        q0_holding_deg = clamp_initial_resting_pose(q0_deg, bounds.lower_deg, bounds.upper_deg)

        fk_height_fn = make_piper_fk_height_fn()
        safety = SafetyFilter(
            initial_command_deg=q0_holding_deg,
            bounds=bounds,
            flange_height_fn=fk_height_fn,
            max_speed_deg=args.max_speed_deg,
            max_accel_deg=args.max_accel_deg,
        )
        safety.check_measured_height(q0_deg)
        q0_height_mm = fk_height_fn(q0_deg)

        session_meta.update(
            q0_deg=q0_deg.tolist(),
            q0_holding_deg=q0_holding_deg.tolist(),
            gripper0_mm=gripper0_mm,
            q0_flange_height_mm=q0_height_mm,
            initially_enabled=bool(enabled0),
            hw_lower_deg=hw_lower_deg.tolist(),
            hw_upper_deg=hw_upper_deg.tolist(),
            effective_lower_deg=bounds.lower_deg.tolist(),
            effective_upper_deg=bounds.upper_deg.tolist(),
            max_gripper_mm=max_gripper_mm,
            live_speeds_deg_s=live_speeds_deg_s.tolist(),
        )
        logger.info(
            "Piper preflight OK: q0=%s deg (holding=%s deg), gripper=%.1f mm, flange_z=%.1f mm, enabled=%s",
            np.round(q0_deg, 2).tolist(),
            np.round(q0_holding_deg, 2).tolist(),
            gripper0_mm,
            q0_height_mm,
            enabled0,
        )

        sock, ping_resp = connect_policy_server(
            args.host, args.port, timeout_s=DEFAULT_SOCKET_TIMEOUT_S, seed=args.seed
        )
        session_meta["server_ping"] = ping_resp
        logger.info("Connected to policy server %s:%d (%s)", args.host, args.port, ping_resp)

        cameras = OrbbecCameraSession(
            context_serial=args.context_serial,
            wrist_serial=args.wrist_serial,
            width=args.cam_width,
            height=args.cam_height,
            fps=args.cam_fps,
            lock_auto=not args.no_lock_auto,
            warmup_seconds=args.warmup_seconds,
        )
        cameras.open()
        stream_by_role = {s.role: s for s in cameras.streams}
        ctx_stream = stream_by_role["context"]
        wrist_stream = stream_by_role["wrist"]
        logger.info("Dual Orbbec cameras ready (lock_auto=%s)", not args.no_lock_auto)

        if execute:
            q0_deg, _ = feedback.snapshot(require_enabled=args.require_enabled, require_can=False)
            grip0 = feedback.gripper_snapshot(require_enabled=args.require_enabled)
            gripper0_mm = float(np.clip(grip0["aperture_mm"], bounds.gripper_min_mm, bounds.gripper_max_mm))
            last_measured[0] = q0_deg.copy()
            last_gripper[0] = float(grip0["aperture_mm"])
            commands = engage_piper_control(
                piper=piper,
                feedback=feedback,
                q0_deg=q0_deg,
                gripper0_mm=gripper0_mm,
                speed_percent=args.speed_percent,
                require_enabled=args.require_enabled,
                lower_deg=bounds.lower_deg,
                upper_deg=bounds.upper_deg,
            )

            def _watchdog() -> None:
                while not watchdog_stop.wait(0.025):
                    try:
                        feedback.snapshot(True, require_can=True)
                        feedback.gripper_snapshot(True)
                        if args.stop_file.exists():
                            raise RuntimeError(f"STOP file detected: {args.stop_file}")
                        if time.monotonic() - heartbeat[0] > DEFAULT_WATCHDOG_TIMEOUT_S:
                            raise RuntimeError("Rollout control heartbeat timed out (>0.3s)")
                    except BaseException as exc:
                        watchdog_faults.append(repr(exc))
                        stop_event.set()
                        _freeze_bounded(
                            commands,
                            bounds,
                            repr(exc),
                            last_measured[0],
                            last_gripper[0],
                        )
                        return

            watchdog_thread = threading.Thread(target=_watchdog, name="rollout-watchdog", daemon=True)
            watchdog_thread.start()
            logger.info("EXECUTE mode active: motors holding q0, watchdog started")
        else:
            logger.info("DRY-RUN mode active: motors will NOT be enabled or commanded")

        action_queue = ActionQueue()
        current_step_ref = [0]

        def _on_worker_error(exc: BaseException) -> None:
            logger.error("InferenceWorker error: %r", exc)
            _freeze_bounded(
                commands,
                bounds,
                f"Inference error: {exc!r}",
                last_measured[0],
                last_gripper[0],
            )

        worker = InferenceWorker(
            sock=sock,
            action_queue=action_queue,
            get_current_step=lambda: current_step_ref[0],
            prefetch_threshold=args.prefetch_threshold,
            stop_event=stop_event,
            on_error=_on_worker_error,
        )
        worker.start()

        stall_guard = StallGuard()
        policy_dt = 1.0 / args.fps
        control_dt = 1.0 / args.control_hz

        active_obs_state = piper_deg_mm_to_policy(q0_deg, gripper0_mm)
        active_target_rad_m = active_obs_state.copy()

        start_t = time.monotonic()
        heartbeat[0] = start_t
        prev_control_t = start_t
        next_policy_t = start_t
        next_control_t = start_t
        policy_step = 0
        control_tick = 0

        with jsonl_path.open("x", encoding="utf-8", buffering=1) as log_f:
            while not stop_event.is_set() and not args.stop_file.exists():
                now = time.monotonic()
                if watchdog_faults:
                    raise RuntimeError(f"Watchdog fault: {watchdog_faults[0]}")
                if worker.error is not None:
                    raise RuntimeError(f"Inference worker failed: {worker.error!r}")
                if cameras.errors:
                    raise RuntimeError(f"Camera error: {cameras.errors}")

                q_deg, _ = feedback.snapshot(require_enabled=execute, require_can=execute)
                grip = feedback.gripper_snapshot(require_enabled=execute)
                gripper_mm = float(grip["aperture_mm"])
                last_measured[0] = q_deg.copy()
                last_gripper[0] = gripper_mm

                queue_len = action_queue.remaining_count(policy_step)
                queue_miss = False
                rtt_ms, _ = action_queue.metrics()

                if now >= next_policy_t:
                    if args.max_steps > 0 and policy_step >= args.max_steps:
                        logger.info("Reached --max-steps=%d; stopping cleanly", args.max_steps)
                        break

                    now_ns = time.monotonic_ns()
                    ctx_bgr, _ = grab_latest_frame(ctx_stream, args.frame_stale_s, now_ns=now_ns)
                    wrist_bgr, _ = grab_latest_frame(wrist_stream, args.frame_stale_s, now_ns=now_ns)
                    ctx_rgb = preprocess_camera_frame(ctx_bgr, width=320, height=200)
                    wrist_rgb = preprocess_camera_frame(wrist_bgr, width=320, height=200)
                    active_obs_state = piper_deg_mm_to_policy(q_deg, gripper_mm)

                    current_step_ref[0] = policy_step
                    worker.submit_observation(policy_step, ctx_rgb, wrist_rgb, active_obs_state)

                    if policy_step == 0:
                        wait_deadline = time.monotonic() + DEFAULT_FIRST_CHUNK_TIMEOUT_S
                        popped = None
                        while not stop_event.is_set() and not args.stop_file.exists():
                            popped, queue_len, rtt_ms = action_queue.pop_step(
                                0, timeout_s=0.05, stop_event=stop_event
                            )
                            if popped is not None:
                                break
                            if worker.error is not None:
                                raise RuntimeError(f"Initial inference failed: {worker.error!r}")
                            if watchdog_faults:
                                raise RuntimeError(f"Watchdog fault: {watchdog_faults[0]}")
                            if time.monotonic() >= wait_deadline:
                                raise RuntimeError("Timed out waiting for initial action chunk (step 0)")
                            q_deg, _ = feedback.snapshot(require_enabled=execute, require_can=execute)
                            grip = feedback.gripper_snapshot(require_enabled=execute)
                            gripper_mm = float(grip["aperture_mm"])
                            last_measured[0] = q_deg.copy()
                            last_gripper[0] = gripper_mm
                            heartbeat[0] = time.monotonic()
                        if popped is None and (stop_event.is_set() or args.stop_file.exists()):
                            break
                    else:
                        popped, queue_len, rtt_ms = action_queue.pop_step(
                            policy_step, timeout_s=0.0, stop_event=stop_event
                        )
                        if popped is None:
                            queue_miss = True
                            logger.warning("ActionQueue miss at step %d; holding previous target", policy_step)

                    if popped is not None:
                        active_target_rad_m = popped

                    logged_step = policy_step
                    policy_step += 1
                    next_policy_t += policy_dt
                    if time.monotonic() - next_policy_t > policy_dt:
                        next_policy_t = time.monotonic() + policy_dt
                else:
                    logged_step = max(0, policy_step - 1)

                step_now = time.monotonic()
                dt = max(1e-6, step_now - prev_control_t)
                prev_control_t = step_now

                step_res = safety.step(
                    active_target_rad_m,
                    dt=dt,
                    measured_deg=q_deg,
                )

                if execute and commands is not None:
                    stall_guard.check(q_deg, step_res.command_deg, step_now)
                    if not commands.send(step_res.command_deg, gripper_mm=step_res.gripper_mm):
                        break
                    heartbeat[0] = time.monotonic()

                sent_cmd_deg_mm = step_res.command_deg.tolist() + [step_res.gripper_mm]
                row = {
                    "step": logged_step,
                    "control_tick": control_tick,
                    "t_mono": step_now,
                    "t_rel_s": step_now - start_t,
                    "obs_state_rad_m": active_obs_state.tolist(),
                    "pred_action_rad_m": active_target_rad_m.tolist(),
                    "sent_cmd_deg_mm": sent_cmd_deg_mm,
                    "flange_height_mm": step_res.flange_height_mm,
                    "clamped": step_res.clamped,
                    "workspace_blocked": step_res.workspace_blocked,
                    "queue_len": queue_len,
                    "queue_miss": queue_miss,
                    "rtt_ms": rtt_ms,
                    "dry_run": dry_run,
                }
                log_f.write(json.dumps(row) + "\n")
                control_tick += 1

                next_control_t += control_dt
                sleep_s = next_control_t - time.monotonic()
                if sleep_s > 0:
                    stop_event.wait(sleep_s)
                elif time.monotonic() - next_control_t > control_dt:
                    next_control_t = time.monotonic() + control_dt

        if watchdog_faults:
            raise RuntimeError(f"Watchdog fault: {watchdog_faults[0]}")
        if execute and commands is not None and not commands.latched:
            q_final, _ = feedback.snapshot(require_enabled=True, require_can=True)
            g_final = feedback.gripper_snapshot(require_enabled=True)
            _freeze_bounded(
                commands,
                bounds,
                "normal stop",
                q_final,
                float(g_final["aperture_mm"]),
            )
            session_meta["final_q_deg"] = q_final.tolist()
            session_meta["final_gripper_mm"] = float(g_final["aperture_mm"])
        session_meta["result"] = "completed" if not args.stop_file.exists() else "stop_file"
        session_meta["steps_completed"] = policy_step
        session_meta["control_ticks"] = control_tick
        if worker is not None:
            session_meta["observe_count"] = worker.observe_count
            session_meta["predict_count"] = worker.predict_count

    except BaseException as exc:
        session_meta["result"] = "error"
        session_meta["error"] = repr(exc)
        if execute:
            _freeze_bounded(
                commands,
                bounds,
                repr(exc),
                last_measured[0],
                last_gripper[0],
            )
        logger.exception("Rollout aborted safely: %r", exc)
        raise
    finally:
        watchdog_stop.set()
        if watchdog_thread is not None:
            watchdog_thread.join(0.5)
        if worker is not None:
            worker.stop(1.0)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if cameras is not None:
            cameras.close()
        if feedback is not None:
            try:
                session_meta["feedback_diagnostics"] = feedback.diagnostics()
            except Exception:
                pass
            feedback.close()
        if piper is not None:
            try:
                piper.DisconnectPort()
            except Exception:
                pass
        session_meta["utc_end"] = datetime.now(timezone.utc).isoformat()
        meta_path.write_text(json.dumps(session_meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
