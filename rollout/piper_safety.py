#!/usr/bin/env python3
"""Piper unit conversions, CAN discovery, FK workspace guard, and safety latch.

Compatible with Python 3.10+ and NumPy 1.21+ on Jetson (`orbbec_env`) as well as
Python 3.12+ on Mac (for unit tests without CAN/SDK hardware).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Callable, Sequence

import numpy as np

# Reuse proven calibration helpers on Jetson when available on disk.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_CALIBRATION_DIR = _REPO_ROOT / "calibration"
if _CALIBRATION_DIR.is_dir() and str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

try:
    from process_feedback import ProcessFeedback  # type: ignore[import-not-found]
except ImportError:
    ProcessFeedback = None  # type: ignore[assignment]

try:
    from gello_relative import (  # type: ignore[import-not-found]
        CommandLatch,
        StallGuard,
        advance_ramped,
        workspace_target,
    )
except ImportError:

    def workspace_target(
        command: np.ndarray,
        candidate: np.ndarray,
        height: Callable[[np.ndarray], float],
        minimum: float = 140.0,
    ) -> tuple[np.ndarray, bool]:
        """Reject a low requested pose without disconnecting control."""
        z = float(height(candidate))
        if not np.isfinite(z):
            raise RuntimeError("Invalid target flange height")
        return (command.copy(), True) if z < minimum else (candidate.copy(), False)

    def advance_ramped(
        command: np.ndarray,
        velocity: np.ndarray,
        target: np.ndarray,
        speed: float,
        acceleration: float,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bound setpoint speed/acceleration; scheduling stalls never enlarge a step."""
        dt = min(max(float(dt), 1e-6), 0.05)
        delta = target - command
        braking_speed = (
            np.sqrt((acceleration * dt) ** 2 + 2.0 * acceleration * np.abs(delta))
            - acceleration * dt
        )
        desired = np.sign(delta) * np.minimum(speed, braking_speed)
        velocity = velocity + np.clip(desired - velocity, -acceleration * dt, acceleration * dt)
        step = velocity * dt
        overshoot = (step * delta >= 0) & (np.abs(step) > np.abs(delta))
        step = np.where(overshoot, delta, step)
        return command + step, step / dt

    class CommandLatch:
        """Serialize sends with fault handling; no commands can follow a latched stop."""

        def __init__(
            self,
            piper: Any,
            command: np.ndarray,
            speed_percent: int = 100,
            gripper_mm: float | None = None,
            gripper_effort: int = 500,
        ) -> None:
            self.piper = piper
            self.speed_percent = int(speed_percent)
            self.command = np.array(command, dtype=float)
            self.lock = threading.Lock()
            self.latched = False
            self.reason: str | None = None
            self.gripper_mm = gripper_mm
            self.gripper_effort = int(gripper_effort)

        def send(self, command: np.ndarray, gripper_mm: float | None = None) -> bool:
            with self.lock:
                if self.latched:
                    return False
                self.command = np.array(command, dtype=float)
                self.piper.MotionCtrl_2(1, 1, self.speed_percent, 0)
                self.piper.JointCtrl(*np.rint(self.command * 1000.0).astype(int).tolist())
                if gripper_mm is not None:
                    self.gripper_mm = float(gripper_mm)
                    self.piper.GripperCtrl(
                        int(round(self.gripper_mm * 1000.0)), self.gripper_effort, 1, 0
                    )
                return True

        def freeze(
            self,
            reason: str,
            measured: np.ndarray | None = None,
            gripper_measured: float | None = None,
        ) -> None:
            with self.lock:
                if self.latched:
                    return
                self.latched = True
                self.reason = reason
                if measured is not None:
                    self.command = np.array(measured, dtype=float)
                self.piper.JointCtrl(*np.rint(self.command * 1000.0).astype(int).tolist())
                if self.gripper_mm is not None:
                    if gripper_measured is not None:
                        self.gripper_mm = float(gripper_measured)
                    self.piper.GripperCtrl(
                        int(round(self.gripper_mm * 1000.0)), self.gripper_effort, 1, 0
                    )

    class StallGuard:
        """Detect joints failing to make tracking progress toward commanded targets."""

        def __init__(self) -> None:
            self.since = np.full(6, np.nan)
            self.origin = np.zeros(6)
            self.direction = np.zeros(6)

        def check(self, measured: np.ndarray, target: np.ndarray, now: float) -> None:
            error = target - measured
            direction = np.sign(error)
            reset = (np.abs(error) <= 5.0) | (direction != self.direction) | np.isnan(self.since)
            self.since[reset] = now
            self.origin[reset] = measured[reset]
            self.direction = direction
            elapsed = now - self.since >= 1.5
            stalled = elapsed & (np.abs(error) > 5.0) & (direction * (measured - self.origin) < 0.2)
            if stalled.any():
                raise RuntimeError(
                    f"No tracking progress on joints {(np.where(stalled)[0] + 1).tolist()}"
                )
            self.since[elapsed] = now
            self.origin[elapsed] = measured[elapsed]


# Exact action bounds from first_dataset/meta/stats.json ([j1..j6 rad, gripper m]).
DATASET_ACTION_MIN_RAD_M = np.array(
    [
        -0.8831491470336914,
        0.0,
        -1.2179155349731445,
        -0.35115206241607666,
        -0.13255912065505981,
        0.9418816566467285,
        0.0,
    ],
    dtype=np.float64,
)
DATASET_ACTION_MAX_RAD_M = np.array(
    [
        0.5910063982009888,
        1.650792121887207,
        0.0,
        0.2517023980617523,
        0.6129555702209473,
        1.5478041172027588,
        0.10000000149011612,
    ],
    dtype=np.float64,
)

DEFAULT_MIN_FLANGE_HEIGHT_MM = 140.0
DEFAULT_J6_CONSERVATIVE_LIMIT_DEG = 120.0
DEFAULT_MAX_INITIAL_J2_J3_SAG_DEG = 3.0
DEFAULT_GS_USB_PRODUCT_PREFIX = "1d50/606f"
SDK_CAN_RX_FILTER_IDS = (0x473, 0x47E, 0x2A1)


class SafetyViolation(RuntimeError):
    """Raised when a target or state violates a hard rollout safety invariant."""


def policy_to_piper_deg_mm(action_rad_m: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert policy vector `[j1..j6 (rad), gripper (m)]` to `(joints_deg (6,), gripper_mm)`."""
    arr = np.asarray(action_rad_m, dtype=np.float64)
    if arr.shape != (7,):
        raise SafetyViolation(f"Expected action_rad_m shape (7,), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise SafetyViolation(f"Non-finite values in action_rad_m: {arr.tolist()}")
    joints_deg = np.rad2deg(arr[:6])
    gripper_mm = float(arr[6] * 1000.0)
    return joints_deg, gripper_mm


def piper_deg_mm_to_policy(joints_deg: np.ndarray, gripper_mm: float) -> np.ndarray:
    """Convert `(joints_deg (6,), gripper_mm)` to contiguous float32 `[rad×6, m]` `(7,)`."""
    j_arr = np.asarray(joints_deg, dtype=np.float64)
    if j_arr.shape != (6,):
        raise ValueError(f"Expected joints_deg shape (6,), got {j_arr.shape}")
    g_val = float(gripper_mm)
    if not np.isfinite(j_arr).all() or not np.isfinite(g_val):
        raise SafetyViolation("Non-finite measured joint or gripper feedback")
    out = np.empty(7, dtype=np.float32)
    out[:6] = np.deg2rad(j_arr).astype(np.float32)
    out[6] = np.float32(g_val / 1000.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def deg_to_sdk_mdeg(joints_deg: np.ndarray) -> list[int]:
    """Convert 6 joint angles in degrees to Piper SDK `0.001 deg` integers."""
    arr = np.asarray(joints_deg, dtype=np.float64)
    if arr.shape != (6,) or not np.isfinite(arr).all():
        raise SafetyViolation(f"Invalid joints_deg for SDK conversion: {arr}")
    return np.rint(arr * 1000.0).astype(int).tolist()


def mm_to_sdk_um(gripper_mm: float) -> int:
    """Convert gripper aperture in mm to Piper SDK `0.001 mm` integer."""
    val = float(gripper_mm)
    if not np.isfinite(val):
        raise SafetyViolation(f"Invalid gripper_mm for SDK conversion: {gripper_mm}")
    return int(round(val * 1000.0))


def load_dataset_action_bounds_rad_m(
    stats_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load dataset action min/max bounds (`rad_m`), defaulting to `first_dataset` constants."""
    if stats_path is None:
        return DATASET_ACTION_MIN_RAD_M.copy(), DATASET_ACTION_MAX_RAD_M.copy()
    data = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    action_stats = data["action"]
    lo = np.asarray(action_stats["min"], dtype=np.float64)
    hi = np.asarray(action_stats["max"], dtype=np.float64)
    if lo.shape != (7,) or hi.shape != (7,) or not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError(f"Invalid action stats in {stats_path}")
    return lo, hi


def parse_uevent(text: str) -> dict[str, str]:
    """Parse key=value lines from a Linux sysfs `uevent` file."""
    out: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def find_gs_usb_can_interfaces(net_root: Path = Path("/sys/class/net")) -> list[str]:
    """Discover CAN interfaces backed by `gs_usb` (`1d50:606f`) via sysfs uevent."""
    if not net_root.is_dir():
        return []
    matches: list[str] = []
    for entry in sorted(net_root.iterdir(), key=lambda p: p.name):
        if not entry.name.startswith("can"):
            continue
        uevent_path = entry / "device" / "uevent"
        if not uevent_path.is_file():
            continue
        kv = parse_uevent(uevent_path.read_text(encoding="utf-8", errors="replace"))
        driver = kv.get("DRIVER", "")
        product = kv.get("PRODUCT", "").lower()
        if driver == "gs_usb" or product.startswith(DEFAULT_GS_USB_PRODUCT_PREFIX):
            matches.append(entry.name)
    return matches


def parse_ip_link_details(output: str, iface: str) -> dict[str, Any]:
    """Parse `ip -details link show <iface>` output into structured status flags."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"Empty `ip -details link show {iface}` output")

    first = lines[0]
    flags_part = ""
    if "<" in first and ">" in first:
        flags_part = first[first.index("<") + 1 : first.index(">")]
    flags = {f.strip() for f in flags_part.split(",") if f.strip()}
    is_up = ("UP" in flags) and (" state UP " in f" {first} ")

    bitrate: int | None = None
    listen_only_on = False
    for line in lines:
        tokens = line.split()
        for idx, tok in enumerate(tokens):
            if tok == "bitrate" and idx + 1 < len(tokens):
                try:
                    bitrate = int(tokens[idx + 1])
                except ValueError:
                    pass
            elif tok == "listen-only" and idx + 1 < len(tokens):
                if tokens[idx + 1].lower() == "on":
                    listen_only_on = True

    return {
        "iface": iface,
        "flags": sorted(flags),
        "is_up": is_up,
        "bitrate": bitrate,
        "listen_only_on": listen_only_on,
    }


def verify_can_link(
    iface: str,
    expected_bitrate: int = 1_000_000,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, Any]:
    """Verify `iface` is UP at `expected_bitrate` with `listen-only off`."""
    res = runner(
        ["ip", "-details", "link", "show", iface],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to inspect CAN interface {iface!r}: {res.stderr.strip() or res.stdout.strip()}"
        )
    info = parse_ip_link_details(res.stdout, iface)
    if not info["is_up"]:
        raise RuntimeError(f"CAN interface {iface!r} is not UP (flags={info['flags']})")
    if info["bitrate"] != expected_bitrate:
        raise RuntimeError(
            f"CAN interface {iface!r} bitrate is {info['bitrate']!r}, expected {expected_bitrate}"
        )
    if info["listen_only_on"]:
        raise RuntimeError(f"CAN interface {iface!r} has listen-only ON (must be off)")
    return info


def discover_and_verify_can(
    can_override: str | None = None,
    net_root: Path = Path("/sys/class/net"),
    expected_bitrate: int = 1_000_000,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> tuple[str, dict[str, Any]]:
    """Discover the `gs_usb` CAN interface (or validate `can_override`) and verify its link."""
    if can_override:
        iface = can_override
    else:
        matches = find_gs_usb_can_interfaces(net_root=net_root)
        if not matches:
            raise RuntimeError(
                f"No gs_usb ({DEFAULT_GS_USB_PRODUCT_PREFIX}) CAN interface found under {net_root}"
            )
        if len(matches) > 1:
            raise RuntimeError(
                f"Multiple gs_usb CAN interfaces found ({matches}); pass --can explicitly"
            )
        iface = matches[0]
    info = verify_can_link(iface, expected_bitrate=expected_bitrate, runner=runner)
    return iface, info


def make_piper_fk_height_fn() -> Callable[[np.ndarray], float]:
    """Build a flange Z-height evaluator (in mm) using `piper_sdk` forward kinematics."""
    from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics  # type: ignore[import-not-found]

    fk = C_PiperForwardKinematics(1)

    def _flange_height_mm(q_deg: np.ndarray) -> float:
        q_rad = np.radians(np.asarray(q_deg, dtype=np.float64)).tolist()
        return float(fk.CalFK(q_rad)[-1][2])

    return _flange_height_mm


@dataclass(frozen=True)
class SafetyBounds:
    """Effective joint (deg) and gripper (mm) limits for rollout clamping."""

    lower_deg: np.ndarray
    upper_deg: np.ndarray
    gripper_min_mm: float
    gripper_max_mm: float
    min_flange_height_mm: float = DEFAULT_MIN_FLANGE_HEIGHT_MM


def compute_effective_bounds(
    hw_lower_deg: Sequence[float] | np.ndarray,
    hw_upper_deg: Sequence[float] | np.ndarray,
    hw_gripper_max_mm: float,
    *,
    start_q_deg: Sequence[float] | np.ndarray | None = None,
    max_excursion_deg: float | None = None,
    clamp_dataset_bounds: bool = False,
    dataset_min_rad_m: np.ndarray = DATASET_ACTION_MIN_RAD_M,
    dataset_max_rad_m: np.ndarray = DATASET_ACTION_MAX_RAD_M,
    min_flange_height_mm: float = DEFAULT_MIN_FLANGE_HEIGHT_MM,
) -> SafetyBounds:
    """Intersect hardware limits (with J6 +/-120 deg), optional dataset bounds, and excursion cap."""
    lower = np.asarray(hw_lower_deg, dtype=np.float64).copy()
    upper = np.asarray(hw_upper_deg, dtype=np.float64).copy()
    if lower.shape != (6,) or upper.shape != (6,):
        raise ValueError("hw_lower_deg and hw_upper_deg must have shape (6,)")

    # Conservative J6 limit per piper_info.md / gello_relative.py.
    lower[5] = max(lower[5], -DEFAULT_J6_CONSERVATIVE_LIMIT_DEG)
    upper[5] = min(upper[5], DEFAULT_J6_CONSERVATIVE_LIMIT_DEG)

    gripper_min_mm = 0.0
    gripper_max_mm = float(hw_gripper_max_mm)
    if gripper_max_mm <= 0:
        raise ValueError(f"hw_gripper_max_mm must be > 0, got {hw_gripper_max_mm}")

    if clamp_dataset_bounds:
        ds_lo_deg, ds_lo_mm = policy_to_piper_deg_mm(dataset_min_rad_m)
        ds_hi_deg, ds_hi_mm = policy_to_piper_deg_mm(dataset_max_rad_m)
        lower = np.maximum(lower, ds_lo_deg)
        upper = np.minimum(upper, ds_hi_deg)
        gripper_min_mm = max(gripper_min_mm, ds_lo_mm)
        gripper_max_mm = min(gripper_max_mm, ds_hi_mm)

    if max_excursion_deg is not None:
        exc = float(max_excursion_deg)
        if not np.isfinite(exc) or exc <= 0:
            raise ValueError(f"max_excursion_deg must be > 0, got {max_excursion_deg}")
        if start_q_deg is None:
            raise ValueError("start_q_deg is required when max_excursion_deg is set")
        q0 = np.asarray(start_q_deg, dtype=np.float64)
        if q0.shape != (6,):
            raise ValueError(f"start_q_deg must have shape (6,), got {q0.shape}")
        lower = np.maximum(lower, q0 - exc)
        upper = np.minimum(upper, q0 + exc)

    if np.any(lower > upper):
        bad = (np.where(lower > upper)[0] + 1).tolist()
        raise SafetyViolation(
            f"Empty joint bounds after intersecting limits on joints {bad}: "
            f"lower={lower.tolist()}, upper={upper.tolist()}"
        )
    if gripper_min_mm > gripper_max_mm:
        raise SafetyViolation(
            f"Empty gripper bounds [{gripper_min_mm:.2f}, {gripper_max_mm:.2f}] mm"
        )

    return SafetyBounds(
        lower_deg=lower,
        upper_deg=upper,
        gripper_min_mm=gripper_min_mm,
        gripper_max_mm=gripper_max_mm,
        min_flange_height_mm=float(min_flange_height_mm),
    )


def clamp_initial_resting_pose(
    q0_deg: Sequence[float] | np.ndarray,
    lower_deg: Sequence[float] | np.ndarray,
    upper_deg: Sequence[float] | np.ndarray,
    *,
    max_j2_j3_sag_deg: float = DEFAULT_MAX_INITIAL_J2_J3_SAG_DEG,
) -> np.ndarray:
    """Validate startup resting pose and clamp minor J2/J3 gravity sag inside joint limits.

    When disabled at rest, Piper J2/J3 can settle slightly past 0 deg on the mechanical
    stop (mirroring `calibration/recover_piper_hold.py`). Only J2/J3 excess up to
    `max_j2_j3_sag_deg` (default 3.0 deg) is permitted, and the returned holding command
    is strictly clamped inside `[lower_deg, upper_deg]` so commanded targets never exceed
    hardware or effective bounds.
    """
    q0 = np.asarray(q0_deg, dtype=np.float64)
    lo = np.asarray(lower_deg, dtype=np.float64)
    hi = np.asarray(upper_deg, dtype=np.float64)
    if q0.shape != (6,) or lo.shape != (6,) or hi.shape != (6,):
        raise ValueError("q0_deg, lower_deg, and upper_deg must have shape (6,)")
    if not np.isfinite(q0).all():
        raise SafetyViolation(f"Non-finite initial pose q0_deg: {q0.tolist()}")
    sag_limit = float(max_j2_j3_sag_deg)
    if not np.isfinite(sag_limit) or sag_limit < 0.0:
        raise ValueError(f"max_j2_j3_sag_deg must be >= 0, got {max_j2_j3_sag_deg}")

    holding = np.clip(q0, lo, hi)
    excess = np.abs(q0 - holding)
    non_j2_j3_bad = excess[[0, 3, 4, 5]] > 1e-6
    j2_j3_excess = float(np.max(excess[[1, 2]]))
    if np.any(non_j2_j3_bad) or j2_j3_excess > sag_limit + 1e-6:
        raise SafetyViolation(
            f"Initial pose q0_deg={q0.tolist()} outside bounds [{lo.tolist()}, {hi.tolist()}] "
            f"(excess={np.round(excess, 3).tolist()}, allowed J2/J3 resting sag <= {sag_limit:.1f} deg)"
        )
    return holding


@dataclass(frozen=True)
class SafetyStepResult:
    """Output of one safety filter evaluation."""

    command_deg: np.ndarray
    gripper_mm: float
    flange_height_mm: float
    clamped: bool
    workspace_blocked: bool


class SafetyFilter:
    """Stateful safety pipeline: finite check -> bounds clamp -> ramp -> FK height guard."""

    def __init__(
        self,
        initial_command_deg: np.ndarray,
        bounds: SafetyBounds,
        flange_height_fn: Callable[[np.ndarray], float],
        max_speed_deg: float = 15.0,
        max_accel_deg: float = 60.0,
    ) -> None:
        if max_speed_deg <= 0 or max_accel_deg <= 0:
            raise ValueError("max_speed_deg and max_accel_deg must be positive")
        self.bounds = bounds
        self.flange_height_fn = flange_height_fn
        self.max_speed_deg = float(max_speed_deg)
        self.max_accel_deg = float(max_accel_deg)

        q0 = np.asarray(initial_command_deg, dtype=np.float64).copy()
        if q0.shape != (6,) or not np.isfinite(q0).all():
            raise SafetyViolation(f"Invalid initial_command_deg: {q0}")
        z0 = float(flange_height_fn(q0))
        if not np.isfinite(z0) or z0 < bounds.min_flange_height_mm:
            raise SafetyViolation(
                f"Initial flange height {z0:.2f} mm is below {bounds.min_flange_height_mm:.1f} mm guard"
            )
        self.command_deg = q0
        self.velocity_deg_s = np.zeros(6, dtype=np.float64)

    def check_measured_height(self, measured_deg: np.ndarray) -> float:
        """Verify current measured arm flange height is above the table guard."""
        z = float(self.flange_height_fn(measured_deg))
        if not np.isfinite(z) or z < self.bounds.min_flange_height_mm:
            raise SafetyViolation(
                f"Measured flange height {z:.2f} mm fell below {self.bounds.min_flange_height_mm:.1f} mm"
            )
        return z

    def step(
        self,
        target_rad_m: np.ndarray,
        dt: float,
        measured_deg: np.ndarray | None = None,
    ) -> SafetyStepResult:
        """Validate, clamp, slew-limit, and FK-guard one 7-DoF policy target."""
        if measured_deg is not None:
            self.check_measured_height(measured_deg)

        raw_deg, raw_gripper_mm = policy_to_piper_deg_mm(target_rad_m)

        clamped_target_deg = np.clip(raw_deg, self.bounds.lower_deg, self.bounds.upper_deg)
        clamped_gripper_mm = float(
            np.clip(raw_gripper_mm, self.bounds.gripper_min_mm, self.bounds.gripper_max_mm)
        )
        bounds_clamped = bool(
            np.any(np.abs(clamped_target_deg - raw_deg) > 1e-6)
            or abs(clamped_gripper_mm - raw_gripper_mm) > 1e-4
        )

        ramped_deg, next_vel = advance_ramped(
            self.command_deg,
            self.velocity_deg_s,
            clamped_target_deg,
            self.max_speed_deg,
            self.max_accel_deg,
            dt,
        )
        clipped_ramped = np.clip(ramped_deg, self.bounds.lower_deg, self.bounds.upper_deg)
        next_vel = np.where(clipped_ramped != ramped_deg, 0.0, next_vel)

        guarded_deg, workspace_blocked = workspace_target(
            self.command_deg,
            clipped_ramped,
            self.flange_height_fn,
            minimum=self.bounds.min_flange_height_mm,
        )
        if workspace_blocked:
            next_vel = np.zeros(6, dtype=np.float64)

        self.command_deg = guarded_deg.copy()
        self.velocity_deg_s = next_vel
        z_cmd = float(self.flange_height_fn(self.command_deg))
        if not np.isfinite(z_cmd) or z_cmd < self.bounds.min_flange_height_mm:
            raise SafetyViolation(
                f"Guarded command flange height {z_cmd:.2f} mm below {self.bounds.min_flange_height_mm:.1f} mm"
            )

        return SafetyStepResult(
            command_deg=self.command_deg.copy(),
            gripper_mm=clamped_gripper_mm,
            flange_height_mm=z_cmd,
            clamped=bool(bounds_clamped or workspace_blocked),
            workspace_blocked=bool(workspace_blocked),
        )
