#!/usr/bin/env python3
"""Stage A offline loopback parity client for Mac policy_server.py.

Uses Python 3.10+ stdlib + numpy + rollout_protocol only (no torch/lerobot) so
the exact same script runs both locally on Mac and over Ethernet on Jetson.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Support running either from repo tests/ (parent has rollout_protocol.py)
# or from Jetson rollout/ (same directory has rollout_protocol.py).
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if (_candidate / "rollout_protocol.py").is_file():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

import rollout_protocol as proto  # noqa: E402


def _summarize_ms(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def _format_stats_line(label: str, stats: dict[str, float]) -> str:
    return (
        f"{label:10s}: min={stats['min']:6.2f} ms | "
        f"median={stats['median']:6.2f} ms | "
        f"p95={stats['p95']:6.2f} ms | "
        f"max={stats['max']:6.2f} ms | "
        f"mean={stats['mean']:6.2f} ms"
    )


def run_stage_a(
    host: str,
    port: int,
    data_path: Path,
    *,
    seed: int = 42,
    chunk_size: int = 8,
    max_abs_tol: float = 1e-3,
    timeout: float = 15.0,
) -> dict[str, Any]:
    if chunk_size <= 0 or chunk_size > proto.ACTION_SHAPE[0]:
        raise ValueError(
            f"chunk_size must be in [1, {proto.ACTION_SHAPE[0]}], got {chunk_size}"
        )

    with np.load(data_path) as npz:
        context_rgb = np.ascontiguousarray(npz["context_rgb"], dtype=np.uint8)
        wrist_rgb = np.ascontiguousarray(npz["wrist_rgb"], dtype=np.uint8)
        state_rad_m = np.ascontiguousarray(npz["state_rad_m"], dtype=np.float32)
        ref_actions = np.ascontiguousarray(npz["actions"], dtype=np.float32)
        ref_actions_uint8 = (
            np.ascontiguousarray(npz["actions_uint8"], dtype=np.float32)
            if "actions_uint8" in npz
            else None
        )

    num_frames = int(context_rgb.shape[0])
    if (
        wrist_rgb.shape[0] != num_frames
        or state_rad_m.shape[0] != num_frames
        or ref_actions.shape != (num_frames, 7)
    ):
        raise ValueError(
            f"Inconsistent array shapes in {data_path}: "
            f"context={context_rgb.shape}, wrist={wrist_rgb.shape}, "
            f"state={state_rad_m.shape}, actions={ref_actions.shape}"
        )

    executed = np.empty((num_frames, 7), dtype=np.float32)
    infer_ms_list: list[float] = []
    server_total_ms_list: list[float] = []
    rtt_ms_list: list[float] = []
    observe_rtt_ms_list: list[float] = []

    current_chunk: np.ndarray | None = None
    predict_count = 0
    observe_count = 0

    print(f"Loaded {data_path} ({num_frames} frames)")
    print(f"Connecting to policy_server at {host}:{port} (timeout={timeout}s)...")

    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        proto.send_message(sock, {"cmd": "PING"})
        ping_resp, _ = proto.recv_message(sock)
        if not ping_resp.get("ok"):
            raise RuntimeError(f"PING failed: {ping_resp}")
        print(
            "PING OK: "
            f"device={ping_resp.get('device')} "
            f"num_inference_steps={ping_resp.get('num_inference_steps')} "
            f"n_obs_steps={ping_resp.get('n_obs_steps')} "
            f"n_action_steps={ping_resp.get('n_action_steps')}"
        )

        proto.send_message(sock, {"cmd": "RESET", "seed": int(seed)})
        reset_resp, _ = proto.recv_message(sock)
        if not reset_resp.get("ok"):
            raise RuntimeError(f"RESET failed: {reset_resp}")
        print(f"RESET OK (seed={seed})")

        t_loop0 = time.perf_counter()
        for t in range(num_frames):
            ctx_t = context_rgb[t]
            wrist_t = wrist_rgb[t]
            state_t = state_rad_m[t]

            if t % chunk_size == 0:
                req_h, req_p = proto.pack_observation(
                    ctx_t, wrist_t, state_t, cmd="PREDICT", step=t
                )
                t0 = time.perf_counter()
                proto.send_message(sock, req_h, req_p)
                resp_h, resp_p = proto.recv_message(sock)
                t1 = time.perf_counter()

                if not resp_h.get("ok"):
                    raise RuntimeError(f"PREDICT failed at step {t}: {resp_h}")

                chunk = proto.unpack_actions(resp_p)
                if chunk.shape != proto.ACTION_SHAPE:
                    raise RuntimeError(
                        f"Unexpected PREDICT shape at step {t}: {chunk.shape}"
                    )
                if not np.isfinite(chunk).all():
                    raise RuntimeError(f"Non-finite (NaN/Inf) actions at step {t}")

                rtt_ms = (t1 - t0) * 1000.0
                infer_ms = float(resp_h["infer_ms"])
                total_ms = float(resp_h.get("total_ms", infer_ms))

                rtt_ms_list.append(rtt_ms)
                infer_ms_list.append(infer_ms)
                server_total_ms_list.append(total_ms)
                current_chunk = chunk
                predict_count += 1
                executed[t] = current_chunk[0]
            else:
                req_h, req_p = proto.pack_observation(
                    ctx_t, wrist_t, state_t, cmd="OBSERVE", step=t
                )
                t0 = time.perf_counter()
                proto.send_message(sock, req_h, req_p)
                resp_h, _ = proto.recv_message(sock)
                t1 = time.perf_counter()

                if not resp_h.get("ok"):
                    raise RuntimeError(f"OBSERVE failed at step {t}: {resp_h}")
                if current_chunk is None:
                    raise RuntimeError(f"Missing chunk at intermediate step {t}")

                observe_rtt_ms_list.append((t1 - t0) * 1000.0)
                observe_count += 1
                executed[t] = current_chunk[t % chunk_size]

        wall_s = time.perf_counter() - t_loop0

    if not np.isfinite(executed).all():
        raise RuntimeError("Non-finite values in executed action trajectory")

    diff_f32 = np.abs(executed - ref_actions)
    max_abs_f32 = float(np.max(diff_f32))
    mean_abs_f32 = float(np.mean(diff_f32))

    max_abs_u8: float | None = None
    mean_abs_u8: float | None = None
    if ref_actions_uint8 is not None:
        diff_u8 = np.abs(executed - ref_actions_uint8)
        max_abs_u8 = float(np.max(diff_u8))
        mean_abs_u8 = float(np.mean(diff_u8))

    infer_stats = _summarize_ms(infer_ms_list)
    server_total_stats = _summarize_ms(server_total_ms_list)
    rtt_stats = _summarize_ms(rtt_ms_list)
    observe_stats = _summarize_ms(observe_rtt_ms_list)

    print("\n=== Stage A Offline Loopback Parity Report ===")
    print(
        f"Frames={num_frames}, PREDICT chunks={predict_count}, "
        f"OBSERVE steps={observe_count}, total_loop_time={wall_s:.3f}s"
    )
    print("NaN/Inf detected: False")
    if max_abs_u8 is not None and mean_abs_u8 is not None:
        print(
            f"Parity vs uint8-quantized select_action (seed={seed}): "
            f"max_abs_diff={max_abs_u8:.6e}, mean_abs_diff={mean_abs_u8:.6e}"
        )
    print(
        f"Comparison vs unquantized float32 validate_diffusion (seed={seed}): "
        f"max_abs_diff={max_abs_f32:.6e}, mean_abs_diff={mean_abs_f32:.6e}"
    )
    print("Per-chunk PREDICT latency:")
    print("  " + _format_stats_line("infer_ms", infer_stats))
    print("  " + _format_stats_line("total_ms", server_total_stats))
    print("  " + _format_stats_line("rtt_ms", rtt_stats))
    print("Intermediate OBSERVE latency:")
    print("  " + _format_stats_line("obs_rtt_ms", observe_stats))

    primary_diff = max_abs_u8 if max_abs_u8 is not None else max_abs_f32
    passed = (
        primary_diff <= max_abs_tol
        and max_abs_f32 <= max_abs_tol
        and predict_count == (num_frames + chunk_size - 1) // chunk_size
    )
    print(f"Stage A Parity Status: {'PASS' if passed else 'FAIL'} (tol={max_abs_tol:.1e})")
    if not passed:
        raise AssertionError(
            f"Parity check failed: primary_diff={primary_diff:.6e}, "
            f"float32_diff={max_abs_f32:.6e}, tol={max_abs_tol:.1e}"
        )

    return {
        "num_frames": num_frames,
        "predict_count": predict_count,
        "observe_count": observe_count,
        "max_abs_diff_f32": max_abs_f32,
        "mean_abs_diff_f32": mean_abs_f32,
        "max_abs_diff_u8": max_abs_u8,
        "mean_abs_diff_u8": mean_abs_u8,
        "infer_ms": infer_stats,
        "total_ms": server_total_stats,
        "rtt_ms": rtt_stats,
        "observe_rtt_ms": observe_stats,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage A offline loopback parity client for policy_server.py."
    )
    parser.add_argument("--host", type=str, default="10.10.10.1", help="Policy server host.")
    parser.add_argument("--port", type=int, default=8080, help="Policy server port.")
    parser.add_argument("--data", type=Path, required=True, help="Path to ep14_parity.npz.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed sent in RESET.")
    parser.add_argument("--chunk-size", type=int, default=8, help="Actions executed per chunk.")
    parser.add_argument(
        "--max-abs-tol",
        type=float,
        default=1e-3,
        help="Maximum allowed absolute action diff.",
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="TCP socket timeout (s).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_stage_a(
        host=args.host,
        port=args.port,
        data_path=args.data,
        seed=args.seed,
        chunk_size=args.chunk_size,
        max_abs_tol=args.max_abs_tol,
        timeout=args.timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
