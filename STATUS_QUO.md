# Real-Robot Rollout Status Quo

> **Last updated:** 2026-12-13  
> **Reference plan:** [`ROLLOUT_PLAN.md`](./ROLLOUT_PLAN.md)

---

## 1. Executive Summary

* **Task 1 (Mac Mini Policy Server):** Complete and verified on `mps` (`DDIM-10`).
* **Task 2 (Jetson Rollout Client & Safety Stack):** Complete, synced to `jetson-eth:/home/arnav/diffpol/rollout/`, and passing unit tests on both Mac and Jetson.
* **Stage A (Offline Loopback Parity over Cat 6a Ethernet):** **PASSED** (`max_abs_diff = 0.000000e+00` across all 132 frames of Episode 14).
* **Stage B (Jetson `--dry-run` with Live Hardware):** **Blocked on Piper arm power** — Orbbec cameras and `can0` discovery/link checks pass, but the Piper arm is currently powered off (`0` CAN frames on `can0`), so `ProcessFeedback` cleanly aborts at preflight.
* **Stage C (Supervised Live `--execute` Rollout):** **Pending** Stage B completion and physical workspace/E-stop setup.

*(No background `policy_server.py` process is currently running; TCP port `8080` on the Mac Mini is free.)*

---

## 2. Implemented Files & Synced State

### Mac Mini (`/Users/arnav/diffpol`)
| File | Purpose | Notes |
|---|---|---|
| `rollout_protocol.py` | Stdlib + NumPy TCP wire protocol | Uses length-prefixed JSON header + raw little-endian bytes (`MAX_FRAME_BYTES = 16 MiB`) instead of `pickle` to avoid NumPy 2.x (Mac) ↔ NumPy 1.21.5 (Jetson) incompatibility. Commands: `PING`, `RESET`, `OBSERVE`, `PREDICT`. |
| `policy_server.py` | Mac Mini `mps` Diffusion Policy TCP server | `PolicyEngine` loads `outputs/train/sockball_bowl_dp_all16/checkpoints/last/pretrained_model`, swaps scheduler to `DDIM` (`--num-inference-steps 10`), runs `--warmup-runs 3` + `torch.mps.synchronize()`, duplicates frame 0 to fill `n_obs_steps=2` (matching `DiffusionPolicy.select_action`), and serves `10.10.10.1:8080` (`SO_REUSEADDR`, `TCP_NODELAY`, clean `obs_history` reset on disconnect). |
| `rollout/__init__.py` | Rollout package marker | — |
| `rollout/piper_safety.py` | CAN discovery, unit conversion, bounds, FK & safety guards | Reuses `ProcessFeedback` (`calibration/process_feedback.py`) and `CommandLatch`, `StallGuard`, `advance_ramped`, `workspace_target` (`calibration/gello_relative.py`). Centralizes `rad`/`m` ↔ `deg`/`mm` ↔ SDK `0.001°`/`0.001 mm` conversions, discovers `gs_usb` (`1d50/606f`) via `/sys/class/net/can*/device/uevent` + `ip -details link show`, clamps J6 to `±120°`, enforces `C_PiperForwardKinematics(1)` `flange_height >= 140.0 mm`, and supports optional dataset-bounds and `--max-excursion-deg` clamping. |
| `rollout/rollout_client.py` | Jetson 15 Hz async rollout client | Defaults to `--dry-run`. Connects `C_PiperInterface_V2` with `ConnectPort(piper_init=False)` and CAN RX filters `[0x473, 0x47E, 0x2A1]`. Reuses `OrbbecCameraSession` (`CV2L7610012F` context, `CV2L7610005W` wrist, `1280x800@30`, `lock_auto=True`), converts `BGR → RGB` `(320, 200)` `INTER_AREA`, serializes chronological `OBSERVE`/`PREDICT` in `InferenceWorker` into step-indexed `ActionQueue`, enforces `0.30 s` watchdog + `STOP` file + `CommandLatch.freeze()` (never calls `MotionCtrl_1(1, 0, 0)`), and logs per-step JSONL to `/home/arnav/diffpol/rollout/logs/`. |
| `tests/test_protocol_and_server.py` | Protocol, `PolicyEngine`, and Mac TCP loopback tests | Covers framing/validation, Episode 14 parity, and live `127.0.0.1` `mps` TCP round-trips. |
| `tests/test_rollout_client.py` | Unit tests for Jetson safety, queue, camera & client logic | Covers unit conversions, sysfs/`ip link` CAN parsing, bounds/FK/ramping guards, `ActionQueue` chunk merge, `InferenceWorker` ordering, and `--dry-run`/`STOP` CLI checks. |
| `tests/stage_a_client.py` | Stage A Ethernet loopback parity test client | Stdlib + NumPy + `rollout_protocol` only (Python 3.10+ compatible). |

### Jetson Orin Nano (`jetson-eth:/home/arnav/diffpol`)
Synced copies of the rollout files are deployed at:
* `/home/arnav/diffpol/rollout/__init__.py`
* `/home/arnav/diffpol/rollout/rollout_protocol.py`
* `/home/arnav/diffpol/rollout/piper_safety.py`
* `/home/arnav/diffpol/rollout/rollout_client.py`
* `/home/arnav/diffpol/rollout/stage_a_client.py`
* `/home/arnav/diffpol/tests/test_rollout_client.py`

---

## 3. Verification Results Observed

### Unit & Server Tests
* `tests/test_protocol_and_server.py` (Mac `/Users/arnav/diffpol/.venv/bin/python`, `mps` + `127.0.0.1` loopback): **8/8 passed**.
* `tests/test_rollout_client.py`:
  * Mac (`/Users/arnav/diffpol/.venv/bin/python`, Python 3.12.12): **13/13 passed**.
  * Jetson (`/home/arnav/orbbec_env/bin/python`, Python 3.10.12): **13/13 passed**.

### Stage A — Offline Loopback Parity (`10.10.10.2` Jetson → `10.10.10.1:8080` Mac `mps`, `DDIM-10`, `seed=42`)
Evaluated all `132` frames of `first_dataset` Episode 14 (`17` `PREDICT` chunks + `115` `OBSERVE` steps):
* **Numerical parity vs. `validate_diffusion.py`:** `max_abs_diff = 0.000000e+00`, `mean_abs_diff = 0.000000e+00`, zero `NaN`/`Inf`.
* **Server `PREDICT` `infer_ms`:** min `180.92 ms`, median `182.90 ms`, p95 `198.87 ms`, max `226.07 ms`, mean `186.90 ms`.
* **Client `PREDICT` `rtt_ms`:** min `188.02 ms`, median `190.98 ms`, p95 `209.06 ms`, max `242.41 ms`, mean `195.50 ms`.
* **Client `OBSERVE` `obs_rtt_ms` (`384 KB` frames):** min `5.07 ms`, median `6.31 ms`, p95 `7.96 ms`, max `8.61 ms`, mean `6.48 ms`.

### Stage B — Jetson Hardware & `--dry-run` Check
* **CAN interface (`can0`):** `discover_and_verify_can()` detected `can0` (`gs_usb`, `1d50:606f`, `<NOARP,UP,LOWER_UP,ECHO>`, `bitrate 1000000`, `listen_only_on: False`); built-in `can1` (`mttcan`) is `DOWN`.
* **Orbbec Gemini 305 cameras:** Standalone read-only check of `OrbbecCameraSession(context_serial='CV2L7610012F', wrist_serial='CV2L7610005W', width=1280, height=800, fps=30, lock_auto=True, warmup_seconds=3.0)` opened with `errors: []`, preprocessed `(200, 320, 3)` `uint8` RGB frames cleanly, and closed cleanly.
* **Dry-run execution:** `rollout_client.py --host 10.10.10.1 --port 8080 --max-steps 60 --dry-run` aborted safely at CAN preflight with `RuntimeError('Incomplete arm feedback')` because the Piper arm is currently powered off (`timeout 2 candump -t a -n 10 can0` recorded `0` frames).

---

## 4. Implementation Notes & Deviations from `ROLLOUT_PLAN.md`

1. **`OrbbecCameraSession` class name:** `data_collection/record_episodes.py` defines `OrbbecCameraSession` (there is no `OrbbecCameraManager` in the repo).
2. **`piper_init=False` placement:** `piper_sdk`'s `C_PiperInterface_V2` takes `piper_init=False` in `ConnectPort(piper_init=False)`, not in `C_PiperInterface_V2.__init__`.
3. **`generate_actions` slicing:** In `lerobot==0.4.4`, `DiffusionModel.generate_actions(batch)` already slices `[n_obs_steps - 1 : n_obs_steps - 1 + n_action_steps]` and returns `(B, 8, 7)` directly.
4. **MPS `DDIM-10` chunk latency:** Measured `~183 ms` (`~191 ms` RTT, max `242 ms`) on the Mac Mini rather than the `~59 ms` estimate in `ROLLOUT_PLAN.md`. Default `--prefetch-threshold 4` (`267 ms` remaining at `15 Hz`) covers up to `max 242 ms`; pass `--prefetch-threshold 5` (`333 ms`) if extra latency margin is needed.

---

## 5. Next Steps to Run Stage B & Stage C

1. **Power on the AgileX Piper arm** (verify CAN frames arrive on `can0` and arm is in a safe starting pose above `140 mm` flange height).
2. **Start the Mac Mini Policy Server:**
   ```bash
   /Users/arnav/diffpol/.venv/bin/python /Users/arnav/diffpol/policy_server.py --host 10.10.10.1 --port 8080 --device mps --num-inference-steps 10
   ```
3. **Run Stage B (`--dry-run` on Jetson, motors not commanded):**
   ```bash
   ssh jetson-eth "/home/arnav/orbbec_env/bin/python /home/arnav/diffpol/rollout/rollout_client.py --host 10.10.10.1 --port 8080 --max-steps 60 --dry-run"
   ```
   Inspect the generated JSONL log under `/home/arnav/diffpol/rollout/logs/` on the Jetson to confirm live CAN telemetry, `queue_len > 0` throughout, and smooth predicted joint deltas.
4. **Run Stage C (Supervised `--execute` with hardware E-stop / `touch /home/arnav/diffpol/STOP` ready):**
   ```bash
   ssh jetson-eth "/home/arnav/orbbec_env/bin/python /home/arnav/diffpol/rollout/rollout_client.py --host 10.10.10.1 --port 8080 --execute --max-excursion-deg 15 --max-speed-deg 15 --clamp-dataset-bounds"
   ```
