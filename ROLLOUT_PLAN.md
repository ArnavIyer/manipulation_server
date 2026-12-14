# Real-Robot Rollout Plan: Mac Mini Policy Server + Jetson Robot Client

> **Purpose:** Complete implementation and verification plan for running live Diffusion Policy rollout on the AgileX Piper arm using the Mac Mini M4 Pro for inference and the Jetson Orin Nano Super for sensors/actuation over the direct Cat 6a Ethernet link.

---

## 1. Current State & Verified Environment

### Network (Configured & Verified)
| Node | Ethernet Interface | Static IP | Wi-Fi Interface (Internet) | Link Metrics |
|---|---|---|---|---|
| **Mac Mini M4 Pro** (Inference Server) | `en0` (`Ethernet`) | `10.10.10.1/24` (no router) | `en1` (`192.168.47.42/24`) | `1000baseT` full-duplex, macOS firewall disabled |
| **Jetson Orin Nano Super** (Robot Client) | `enP8p1s0` (`Wired connection 1`) | `10.10.10.2/24` (`never-default yes`) | `wlP1p1s0` (`192.168.47.184/24`) | `1000 Mbps`, `ufw` not installed |

* **SSH over Ethernet:** `ssh jetson-eth` is configured in `/Users/arnav/.ssh/config` (`Host jetson-eth` → `10.10.10.2`, user `arnav`, key `~/.ssh/id_ed25519`). `Host jetson` (`192.168.47.184` over Wi-Fi) remains untouched.
* **Measured link performance:**
  * Ping RTT: `0.40 ms` avg (Jetson → Mac), `0.82 ms` avg (Mac → Jetson), `0%` packet loss.
  * TCP throughput on `10.10.10.1:8080`: `928–951 Mbps` (no firewall blocks).

### Python Environments & Installed Packages
* **Mac Mini (`/Users/arnav/diffpol/.venv/bin/python`):** Python 3.12 with `torch` (`mps`), `lerobot==0.4.4`, `cv2`, `PIL`, `numpy`, `av`, `matplotlib`. (`grpc` and `zmq` are **not** installed.)
* **Jetson (`/home/arnav/orbbec_env/bin/python`):** Python 3.10.12 with `pyorbbecsdk`, `piper_sdk`, `can` (`python-can`), `cv2`, `numpy`, `scipy`, `zmq`. (`grpc` is **not** installed.)
  * *Note:* `/home/arnav/diffpol/.venv/bin/python` on the Jetson has `lerobot` and `piper_sdk`, **but** is missing `can`, `scipy`, and `zmq`. Use `/home/arnav/orbbec_env/bin/python` for the Jetson rollout client (or install missing deps if you consolidate later).

### Verified Jetson Hardware (`lsusb` & `ip link`)
* **Cameras:** Two Orbbec Gemini 305 RGB cameras (`2bc5:0840`) on USB 3.0 (`Bus 002`):
  * Context (overhead): serial `CV2L7610012F`
  * Wrist: serial `CV2L7610005W`
* **Arm CAN adapter:** `1d50:606f` (`gs_usb`, USB `1-2.1:1.0`) currently enumerated as `can0` (`bitrate 1000000`, `UP`), while built-in `mttcan` is `can1` (`DOWN`). **Important:** `can0`/`can1` can swap across reboots (`piper_info.md`), so discover the interface dynamically by `gs_usb` driver / `ethtool -i` rather than hardcoding `can0` or `can1`.
* **GELLO Dynamixel leader (`0403:6014` FT232H):** Not used during autonomous policy rollout.

---

## 2. Policy & Data Contract (Must Match Exactly)

From `/Users/arnav/diffpol/HANDOFF.md`, `/Users/arnav/diffpol/outputs/train/sockball_bowl_dp_all16/checkpoints/last/pretrained_model/config.json`, and `/Users/arnav/diffpol/first_dataset/meta/stats.json`:

* **Checkpoint (all 16 episodes):** `/Users/arnav/diffpol/outputs/train/sockball_bowl_dp_all16/checkpoints/last/pretrained_model`
* **Control Rate:** `15 FPS` (`66.7 ms` per step).
* **Temporal Windows:** `n_obs_steps = 2`, `horizon = 16`, `n_action_steps = 8` (`533 ms` of trajectory per chunk).
* **Inputs (per frame):**
  * `observation.images.context`: RGB `uint8` `(200, 320, 3)` → normalized to `float32` `(1, 3, 200, 320)` in `[0, 1]` before `preprocessor` (`MEAN_STD`).
  * `observation.images.wrist`: RGB `uint8` `(200, 320, 3)` → normalized to `float32` `(1, 3, 200, 320)` in `[0, 1]` before `preprocessor` (`MEAN_STD`).
  * `observation.state`: `float32` `(7,)` = `[j1, j2, j3, j4, j5, j6, gripper]` in **radians** and **meters**.
* **Output (per step):**
  * `action`: `float32` `(7,)` = `[j1, j2, j3, j4, j5, j6, gripper]` in **radians** and **meters** (`postprocessor` unnormalizes `MIN_MAX`).
* **Inference Scheduler (Mac `mps`):**
  * Override `DDPM (100)` with `DDIMScheduler` at `num_inference_steps = 10` (or `16`), using `_make_noise_scheduler("DDIM", ...)` as in `/Users/arnav/diffpol/validate_diffusion.py` (~`58.8 ms/chunk`).
* **Training Dataset Bounds (`first_dataset/meta/stats.json`, `action`):**
  * `min`: `[-0.883, 0.000, -1.218, -0.351, -0.133, 0.942, 0.000]` (`[rad×6, m]`)
  * `max`: `[+0.591, +1.651, 0.000, +0.252, +0.613, +1.548, +0.100]` (`[rad×6, m]`)

---

## 3. Architecture Decision: Custom Lightweight TCP Protocol vs. `lerobot.async_inference`

Do **not** try to run `lerobot.async_inference.policy_server` / `robot_client` unmodified—three blockers were identified in the installed `lerobot==0.4.4` code:
1. `grpcio` is not installed in either venv.
2. `lerobot/async_inference/constants.py` only supports `so100_follower`, `so101_follower`, `bi_so_follower`, and `omx_follower` (no AgileX Piper or `pyorbbecsdk` dual-Orbbec support).
3. `PolicyServer._get_action_chunk()` calls `self.policy.predict_action_chunk(observation)` directly, whereas `DiffusionPolicy.predict_action_chunk()` in `lerobot/policies/diffusion/modeling_diffusion.py` reads `self._queues`—which is only populated inside `select_action()`, not `predict_action_chunk()`—and does not configure `DDIM-10`.

**Recommended Design:** Write a clean, minimal, stdlib-only (`socket` + `struct` + `pickle` or raw bytes) **Mac Policy Server** + **Jetson Rollout Client**:
* Zero new package dependencies on either machine.
* Uncompressed RGB frames (`2 × 320 × 200 × 3 = 384 KB`) + state (`28 B`) take `< 4 ms` over the `930 Mbps` Cat 6a link (no JPEG artifacts vs. training distribution, or optional lossless/high-quality JPEG if desired).
* Explicit episode `reset()`, `n_obs_steps=2` queue handling, and `DDIM-10` scheduler setup on the Mac.

---

## 4. Existing Jetson Code to Reuse

Inspect and reuse these proven components on the Jetson (do **not** use GELLO leader teleop during rollout):

1. **Camera streaming & exposure lock** — `jetson:/home/arnav/diffpol/data_collection/record_episodes.py`:
   * `OrbbecCameraManager` & `OrbbecStream`: Discovers both Gemini 305 cameras by serial (`CV2L7610012F`, `CV2L7610005W`), warms up, freezes auto-exposure & auto-white-balance (`lock_device_auto_controls`), and continuously updates `.latest` frames in background threads.
2. **Image & state formatting** — `jetson:/home/arnav/diffpol/data_collection/convert_to_lerobot.py`:
   * BGR → RGB conversion + `cv2.resize(..., (320, 200), interpolation=cv2.INTER_AREA)` (`decode_needed_frames`).
   * Joint/gripper packing (`_pack_vector`: `deg → rad`, `mm → m`).
3. **Piper CAN feedback & safety guards** — `jetson:/home/arnav/diffpol/calibration/process_feedback.py` & `gello_relative.py` + `piper_info.md`:
   * `ProcessFeedback`: Dedicated passive CAN receiver process reading `0x2A5`–`0x2A8` (joints + gripper) and `0x2A1` (arm status) with staleness & fault checks.
   * `CommandLatch`: Serializes `MotionCtrl_2` + `JointCtrl` (`0.001°`) + `GripperCtrl` (`0.001 mm`) and implements `.freeze()` on fault/Ctrl-C (holding position instead of Piper quick-stop damped descent).
   * `advance_ramped` / `advance`: Velocity- and acceleration-limited setpoint smoothing.
   * `C_PiperForwardKinematics(1)` + `workspace_target` (`flange_height >= 140 mm` table guard).
   * `StallGuard`: Detects joints failing to track commanded targets.
   * Live hardware limit queries: `SearchMotorMaxAngleSpdAccLimit(i, 1)` (clamp J6 to `±120°` per `piper_info.md`) and `ArmParamEnquiryAndConfig(param_enquiry=4)` for gripper travel (`100 mm`).
   * *Note:* `jetson:/home/arnav/gello_software/gello/robots/piper.py` (`PiperRobot`) has unit helpers, **but** enables motors immediately and commands `MotionCtrl_2(..., 100, ...)` without ramp/height/stall guards—prefer the `gello_relative.py` safety stack.

---

## 5. Step-by-Step Implementation Tasks

### Task 1: Mac Mini Policy Server (`/Users/arnav/diffpol/policy_server.py`)
1. **Model startup & warmup:**
   * Load `DiffusionPolicy.from_pretrained(...)` + `make_pre_post_processors(...)` onto `mps`.
   * Swap scheduler via `_make_noise_scheduler("DDIM", ...)` and set `policy.diffusion.num_inference_steps = 10` (configurable CLI `--num_inference_steps`).
   * Run 2–3 dummy warmup forward passes + `torch.mps.synchronize()` so first live chunk doesn't hit Metal shader compilation lag.
2. **Observation queue (`n_obs_steps = 2`) & chunk prediction:**
   * Maintain `obs_history` (`deque(maxlen=2)`) per episode (`reset` clears it; first frame duplicates to fill length 2).
   * On each `predict(obs)` request:
     * Convert incoming `context_rgb` & `wrist_rgb` `(200, 320, 3)` `uint8` → `float32 / 255.0` `(1, 3, 200, 320)` and `state` `(7,)` `float32` → `(1, 7)`.
     * Run `preprocessor(obs_dict)`, push into `obs_history`, stack into `(1, 2, ...)` tensors matching `DiffusionPolicy` (`observation.images` stacked as `(1, 2, 2, 3, 200, 320)` in `policy.config.image_features` order, `observation.state` as `(1, 2, 7)`).
     * Call `policy.diffusion.generate_actions(batch)` → slice `[:, :policy.config.n_action_steps, :]` (`(1, 8, 7)`).
     * Run `postprocessor` on each of the 8 actions → return `(8, 7)` `float32` numpy array (`rad_m`), plus server inference latency metadata.
3. **TCP server loop (`10.10.10.1:8080`):**
   * Simple length-prefixed framing (`struct.pack("!I", len(payload))`) supporting commands: `PING`, `RESET`, `OBSERVE` (updates the 2-frame history without running diffusion—useful between chunks!), and `PREDICT` (updates history and returns the `(8, 7)` chunk).
   * Separating `OBSERVE` vs. `PREDICT` lets the Jetson stream every `15 Hz` observation so `obs_history` always has true consecutive `t-1` and `t` frames, while only running the `59 ms` diffusion pass when needed!

### Task 2: Jetson Rollout Client (`jetson:/home/arnav/diffpol/rollout/rollout_client.py`)
1. **Dynamic CAN discovery & preflight:**
   * Find the `gs_usb` CAN interface (`can0` or `can1`) via `/sys/class/net/can*/device/uevent` or `ethtool -i`, verify `UP` at `1000000` bps (`listen-only off`).
   * Connect `ProcessFeedback` + `C_PiperInterface_V2(can_name=..., piper_init=False)` with CAN RX filters `[0x473, 0x47e, 0x2a1]`.
   * Query live motor limits (`SearchMotorMaxAngleSpdAccLimit`), gripper stroke (`ArmParamEnquiryAndConfig(4)`), and verify initial arm pose is within limits and above `140 mm` flange height.
2. **Camera initialization:**
   * Reuse `OrbbecCameraManager` (`30` FPS hardware stream or `15` FPS, auto-exposure locked after warmup). Grab latest context & wrist frames, convert BGR → RGB, resize to `(320, 200)` (`uint8`).
3. **Async 15 Hz control + prefetch loop:**
   * Maintain a thread-safe action queue of upcoming `(7,)` targets (`rad_m`) indexed by step number.
   * **Background inference thread:** When `len(action_queue) <= threshold` (e.g., `4` steps = `267 ms` remaining), send `PREDICT` with the latest observation and append the new `8`-step chunk (dropping already-elapsed overlapping steps so transitions are continuous). On intermediate `15 Hz` ticks, send lightweight `OBSERVE` (or include the last 2 frames in `PREDICT`) so Mac's `obs_history` stays fresh at `15 Hz`.
   * **Main control loop (`15 Hz` tick, optionally `50 Hz` inner smoothing via `advance_ramped`):**
     * Pop target `[j1..j6 (rad), gripper (m)]` → convert to `deg` and `mm`.
     * Safety checks before every `CommandLatch.send(...)`:
       1. Finite check (`NaN`/`Inf` → freeze).
       2. Clamp to intersection of hardware limits and safe workspace margins (plus optional dataset envelope clamping).
       3. Forward kinematics `flange_height(candidate) >= 140 mm`.
       4. `advance_ramped` velocity/acceleration limit (start conservative, e.g., `10–20 deg/s` max during initial tests, before raising to match teleop speeds).
       5. `StallGuard` + `ProcessFeedback` freshness + watchdog heartbeat (`0.3 s` timeout → `CommandLatch.freeze()`).
4. **Episode & emergency controls:**
   * Support `--dry-run` (default! Connects cameras, passive CAN, and Mac server; logs predicted trajectories without `EnableArm` or sending `JointCtrl`/`GripperCtrl`) vs. `--execute`.
   * Clean exit on `Ctrl-C`, `STOP` trigger file, Mac disconnect, or any fault → `CommandLatch.freeze()` holds current measured pose safely.
   * Log every step (`step`, `t_mono`, `obs_state`, `pred_action`, `sent_cmd`, `queue_len`, `rtt_ms`) to JSONL for post-run inspection.

### Task 3: Staged Verification Ladder (Run in Order)
1. **Stage A — Offline Loopback Parity Test (No Robot Hardware):**
   * Send frames from `first_dataset` episode `14` over TCP from Jetson (or local client) to Mac `policy_server.py`.
   * Verify predicted `(8, 7)` chunks match `validate_diffusion.py` predictions (within floating-point tolerance, zero `NaN`/`Inf`, latency `~60 ms`).
2. **Stage B — Jetson `--dry-run` (Live Cameras + Passive CAN + Mac Server, Motors Not Commanded):**
   * Verify `OrbbecCameraManager` locks exposure, `ProcessFeedback` reads live Piper state, Mac returns chunks in `< 65 ms` over `10.10.10.1`, and predicted joint deltas from the starting pose are smooth and physically sensible.
3. **Stage C — Supervised Live Rollout (`--execute`):**
   * Position the arm in a safe starting pose matching training episode starts, keep hand near hardware E-stop / `STOP` trigger, start with conservative speed ramp & excursion clamp (e.g., `±15°` test first), then run full rollout for `"Place the sockball into the bowl"`.

---

## 6. Critical Gotchas Checklist for Next Agent
* **Image color & size:** Orbbec yields BGR; policy was trained on **RGB `(H=200, W=320)`**. Always `BGR → RGB` and verify `(200, 320, 3)`.
* **Units mismatch trap:** Policy speaks **`rad` & `m`**; `gello_relative.py` / `ProcessFeedback` speak **`deg` & `mm`**; `piper_sdk` speaks **`0.001°` & `0.001 mm`**. Centralize and unit-test conversion helpers before `--execute`.
* **Never use `MotionCtrl_1(1, 0, 0)` on timeout:** Per `gello_relative.py`, Piper quick-stop causes damped descent. Always hold position with `CommandLatch.freeze()`.
* **Keep `piper_init=False`:** When connecting `C_PiperInterface_V2`, use `piper_init=False` and apply CAN RX filters `[0x473, 0x47e, 0x2a1]` so `ProcessFeedback` and SDK queries don't contend over the 3,000-frame/s CAN bus.
* **Verify `n_obs_steps=2` alignment:** On episode start, duplicate frame 0 to fill the 2-frame buffer (matching `DiffusionPolicy.select_action` behavior in `modeling_diffusion.py` and `validate_diffusion.py`).
