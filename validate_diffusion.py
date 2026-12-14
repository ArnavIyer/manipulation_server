#!/usr/bin/env python3
"""Offline validation script for Piper Diffusion Policy checkpoints."""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import (
    DiffusionPolicy,
    _make_noise_scheduler,
)
from lerobot.policies.factory import make_pre_post_processors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a DiffusionPolicy checkpoint offline.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to pretrained_model directory.")
    parser.add_argument("--dataset_root", type=str, default="./first_dataset", help="Path to LeRobotDataset root.")
    parser.add_argument("--repo_id", type=str, default="local/sockball_bowl_20261212")
    parser.add_argument("--episodes", type=str, default="14,15", help="Comma-separated episode indices to evaluate.")
    parser.add_argument("--device", type=str, default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--scheduler", type=str, default=None, choices=["DDPM", "DDIM"], help="Override noise scheduler.")
    parser.add_argument("--num_inference_steps", type=int, default=None, help="Override inference denoising steps.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible sampling.")
    parser.add_argument("--plot_path", type=str, default=None, help="Optional path to save trajectory plot PNG.")
    return parser.parse_args()


def load_stats(dataset_root: Path) -> dict:
    with open(dataset_root / "meta" / "stats.json", "r") as f:
        return json.load(f)


def evaluate_episode(
    policy: DiffusionPolicy,
    preprocessor,
    postprocessor,
    ds: LeRobotDataset,
    ep_idx: int,
    device: str,
) -> dict:
    ep_meta = ds.meta.episodes[ep_idx]
    start_idx = int(ep_meta["dataset_from_index"])
    end_idx = int(ep_meta["dataset_to_index"])

    policy.reset()
    preds = []
    gts = []
    step_times_ms = []

    for idx in range(start_idx, end_idx):
        sample = ds[idx]
        gt_action = sample["action"].cpu().numpy()
        obs = {
            "observation.images.context": sample["observation.images.context"],
            "observation.images.wrist": sample["observation.images.wrist"],
            "observation.state": sample["observation.state"],
        }
        batch = preprocessor(obs)
        t0 = time.perf_counter()
        with torch.no_grad():
            action_norm = policy.select_action(batch)
        if device == "mps":
            torch.mps.synchronize()
        t1 = time.perf_counter()
        action = postprocessor(action_norm).squeeze(0).cpu().numpy()

        preds.append(action)
        gts.append(gt_action)
        step_times_ms.append((t1 - t0) * 1000.0)

    preds_arr = np.stack(preds, axis=0)
    gts_arr = np.stack(gts, axis=0)
    return {
        "episode": ep_idx,
        "num_frames": end_idx - start_idx,
        "preds": preds_arr,
        "gts": gts_arr,
        "step_times_ms": np.array(step_times_ms),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_dir = Path(args.checkpoint)
    dataset_root = Path(args.dataset_root)
    episodes = [int(x.strip()) for x in args.episodes.split(",") if x.strip()]

    policy = DiffusionPolicy.from_pretrained(str(ckpt_dir))
    policy.eval()
    policy.to(args.device)

    if args.scheduler is not None:
        cfg = policy.config
        policy.diffusion.noise_scheduler = _make_noise_scheduler(
            args.scheduler,
            num_train_timesteps=cfg.num_train_timesteps,
            beta_start=cfg.beta_start,
            beta_end=cfg.beta_end,
            beta_schedule=cfg.beta_schedule,
            clip_sample=cfg.clip_sample,
            clip_sample_range=cfg.clip_sample_range,
            prediction_type=cfg.prediction_type,
        )
    if args.num_inference_steps is not None:
        policy.diffusion.num_inference_steps = args.num_inference_steps

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(ckpt_dir),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )

    ds = LeRobotDataset(
        repo_id=args.repo_id,
        root=str(dataset_root),
        video_backend="pyav",
    )
    stats = load_stats(dataset_root)
    action_min = np.array(stats["action"]["min"], dtype=np.float32)
    action_max = np.array(stats["action"]["max"], dtype=np.float32)

    scheduler_name = type(policy.diffusion.noise_scheduler).__name__
    inf_steps = policy.diffusion.num_inference_steps
    print(f"Checkpoint: {ckpt_dir}")
    print(f"Scheduler: {scheduler_name}, num_inference_steps={inf_steps}, device={args.device}")
    print(f"Evaluating episodes: {episodes}")

    all_preds = []
    all_gts = []
    all_times = []
    ep_results = []

    for ep in episodes:
        res = evaluate_episode(policy, preprocessor, postprocessor, ds, ep, args.device)
        ep_results.append(res)
        all_preds.append(res["preds"])
        all_gts.append(res["gts"])
        all_times.append(res["step_times_ms"])

        err = res["preds"] - res["gts"]
        joint_mae_deg = np.mean(np.abs(err[:, :6])) * (180.0 / math.pi)
        grip_mae_mm = np.mean(np.abs(err[:, 6])) * 1000.0
        print(
            f"  ep {ep:2d} ({res['num_frames']} frames): "
            f"joint_MAE={joint_mae_deg:.2f} deg, gripper_MAE={grip_mae_mm:.2f} mm, "
            f"mean_step={res['step_times_ms'].mean():.1f} ms"
        )

    preds_cat = np.concatenate(all_preds, axis=0)
    gts_cat = np.concatenate(all_gts, axis=0)
    times_cat = np.concatenate(all_times, axis=0)

    has_nan_inf = bool(np.isnan(preds_cat).any() or np.isinf(preds_cat).any())
    err = preds_cat - gts_cat
    joint_mae_per = np.mean(np.abs(err[:, :6]), axis=0) * (180.0 / math.pi)
    joint_rmse_per = np.sqrt(np.mean(err[:, :6] ** 2, axis=0)) * (180.0 / math.pi)
    grip_mae_mm = float(np.mean(np.abs(err[:, 6])) * 1000.0)
    grip_rmse_mm = float(np.sqrt(np.mean(err[:, 6] ** 2)) * 1000.0)
    raw_mse = float(np.mean(err ** 2))

    # Compare predicted min/max against dataset action min/max
    pred_min = preds_cat.min(axis=0)
    pred_max = preds_cat.max(axis=0)
    below_min = np.maximum(0.0, action_min - pred_min)
    above_max = np.maximum(0.0, pred_max - action_max)

    # Chunk-generation latency (steps that actually run denoising, i.e., every n_action_steps=8)
    chunk_times = times_cat[0:: policy.config.n_action_steps]

    print("\n=== Aggregate Offline Metrics ===")
    print(f"NaN/Inf detected: {has_nan_inf}")
    print(f"Raw action MSE (rad^2 / m^2): {raw_mse:.6f}")
    print(f"Joints 1-6 MAE (deg):  mean={joint_mae_per.mean():.2f} | per-joint={np.round(joint_mae_per, 2).tolist()}")
    print(f"Joints 1-6 RMSE (deg): mean={joint_rmse_per.mean():.2f} | per-joint={np.round(joint_rmse_per, 2).tolist()}")
    print(f"Gripper MAE (mm): {grip_mae_mm:.2f}, RMSE (mm): {grip_rmse_mm:.2f}")
    print(f"Max exceedance below stats min: {np.round(below_min, 4).tolist()}")
    print(f"Max exceedance above stats max: {np.round(above_max, 4).tolist()}")
    print(
        f"Latency: mean_per_step={times_cat.mean():.1f} ms, "
        f"mean_chunk_denoise={chunk_times.mean():.1f} ms (budget at 15Hz: 66.7 ms/step)"
    )

    if args.plot_path and ep_results:
        res0 = ep_results[0]
        fig, axes = plt.subplots(7, 1, figsize=(10, 14), sharex=True)
        names = ["j1 (deg)", "j2 (deg)", "j3 (deg)", "j4 (deg)", "j5 (deg)", "j6 (deg)", "gripper (mm)"]
        t = np.arange(res0["num_frames"]) / 15.0
        for d in range(7):
            scale = (180.0 / math.pi) if d < 6 else 1000.0
            axes[d].plot(t, res0["gts"][:, d] * scale, label="GT action", linewidth=1.5)
            axes[d].plot(t, res0["preds"][:, d] * scale, "--", label="Pred action", linewidth=1.3)
            axes[d].set_ylabel(names[d])
            axes[d].grid(True, alpha=0.3)
            if d == 0:
                axes[d].legend(loc="upper right")
        axes[-1].set_xlabel("Time (s)")
        fig.suptitle(f"Offline Rollout Episode {res0['episode']} ({scheduler_name}, {inf_steps} steps)")
        fig.tight_layout()
        Path(args.plot_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved rollout plot to {args.plot_path}")


if __name__ == "__main__":
    main()
