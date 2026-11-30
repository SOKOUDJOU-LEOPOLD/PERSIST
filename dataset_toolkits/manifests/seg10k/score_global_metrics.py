"""Global (whole-frame) PSNR/SSIM/LPIPS between a model's rollout videos and ground truth, on
seg10k's `eval1` eval set. Reuses compute_rollout_metrics from
baselines/compare_oasis_checkpoints_grid.py directly (same torchmetrics SSIM/LPIPS instances,
instantiated once and reused across episodes, per that file's own convention) and
scripts/score_fvd_videos.py's discover_rollouts/gt_path_for for consistent rollout discovery across
both PERSIST (XL_<sha256>.mp4) and Oasis (Oasis_<sha256>.mp4) rollout dirs.

This is a necessary complement to FVD: both models are conditioned on the real action sequence, so
they should reproduce a specific continuation, not just "a" plausible one -- FVD alone (a
distributional statistic) can't catch a model that drifts from the one correct trajectory.

Usage:
    python -m dataset_toolkits.manifests.seg10k.score_global_metrics \
        --dataset-path /data/lsokoudj/seg10k/eval1 \
        --rollout-dir /data/lsokoudj/eval_seg10k/rollouts/persist/w_v0 \
        --output-dir /data/lsokoudj/eval_seg10k/global_metrics/persist
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torchvision.io as io
import tyro
from loguru import logger
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASELINES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "baselines")
sys.path.insert(0, os.path.abspath(BASELINES_DIR))

from compare_oasis_checkpoints_grid import compute_rollout_metrics  # noqa: E402
from scripts.score_fvd_videos import discover_rollouts, gt_path_for  # noqa: E402


@dataclass
class Args:
    dataset_path: str
    rollout_dir: str
    output_dir: str
    max_frames: int = 600
    device: str = "cuda:0"


def main(args: Args):
    metadata = pd.read_csv(os.path.join(args.dataset_path, "metadata.csv")).set_index("sha256")
    rollouts = discover_rollouts(args.rollout_dir)
    if not rollouts:
        raise ValueError(f"No rollout videos found in {args.rollout_dir}")
    logger.info(f"Found {len(rollouts)} rollout video(s) in {args.rollout_dir}")

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(args.device)
    lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(args.device)

    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    psnr_curves = {}
    n_skipped = 0
    for sha, gen_path in rollouts.items():
        gt_path = gt_path_for(metadata, args.dataset_path, sha)
        if gt_path is None or not os.path.exists(gt_path):
            logger.warning(f"No GT for {sha[:12]}; skipping")
            n_skipped += 1
            continue
        try:
            gen, _, _ = io.read_video(gen_path, pts_unit="sec")
            real, _, _ = io.read_video(gt_path, pts_unit="sec")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Decode failed for {sha[:12]}: {e}")
            n_skipped += 1
            continue
        t = min(len(gen), len(real), args.max_frames)
        if t < args.max_frames:
            logger.warning(f"{sha[:12]}: only {t}/{args.max_frames} frames available, scoring on {t}")
        if t == 0:
            n_skipped += 1
            continue
        gen_np, real_np = gen[:t].numpy(), real[:t].numpy()
        m = compute_rollout_metrics(gen_np, real_np, args.device, ssim_metric, lpips_metric)
        rows.append({"sha256": sha, "n_frames": t, "psnr_mean": m["psnr_mean"],
                     "ssim_mean": m["ssim_mean"], "lpips_mean": m["lpips_mean"]})
        psnr_curves[sha] = m["psnr_per_frame"]

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.output_dir, "per_episode.csv"), index=False)
    np.savez_compressed(os.path.join(args.output_dir, "psnr_per_frame.npz"), **psnr_curves)
    logger.info(f"Scored {len(rows)}/{len(rollouts)} episodes ({n_skipped} skipped). "
                f"mean PSNR={df.psnr_mean.mean():.2f}  mean SSIM={df.ssim_mean.mean():.3f}  "
                f"mean LPIPS={df.lpips_mean.mean():.3f}")
    logger.info(f"Saved {args.output_dir}/per_episode.csv and psnr_per_frame.npz")


if __name__ == "__main__":
    main(tyro.cli(Args))
