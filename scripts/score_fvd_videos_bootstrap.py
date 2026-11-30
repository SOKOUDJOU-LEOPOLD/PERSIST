"""FVD scoring with episode-level bootstrap confidence intervals, for a single rollout dir (either
PERSIST's `XL_<sha256>.mp4` or Oasis's `Oasis_<sha256>.mp4` -- both follow score_fvd_videos.py's
`<variant>_<sha256>.mp4` naming, so the SAME discovery/GT code scores either model identically).

Reuses score_fvd_videos.py's discover_rollouts/gt_path_for/read_video_frames and
utils/fvd_metric.py's feature-extraction/distance functions directly (no reimplementation). The
only addition: per-episode I3D clip features are kept separately (keyed by sha256, per frame
length) instead of only ever being pooled, so FVD can be bootstrapped at the episode level
(continuing this project's established practice of not trusting bare FVD point estimates at
~200-episode scale -- see the self-test's own noise-floor discussion).

The point estimate computed here must numerically match plain score_fvd_videos.py's output for the
same rollout dir -- this script's own correctness check (both pool the exact same per-clip features
through the exact same compute_frechet_distance call).

Usage:
    python -m scripts.score_fvd_videos_bootstrap \
        --dataset-path /data/lsokoudj/seg10k/eval1 \
        --rollout-dir /data/lsokoudj/eval_seg10k/rollouts/persist/w_v0 \
        --frame-lengths 200 400 600 \
        --output-dir /data/lsokoudj/eval_seg10k/fvd/persist --set-name seg10k_eval1 --mode-name persist
"""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import tyro
from loguru import logger

from scripts.score_fvd_videos import discover_rollouts, gt_path_for, read_video_frames
from utils.fvd_metric import (
    I3D_FEATURE_DIM,
    clips_from_video,
    compute_frechet_distance,
    extract_i3d_features,
    load_i3d_model,
)


@dataclass
class Args:
    dataset_path: str
    rollout_dir: str
    frame_lengths: List[int] = field(default_factory=lambda: [200, 400, 600])
    output_dir: str = ""
    set_name: Optional[str] = None
    mode_name: Optional[str] = None
    i3d_checkpoint: Optional[str] = None
    i3d_batch_size: int = 8
    device: str = "cuda:0"
    n_bootstrap: int = 1000
    seed: int = 0


def main(args: Args):
    metadata = pd.read_csv(os.path.join(args.dataset_path, "metadata.csv")).set_index("sha256")
    rollouts = discover_rollouts(args.rollout_dir)
    if not rollouts:
        raise ValueError(f"No `<variant>_<sha256>.mp4` files found in {args.rollout_dir}")
    logger.info(f"Found {len(rollouts)} rollout video(s) in {args.rollout_dir}")

    max_frames = max(args.frame_lengths)
    i3d = load_i3d_model(args.i3d_checkpoint, device=args.device)

    # Per-episode feature cache: {length: {sha256: (gen_feats, real_feats)}}
    per_episode: Dict[int, Dict[str, tuple]] = {L: {} for L in args.frame_lengths}
    n_skipped = 0

    for sha, gen_path in rollouts.items():
        gt_path = gt_path_for(metadata, args.dataset_path, sha)
        if gt_path is None or not os.path.exists(gt_path):
            logger.warning(f"No ground-truth video for {sha[:12]}; skipping")
            n_skipped += 1
            continue
        gen = read_video_frames(gen_path, max_frames)
        real = read_video_frames(gt_path, max_frames)
        n_gen = gen.shape[0] if gen is not None else 0
        n_real = real.shape[0] if real is not None else 0
        if gen is None or real is None or n_gen < max_frames or n_real < max_frames:
            logger.warning(f"Skipping {sha[:12]}: need >= {max_frames} frames, got gen={n_gen}, gt={n_real}")
            n_skipped += 1
            continue

        for length in args.frame_lengths:
            gen_clips = clips_from_video(gen[:length])
            real_clips = clips_from_video(real[:length])
            gf = extract_i3d_features(gen_clips, i3d, args.device, args.i3d_batch_size)
            rf = extract_i3d_features(real_clips, i3d, args.device, args.i3d_batch_size)
            per_episode[length][sha] = (gf, rf)

    logger.info(f"Usable episodes: {len(rollouts) - n_skipped}/{len(rollouts)}")

    rng = np.random.RandomState(args.seed)
    fvd_point, fvd_ci, n_clips_by_length = {}, {}, {}
    for length in sorted(args.frame_lengths):
        shas = list(per_episode[length].keys())
        if not shas:
            logger.error(f"No usable episodes at length {length}; skipping.")
            continue
        g_all = np.concatenate([per_episode[length][s][0] for s in shas], axis=0)
        r_all = np.concatenate([per_episode[length][s][1] for s in shas], axis=0)
        point = compute_frechet_distance(r_all, g_all)
        fvd_point[str(length)] = float(point)
        n_clips_by_length[str(length)] = int(g_all.shape[0])

        boot_vals = []
        n = len(shas)
        for _ in range(args.n_bootstrap):
            idx = rng.randint(0, n, size=n)
            resampled = [shas[i] for i in idx]
            g_b = np.concatenate([per_episode[length][s][0] for s in resampled], axis=0)
            r_b = np.concatenate([per_episode[length][s][1] for s in resampled], axis=0)
            boot_vals.append(compute_frechet_distance(r_b, g_b))
        lo, med, hi = np.percentile(boot_vals, [2.5, 50, 97.5])
        fvd_ci[str(length)] = [float(lo), float(med), float(hi)]
        logger.info(f"FVD @ {length} frames: point={point:.2f}  bootstrap 95% CI=[{lo:.2f}, {hi:.2f}] "
                    f"(median={med:.2f}, {len(shas)} episodes, {g_all.shape[0]} clips)")

    os.makedirs(args.output_dir, exist_ok=True)
    set_name = args.set_name or Path(args.rollout_dir).resolve().parent.name
    mode_name = args.mode_name or Path(args.rollout_dir).resolve().name
    result = {
        "set": set_name, "mode": mode_name, "n_episodes": len(rollouts) - n_skipped,
        "n_bootstrap": args.n_bootstrap,
        "fvd": fvd_point, "fvd_ci_95": fvd_ci, "n_clips": n_clips_by_length,
    }
    out_json = os.path.join(args.output_dir, "fvd_bootstrap.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Saved {out_json}")


if __name__ == "__main__":
    main(tyro.cli(Args))
