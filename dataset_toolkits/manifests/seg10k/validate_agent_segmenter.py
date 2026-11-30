"""Validity check for the trained agent segmenter: run it on REAL rgb.mp4 (eval1's 200 episodes),
compare against the exact agent_mask() ground truth (from seg.mp4+seg_classes.json). This is the
measurement-error floor for every downstream agent-tracking number -- report it alongside the final
results, not buried. There is no way to validate the segmenter on GENERATED video directly (no
segmentation labels exist for generated frames), so this real-video IoU is the best available proxy.

Usage: python -m dataset_toolkits.manifests.seg10k.validate_agent_segmenter \
    --dataset-path /data/lsokoudj/seg10k/eval1 --segmenter-ckpt outputs/agent_segmenter/best.pt \
    --output-dir /data/lsokoudj/eval_seg10k/segmenter_validity
"""
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torchvision.io as io
import tyro
from loguru import logger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_tracking_metrics import MIN_AGENT_FRAC, load_segmenter, predict_mask_track  # noqa: E402
from compose_pixel_trials import agent_mask  # noqa: E402


@dataclass
class Args:
    dataset_path: str
    segmenter_ckpt: str
    output_dir: str
    max_frames: int = 600
    device: str = "cuda:0"
    max_episodes: int = -1


def main(args: Args):
    metadata = pd.read_csv(os.path.join(args.dataset_path, "metadata.csv"))
    val = metadata[(metadata.validation_set == True) & (metadata.level_quality_score >= 1.0)]  # noqa: E712
    if args.max_episodes > 0:
        val = val.iloc[: args.max_episodes]
    logger.info(f"Validating segmenter on {len(val)} real eval1 episodes")

    model = load_segmenter(args.segmenter_ckpt, args.device)
    rows = []
    total_inter, total_union, total_gt, total_pred = 0, 0, 0, 0
    tp_frames, fp_frames, fn_frames, tn_frames = 0, 0, 0, 0

    for _, row in val.iterrows():
        level_dir = os.path.join(args.dataset_path, row.local_path)
        try:
            video, _, _ = io.read_video(os.path.join(level_dir, "rgb.mp4"), pts_unit="sec")
            gt = agent_mask(level_dir)[..., 0].numpy() > 0.5  # (T,H,W)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Skipping {row.sha256[:12]}: {e}")
            continue
        t = min(len(video), len(gt), args.max_frames)
        video, gt = video[:t], gt[:t]
        prob = predict_mask_track(model, video, args.device)
        pred = prob > 0.5

        inter = (pred & gt).sum()
        union = (pred | gt).sum()
        iou = float(inter) / float(union) if union > 0 else float("nan")
        precision = float(inter) / float(pred.sum()) if pred.sum() > 0 else float("nan")
        recall = float(inter) / float(gt.sum()) if gt.sum() > 0 else float("nan")
        total_inter += inter
        total_union += union

        H, W = gt.shape[1], gt.shape[2]
        min_pix = MIN_AGENT_FRAC * H * W
        gt_present = gt.reshape(t, -1).sum(1) >= min_pix
        pred_present = pred.reshape(t, -1).sum(1) >= min_pix
        tp_frames += int((gt_present & pred_present).sum())
        fp_frames += int((~gt_present & pred_present).sum())
        fn_frames += int((gt_present & ~pred_present).sum())
        tn_frames += int((~gt_present & ~pred_present).sum())

        rows.append(dict(sha256=row.sha256, n_frames=t, pixel_iou=iou, pixel_precision=precision,
                          pixel_recall=recall, presence_recall=float((gt_present & pred_present).sum()) / max(gt_present.sum(), 1)))

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.output_dir, "per_episode.csv"), index=False)

    micro_iou = float(total_inter) / float(total_union) if total_union > 0 else float("nan")
    presence_confusion = {"tp": tp_frames, "fp": fp_frames, "fn": fn_frames, "tn": tn_frames,
                           "presence_recall": tp_frames / max(tp_frames + fn_frames, 1),
                           "hallucination_rate": fp_frames / max(fp_frames + tn_frames, 1)}
    summary = {
        "n_episodes": len(df), "pixel_iou_micro": micro_iou,
        "pixel_iou_macro_mean": float(df.pixel_iou.mean()),
        "pixel_precision_macro_mean": float(df.pixel_precision.mean()),
        "pixel_recall_macro_mean": float(df.pixel_recall.mean()),
        "frame_presence_confusion": presence_confusion,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Segmenter validity on real video: pixel IoU (micro)={micro_iou:.4f}, "
                f"macro mean={df.pixel_iou.mean():.4f}, presence_recall={presence_confusion['presence_recall']:.4f}, "
                f"hallucination_rate={presence_confusion['hallucination_rate']:.4f}")
    logger.info(f"Saved {args.output_dir}/per_episode.csv and summary.json")


if __name__ == "__main__":
    main(tyro.cli(Args))
