"""Aggregate every stage of the seg10k PERSIST-vs-Oasis evaluation into one side-by-side results
table plus per-frame curve plots. Pulls together:
  - segmenter validity (validate_agent_segmenter.py's summary.json) -- the measurement-error floor
  - FVD + bootstrap CIs (score_fvd_videos_bootstrap.py's fvd_bootstrap.json), per model
  - global PSNR/SSIM/LPIPS (score_global_metrics.py's per_episode.csv), per model
  - agent-tracking suite + short-horizon diagnostics (agent_tracking_metrics.py's summary.json),
    per model, plus the GT-vs-GT self-check's summary.json as its own validity reference row

Usage:
    python -m dataset_toolkits.manifests.seg10k.build_eval_report \
        --persist-fvd-dir /data/lsokoudj/eval_seg10k/fvd/persist \
        --oasis-fvd-dir /data/lsokoudj/eval_seg10k/fvd/oasis \
        --persist-global-dir /data/lsokoudj/eval_seg10k/global_metrics/persist \
        --oasis-global-dir /data/lsokoudj/eval_seg10k/global_metrics/oasis \
        --persist-tracking-dir /data/lsokoudj/eval_seg10k/agent_tracking/persist \
        --oasis-tracking-dir /data/lsokoudj/eval_seg10k/agent_tracking/oasis \
        --selfcheck-tracking-dir /data/lsokoudj/eval_seg10k/agent_tracking/selfcheck \
        --segmenter-validity-dir /data/lsokoudj/eval_seg10k/segmenter_validity \
        --output-dir /data/lsokoudj/eval_seg10k/report
"""
import json
import os
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyro
from loguru import logger


@dataclass
class Args:
    output_dir: str
    persist_fvd_dir: Optional[str] = None
    oasis_fvd_dir: Optional[str] = None
    persist_fid_dir: Optional[str] = None
    oasis_fid_dir: Optional[str] = None
    persist_global_dir: Optional[str] = None
    oasis_global_dir: Optional[str] = None
    persist_tracking_dir: Optional[str] = None
    oasis_tracking_dir: Optional[str] = None
    selfcheck_tracking_dir: Optional[str] = None
    segmenter_validity_dir: Optional[str] = None


def load_json(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def fmt_ci(v):
    if v is None:
        return "-"
    if isinstance(v, dict):
        return f"{v['mean']:.4f} [{v['ci_95'][0]:.4f}, {v['ci_95'][1]:.4f}]"
    return str(v)


def main(args: Args):
    os.makedirs(args.output_dir, exist_ok=True)
    lines = ["# Seg10k PERSIST vs Oasis -- held-out `eval1` evaluation\n"]

    validity = load_json(os.path.join(args.segmenter_validity_dir, "summary.json")) if args.segmenter_validity_dir else None
    if validity:
        lines.append("## Agent segmenter validity (on REAL video, measurement-error floor)\n")
        lines.append(f"- Pixel IoU (micro): {validity['pixel_iou_micro']:.4f}\n")
        lines.append(f"- Pixel IoU (macro mean over episodes): {validity['pixel_iou_macro_mean']:.4f}\n")
        c = validity["frame_presence_confusion"]
        lines.append(f"- Frame-level presence recall: {c['presence_recall']:.4f}, "
                      f"hallucination rate: {c['hallucination_rate']:.4f}\n")
        lines.append("")

    lines.append("## FVD (primary metric, with bootstrap 95% CIs)\n")
    lines.append("| frames | PERSIST | Oasis |")
    lines.append("|---|---|---|")
    persist_fvd = load_json(os.path.join(args.persist_fvd_dir, "fvd_bootstrap.json")) if args.persist_fvd_dir else None
    oasis_fvd = load_json(os.path.join(args.oasis_fvd_dir, "fvd_bootstrap.json")) if args.oasis_fvd_dir else None
    lengths = sorted(set((persist_fvd or {}).get("fvd", {}).keys()) | set((oasis_fvd or {}).get("fvd", {}).keys()),
                      key=int)
    for length in lengths:
        def cell(d):
            if not d or length not in d.get("fvd", {}):
                return "-"
            point = d["fvd"][length]
            ci = d["fvd_ci_95"].get(length)  # stored as [lo, median, hi] -- report [lo, hi]
            return f"{point:.2f} [{ci[0]:.2f}, {ci[2]:.2f}]" if ci else f"{point:.2f}"
        lines.append(f"| {length} | {cell(persist_fvd)} | {cell(oasis_fvd)} |")
    lines.append("")

    lines.append("## FID (per-frame complement to FVD, with bootstrap 95% CIs)\n")
    lines.append("| frames | PERSIST | Oasis |")
    lines.append("|---|---|---|")
    persist_fid = load_json(os.path.join(args.persist_fid_dir, "fid_bootstrap.json")) if args.persist_fid_dir else None
    oasis_fid = load_json(os.path.join(args.oasis_fid_dir, "fid_bootstrap.json")) if args.oasis_fid_dir else None
    fid_lengths = sorted(set((persist_fid or {}).get("fid", {}).keys()) | set((oasis_fid or {}).get("fid", {}).keys()),
                          key=int)
    for length in fid_lengths:
        def fid_cell(d):
            if not d or length not in d.get("fid", {}):
                return "-"
            point = d["fid"][length]
            ci = d["fid_ci_95"].get(length)  # stored as [lo, median, hi] -- report [lo, hi]
            return f"{point:.2f} [{ci[0]:.2f}, {ci[2]:.2f}]" if ci else f"{point:.2f}"
        lines.append(f"| {length} | {fid_cell(persist_fid)} | {fid_cell(oasis_fid)} |")
    lines.append("")

    lines.append("## Global PSNR/SSIM/LPIPS\n")
    lines.append("| metric | PERSIST | Oasis |")
    lines.append("|---|---|---|")
    p_global = pd.read_csv(os.path.join(args.persist_global_dir, "per_episode.csv")) if args.persist_global_dir and os.path.exists(os.path.join(args.persist_global_dir, "per_episode.csv")) else None
    o_global = pd.read_csv(os.path.join(args.oasis_global_dir, "per_episode.csv")) if args.oasis_global_dir and os.path.exists(os.path.join(args.oasis_global_dir, "per_episode.csv")) else None
    for metric in ["psnr_mean", "ssim_mean", "lpips_mean"]:
        pv = f"{p_global[metric].mean():.4f}" if p_global is not None else "-"
        ov = f"{o_global[metric].mean():.4f}" if o_global is not None else "-"
        lines.append(f"| {metric} | {pv} | {ov} |")
    lines.append("")

    lines.append("## Agent-tracking suite (headline, any-horizon metrics)\n")
    lines.append("| metric | PERSIST | Oasis | GT-vs-GT self-check |")
    lines.append("|---|---|---|---|")
    p_track = load_json(os.path.join(args.persist_tracking_dir, "summary.json")) if args.persist_tracking_dir else None
    o_track = load_json(os.path.join(args.oasis_tracking_dir, "summary.json")) if args.oasis_tracking_dir else None
    s_track = load_json(os.path.join(args.selfcheck_tracking_dir, "summary.json")) if args.selfcheck_tracking_dir else None
    headline_metrics = ["presence_recall", "hallucination_rate", "teleport_rate", "pop_out_rate",
                         "pop_in_rate", "count_mismatch_mean", "identity_consistency_mean", "visibility_mean"]
    for m in headline_metrics:
        pv = fmt_ci((p_track or {}).get(m))
        ov = fmt_ci((o_track or {}).get(m))
        sv = fmt_ci((s_track or {}).get(m))
        lines.append(f"| {m} | {pv} | {ov} | {sv} |")
    lines.append("")

    lines.append("## Short-horizon-only diagnostics (first 40 frames; NOT a long-horizon claim)\n")
    lines.append("| metric | PERSIST | Oasis | GT-vs-GT self-check |")
    lines.append("|---|---|---|---|")
    for m in ["short_centroid_error_mean", "short_mask_iou_mean", "short_crop_lpips_mean"]:
        pv = fmt_ci((p_track or {}).get(m))
        ov = fmt_ci((o_track or {}).get(m))
        sv = fmt_ci((s_track or {}).get(m))
        lines.append(f"| {m} | {pv} | {ov} | {sv} |")
    lines.append("")

    report_path = os.path.join(args.output_dir, "report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved {report_path}")

    # Per-frame curves (PSNR only for now -- global_metrics.py saves per-frame PSNR arrays;
    # agent-tracking per-frame curves would need agent_tracking_metrics.py to dump raw per-frame
    # arrays, not just per-episode scalars -- left for a follow-up pass if needed).
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, gdir, color in [("PERSIST", args.persist_global_dir, "#1b9e77"), ("Oasis", args.oasis_global_dir, "#d95f02")]:
        npz_path = os.path.join(gdir, "psnr_per_frame.npz") if gdir else None
        if npz_path and os.path.exists(npz_path):
            d = np.load(npz_path)
            curves = np.stack([d[k] for k in d.files if len(d[k]) == max(len(d[kk]) for kk in d.files)])
            mean_curve = curves.mean(0)
            ax.plot(mean_curve, label=label, color=color)
    ax.set_xlabel("frame")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Mean PSNR over rollout (seg10k eval1)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "psnr_curve.png"), dpi=120)
    plt.close(fig)
    logger.info(f"Saved {args.output_dir}/psnr_curve.png")


if __name__ == "__main__":
    main(tyro.cli(Args))
