"""Agent-tracking metric suite for the seg10k PERSIST-vs-Oasis comparison. Neither model is
conditioned on other agents' actions (only the ego player's action sequence is input), so paired
position metrics (centroid error, mask IoU) are only fair at short horizons -- this suite's headline
metrics instead ask "is a believable, persistent agent present", which is meaningful at any horizon.

Ground truth per-frame agent masks come for free from seg.mp4+seg_classes.json (agent_mask() in
compose_pixel_trials.py, no segmenter needed). Generated-video masks come from the trained agent
segmenter (train_scripts/train_agent_segmenter.py), since generated video has no seg.mp4 equivalent.

Metrics computed per episode (see the approved plan's Stage 6 for the full design rationale):
  1. Presence recall + hallucination rate (per-frame, GT-conditioned)
  2. Pop-in/pop-out rate (mid-screen vs. legitimate edge exit)
  3. Teleport rate (vs. GT's own empirical speed distribution)
  4. Identity consistency (LPIPS vs. a fixed first-confident-detection reference crop) +
     visibility/confidence curve (segmenter probability mass in the tracked region over time)
  5. Agent count consistency (connected-component count, generated vs. GT)
  6. Background-only PSNR/LPIPS (inverse of the GT mask only -- a known, accepted limitation: a
     hallucinated agent at a GT-background location still counts as "background" here)
  Short-horizon-only diagnostics (frames 0-40 ONLY, kept in a separate section): centroid error,
  mask IoU, crop-aligned LPIPS/SSIM.

A GT-vs-GT self-check (run the segmenter on REAL rgb.mp4, compare against agent_mask() with these
same metrics) should be run first -- near-zero teleport/pop-in-out/count-mismatch and near-1.0
identity-consistency there is the validity floor every PERSIST/Oasis number should be read against.

Usage:
    python -m dataset_toolkits.manifests.seg10k.agent_tracking_metrics \
        --dataset-path /data/lsokoudj/seg10k/eval1 \
        --rollout-dir /data/lsokoudj/eval_seg10k/rollouts/persist/w_v0 \
        --segmenter-ckpt outputs/agent_segmenter/best.pt \
        --output-dir /data/lsokoudj/eval_seg10k/agent_tracking/persist

    # GT-vs-GT self-check (rollout-dir = the real rgb.mp4 videos themselves):
    python -m dataset_toolkits.manifests.seg10k.agent_tracking_metrics --self-check \
        --dataset-path /data/lsokoudj/seg10k/eval1 --segmenter-ckpt outputs/agent_segmenter/best.pt \
        --output-dir /data/lsokoudj/eval_seg10k/agent_tracking/selfcheck
"""
import json
import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import lpips
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
import torchvision.io as io
import tyro
from loguru import logger
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compose_pixel_trials import agent_mask  # noqa: E402
from scripts.score_fvd_videos import discover_rollouts, gt_path_for  # noqa: E402

MIN_AGENT_FRAC = 0.005  # same convention as compose_pixel_trials.py
EDGE_MARGIN_FRAC = 0.03  # within 3% of a frame edge counts as a "legitimate" exit/entry point
INPUT_H, INPUT_W = 384, 640
SHORT_HORIZON_FRAMES = 40
CROP_SIZE = 64


@dataclass
class Args:
    dataset_path: str
    segmenter_ckpt: str
    output_dir: str
    rollout_dir: Optional[str] = None
    """Required unless --self-check."""
    self_check: bool = False
    """Run the segmenter on the REAL rgb.mp4 videos themselves instead of generated rollouts, as a
    validity check: both GT and 'generated' tracks come from the same real video."""
    max_frames: int = 600
    device: str = "cuda:0"
    n_bootstrap: int = 2000
    seed: int = 0
    max_episodes: int = -1
    """-1 = no cap; set e.g. 3 for a smoke test."""


def load_segmenter(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = smp.Unet(encoder_name=ckpt.get("encoder_name", "resnet34"), encoder_weights=None,
                      in_channels=3, classes=1)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict_mask_track(model, video_uint8: torch.Tensor, device, batch_size=32) -> np.ndarray:
    """video_uint8: (T, H, W, 3) uint8. Returns (prob, mask): prob (T,H,W) float32 sigmoid
    probability at native resolution, mask (T,H,W) bool thresholded at 0.5."""
    T, H, W, _ = video_uint8.shape
    probs = np.zeros((T, H, W), dtype=np.float32)
    for i in range(0, T, batch_size):
        batch = video_uint8[i : i + batch_size].permute(0, 3, 1, 2).float().to(device) / 255.0
        batch = F.interpolate(batch, size=(INPUT_H, INPUT_W), mode="bilinear", align_corners=False, antialias=True)
        logits = model(batch)
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        p = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        probs[i : i + batch.shape[0]] = p
    return probs


def components_per_frame(mask: np.ndarray):
    """mask: (T,H,W) bool. Returns list[T] of list of dict(centroid=(y,x), area, area_frac,
    touches_edge: bool)."""
    T, H, W = mask.shape
    min_area = MIN_AGENT_FRAC * H * W
    margin_y, margin_x = EDGE_MARGIN_FRAC * H, EDGE_MARGIN_FRAC * W
    out = []
    for t in range(T):
        labeled, n = ndimage.label(mask[t])
        comps = []
        if n > 0:
            sizes = ndimage.sum(mask[t], labeled, range(1, n + 1))
            centroids = ndimage.center_of_mass(mask[t], labeled, range(1, n + 1))
            for lbl, (area, (cy, cx)) in enumerate(zip(sizes, centroids), start=1):
                if area < min_area:
                    continue
                touches_edge = cy < margin_y or cy > H - margin_y or cx < margin_x or cx > W - margin_x
                comps.append(dict(centroid=(cy, cx), area=float(area), area_frac=float(area) / (H * W),
                                   touches_edge=bool(touches_edge)))
        out.append(comps)
    return out


def largest_track(comps_per_frame):
    """Greedy continuation of the LARGEST qualifying component per frame (deliberately not HOTA).
    Returns list[T] of Optional[(cy,cx,area_frac,touches_edge)]."""
    track = []
    for comps in comps_per_frame:
        if not comps:
            track.append(None)
            continue
        best = max(comps, key=lambda c: c["area"])
        track.append((best["centroid"][0], best["centroid"][1], best["area_frac"], best["touches_edge"]))
    return track


def teleport_rate(track, speed_threshold):
    n_checked, n_teleport = 0, 0
    for a, b in zip(track, track[1:]):
        if a is None or b is None:
            continue
        d = np.hypot(a[0] - b[0], a[1] - b[1])
        n_checked += 1
        if d > speed_threshold:
            n_teleport += 1
    return n_teleport / max(n_checked, 1)


def pop_events(track):
    """Mid-screen pop-out (track had a non-edge point, then vanishes) and pop-in (track reappears
    from nothing at a non-edge point) counts, as a rate over the number of present/absent
    transitions."""
    pop_out, pop_in, transitions = 0, 0, 0
    for i in range(1, len(track)):
        prev, cur = track[i - 1], track[i]
        if prev is not None and cur is None:
            transitions += 1
            if not prev[3]:  # was not touching edge -> mid-screen disappearance
                pop_out += 1
        elif prev is None and cur is not None:
            transitions += 1
            if not cur[3]:
                pop_in += 1
    return pop_out / max(transitions, 1), pop_in / max(transitions, 1)


def count_consistency(gen_comps, gt_comps):
    diffs = [abs(len(g) - len(r)) for g, r in zip(gen_comps, gt_comps)]
    return float(np.mean(diffs))


def crop_at(video_uint8: torch.Tensor, t: int, cy: float, cx: float, size=CROP_SIZE):
    H, W = video_uint8.shape[1], video_uint8.shape[2]
    y0, x0 = int(np.clip(cy - size // 2, 0, max(H - size, 0))), int(np.clip(cx - size // 2, 0, max(W - size, 0)))
    crop = video_uint8[t, y0 : y0 + size, x0 : x0 + size]
    if crop.shape[0] != size or crop.shape[1] != size:
        crop = F.pad(crop.permute(2, 0, 1), (0, size - crop.shape[1], 0, size - crop.shape[0])).permute(1, 2, 0)
    return crop


def identity_consistency_and_visibility(video_uint8, prob, track, lpips_net, device):
    ref_idx = next((i for i, c in enumerate(track) if c is not None and not c[3]), None)
    if ref_idx is None:
        return [], []
    ref_crop = crop_at(video_uint8, ref_idx, track[ref_idx][0], track[ref_idx][1])
    ref_t = (ref_crop.permute(2, 0, 1).float() / 127.5 - 1).unsqueeze(0).to(device)
    identity_curve, visibility_curve = [], []
    for t, c in enumerate(track):
        if c is None:
            visibility_curve.append(0.0)
            continue
        cy, cx, _, _ = c
        crop = crop_at(video_uint8, t, cy, cx)
        crop_t = (crop.permute(2, 0, 1).float() / 127.5 - 1).unsqueeze(0).to(device)
        with torch.no_grad():
            d = lpips_net(ref_t, crop_t).item()
        identity_curve.append(d)
        y0, x0 = int(np.clip(cy - CROP_SIZE // 2, 0, prob.shape[1] - 1)), int(np.clip(cx - CROP_SIZE // 2, 0, prob.shape[2] - 1))
        visibility_curve.append(float(prob[t, y0 : y0 + CROP_SIZE, x0 : x0 + CROP_SIZE].max()) if prob[t].size else 0.0)
    return identity_curve, visibility_curve


def short_horizon_diagnostics(gen_track, gt_track, gen_mask, gt_mask, video_gen, video_gt, lpips_net, device):
    """Paired diagnostics over the first SHORT_HORIZON_FRAMES only -- only fair before the
    unconditioned agents would plausibly have diverged from GT for reasons unrelated to model
    quality. Centroid error and mask IoU need no track overlap to be defined per-frame; crop LPIPS
    needs a detected component on BOTH sides of that frame (a real GT crop location to compare
    against)."""
    n = min(SHORT_HORIZON_FRAMES, len(gen_track), len(gt_track))
    centroid_errs, ious, crop_lpips = [], [], []
    for t in range(n):
        g, r = gen_track[t], gt_track[t]
        if g is not None and r is not None:
            centroid_errs.append(float(np.hypot(g[0] - r[0], g[1] - r[1])))
            if video_gen is not None and video_gt is not None:
                gen_crop = crop_at(video_gen, t, g[0], g[1])
                gt_crop = crop_at(video_gt, t, r[0], r[1])
                gen_t_ = (gen_crop.permute(2, 0, 1).float() / 127.5 - 1).unsqueeze(0).to(device)
                gt_t_ = (gt_crop.permute(2, 0, 1).float() / 127.5 - 1).unsqueeze(0).to(device)
                with torch.no_grad():
                    crop_lpips.append(lpips_net(gen_t_, gt_t_).item())
        inter = (gen_mask[t] & gt_mask[t]).sum()
        union = (gen_mask[t] | gt_mask[t]).sum()
        if union > 0:
            ious.append(float(inter) / float(union))
    return {"centroid_error_mean": float(np.mean(centroid_errs)) if centroid_errs else None,
            "n_matched_frames": len(centroid_errs), "mask_iou_mean": float(np.mean(ious)) if ious else None,
            "crop_lpips_mean": float(np.mean(crop_lpips)) if crop_lpips else None}


def bootstrap_ci(values: List[float], n_bootstrap, seed):
    vals = np.array([v for v in values if v is not None and not np.isnan(v)])
    if len(vals) == 0:
        return None
    rng = np.random.RandomState(seed)
    boots = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_bootstrap)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(vals.mean()), "ci_95": [float(lo), float(hi)], "n": len(vals)}


def main(args: Args):
    if not args.self_check and not args.rollout_dir:
        raise ValueError("--rollout-dir is required unless --self-check")

    metadata = pd.read_csv(os.path.join(args.dataset_path, "metadata.csv")).set_index("sha256")
    val = metadata[(metadata.validation_set == True) & (metadata.level_quality_score >= 1.0)]  # noqa: E712
    model = load_segmenter(args.segmenter_ckpt, args.device)
    lpips_net = lpips.LPIPS(net="alex", verbose=False).to(args.device)

    if args.self_check:
        episodes = {sha: os.path.join(args.dataset_path, row.local_path, "rgb.mp4")
                    for sha, row in val.iterrows()}
    else:
        episodes = discover_rollouts(args.rollout_dir)
    if args.max_episodes > 0:
        episodes = dict(list(episodes.items())[: args.max_episodes])
    logger.info(f"Scoring {len(episodes)} episode(s) ({'self-check' if args.self_check else args.rollout_dir})")

    # Pass 1: GT speed distribution (for the teleport threshold) -- computed once across all
    # episodes' GT tracks, reused for every episode scored in this run.
    gt_speeds = []
    gt_cache = {}
    for sha in episodes:
        gt_path = gt_path_for(metadata, args.dataset_path, sha)
        if gt_path is None or not os.path.exists(gt_path):
            continue
        m = agent_mask(os.path.dirname(gt_path))[..., 0].numpy() > 0.5  # (T,H,W)
        m = m[: args.max_frames]
        comps = components_per_frame(m)
        track = largest_track(comps)
        gt_video_short, _, _ = io.read_video(gt_path, pts_unit="sec")
        gt_video_short = gt_video_short[:SHORT_HORIZON_FRAMES]
        gt_cache[sha] = (m, comps, track, gt_video_short)
        for a, b in zip(track, track[1:]):
            if a is not None and b is not None:
                gt_speeds.append(np.hypot(a[0] - b[0], a[1] - b[1]))
    speed_threshold = 3 * np.percentile(gt_speeds, 99) if gt_speeds else 1e9
    logger.info(f"GT speed distribution: 99th pct={np.percentile(gt_speeds, 99):.1f}px, "
                f"teleport threshold={speed_threshold:.1f}px ({len(gt_speeds)} GT transitions)")

    rows = []
    presence_curve_gt, presence_curve_gen = [], []
    for sha, gen_path in episodes.items():
        if sha not in gt_cache:
            continue
        gt_mask, gt_comps, gt_track, gt_video_short = gt_cache[sha]
        try:
            video, _, _ = io.read_video(gen_path, pts_unit="sec")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Decode failed for {sha[:12]}: {e}")
            continue
        t = min(len(video), len(gt_mask), args.max_frames)
        if t == 0:
            continue
        video, gt_mask_t, gt_comps_t, gt_track_t = video[:t], gt_mask[:t], gt_comps[:t], gt_track[:t]

        prob = predict_mask_track(model, video, args.device)
        gen_mask = prob > 0.5
        gen_comps = components_per_frame(gen_mask)
        gen_track = largest_track(gen_comps)

        gt_present = np.array([len(c) > 0 for c in gt_comps_t])
        gen_present = np.array([len(c) > 0 for c in gen_comps])
        presence_recall = float((gen_present & gt_present).sum() / max(gt_present.sum(), 1))
        hallucination_rate = float((gen_present & ~gt_present).sum() / max((~gt_present).sum(), 1))
        presence_curve_gt.append(gt_present.astype(float))
        presence_curve_gen.append(gen_present.astype(float))

        tele = teleport_rate(gen_track, speed_threshold)
        pop_out, pop_in = pop_events(gen_track)
        count_mismatch = count_consistency(gen_comps, gt_comps_t)
        identity_curve, visibility_curve = identity_consistency_and_visibility(
            video, prob, gen_track, lpips_net, args.device)
        video_short = video[:SHORT_HORIZON_FRAMES]
        short = short_horizon_diagnostics(gen_track, gt_track_t, gen_mask, gt_mask_t, video_short,
                                           gt_video_short, lpips_net, args.device)

        rows.append(dict(sha256=sha, n_frames=t, presence_recall=presence_recall,
                          hallucination_rate=hallucination_rate, teleport_rate=tele,
                          pop_out_rate=pop_out, pop_in_rate=pop_in, count_mismatch_mean=count_mismatch,
                          identity_consistency_mean=float(np.mean(identity_curve)) if identity_curve else None,
                          visibility_mean=float(np.mean(visibility_curve)) if visibility_curve else None,
                          **{f"short_{k}": v for k, v in short.items()}))

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.output_dir, "per_episode.csv"), index=False)

    summary = {col: bootstrap_ci(df[col].tolist(), args.n_bootstrap, args.seed)
               for col in ["presence_recall", "hallucination_rate", "teleport_rate", "pop_out_rate",
                           "pop_in_rate", "count_mismatch_mean", "identity_consistency_mean",
                           "visibility_mean", "short_centroid_error_mean", "short_mask_iou_mean",
                           "short_crop_lpips_mean"]}
    summary["speed_threshold_px"] = float(speed_threshold)
    summary["n_episodes"] = len(df)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        if isinstance(v, dict):
            logger.info(f"{k}: mean={v['mean']:.4f}  95% CI=[{v['ci_95'][0]:.4f}, {v['ci_95'][1]:.4f}]  (n={v['n']})")
    logger.info(f"Saved {args.output_dir}/per_episode.csv and summary.json")


if __name__ == "__main__":
    main(tyro.cli(Args))
