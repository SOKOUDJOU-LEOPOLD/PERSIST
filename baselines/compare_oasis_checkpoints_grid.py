"""4-way qualitative + quantitative comparison grid for the dynamic-dataset (hudlike100) fine-tune:
GT | Oasis starting checkpoint (hudnav-61500, pre-dynamic-finetune) | finetuned latest (step 20000)
| finetuned best (lowest val/loss) -- for a single episode, full 600-frame autoregressive rollout.

Reuses generate_rollout (the exact sampling function training-time eval and FVD scoring both use)
and load_finetuned_dit (auto-detects gated/action_dim from each checkpoint's own weight shape --
works unchanged for best.pt, which has no optimizer/scheduler keys, only "model"). Uses the NATIVE
25-dim action layout (augment_actions_to_oasis_native_layout), matching how all three checkpoints
being compared were actually trained -- NOT the raw 23-dim path make_comparison_grid_oasis.py uses
for its own (different, untrained-vs-finetuned) comparison.

Per-frame PSNR is burned live into each generated panel (mirrors generate_oasis_native_grid.py).
Mean PSNR/SSIM/LPIPS over the full rollout, per model, are computed once and burned as a static
header on every frame of that panel, plus saved to a .json alongside the video and printed to
stdout -- the "necessary metrics to compare" requested, not just a qualitative side-by-side.

Example:
    cd baselines
    .venv/bin/python compare_oasis_checkpoints_grid.py \
        --level-id 1473323939 --split-name train --device cuda:0
"""
import json
import os
import sys
from dataclasses import dataclass

import av
import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "open-oasis"))

from finetune_oasis import load_finetuned_dit  # noqa: E402
from finetune_oasis_rollout import generate_rollout, shift_actions  # noqa: E402
from craftium_action_features import augment_actions_to_oasis_native_layout  # noqa: E402


@dataclass
class Args:
    level_id: str
    """Episode seed/directory name under --dataset-root."""
    split_name: str = ""
    """Just a label for filenames/titles (e.g. "train" or "val") -- not used to select data."""
    dataset_root: str = "../datasets/hudlike100/raw/OpenWorldCreative-v0"
    oasis_start_ckpt: str = "../outputs/finetune_oasis_luanti_hudnav_1000ep/step_061500.pt"
    finetuned_latest_ckpt: str = "../outputs/finetune_oasis_hudlike100/final.pt"
    finetuned_best_ckpt: str = "../outputs/finetune_oasis_hudlike100/best.pt"
    vae_ckpt: str = "open-oasis/vit-l-20.safetensors"
    num_frames: int = 600
    ddim_steps: int = 10
    fps: int = 24
    output_dir: str = "../outputs/oasis_hudlike100_comparison_grids"
    device: str = "cuda:0"
    seed: int = 0


def psnr(gen: np.ndarray, real: np.ndarray) -> float:
    mse = np.mean((gen.astype(np.float32) - real.astype(np.float32)) ** 2)
    if mse < 1e-10:
        return 99.0
    return float(10 * np.log10(255.0**2 / mse))


def label_panel(frame: np.ndarray, title: str, header: str, psnr_text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    canvas = Image.new("RGB", (img.width, img.height + 56), (20, 20, 20))
    canvas.paste(img, (0, 56))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = font_small = ImageFont.load_default()
    draw.text((8, 4), title, fill=(255, 255, 255), font=font)
    if header:
        draw.text((8, 26), header, fill=(180, 200, 255), font=font_small)
    if psnr_text:
        draw.rectangle([(0, canvas.height - 24), (170, canvas.height)], fill=(0, 0, 0))
        draw.text((8, canvas.height - 21), psnr_text, fill=(120, 255, 120), font=font_small)
    return np.array(canvas)


def load_real_and_native_actions(dataset_root: str, level_id: str, num_frames: int):
    level_dir = os.path.join(dataset_root, level_id)
    container = av.open(os.path.join(level_dir, "rgb.mp4"))
    real_frames = []
    for i, frame in enumerate(container.decode(container.streams.video[0])):
        if i >= num_frames:
            break
        real_frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    real = np.stack(real_frames)  # (T, H, W, 3) uint8

    npz = np.load(os.path.join(level_dir, "data.npz"))
    action_pool = augment_actions_to_oasis_native_layout(
        npz["action"], npz["player_yaw"], npz["player_pitch"]
    )  # (600, 25)
    raw_action = torch.from_numpy(action_pool[:num_frames].astype(np.float32))
    actions = shift_actions(raw_action)
    seed_frame = torch.from_numpy(real[0]).float().permute(2, 0, 1) / 255.0
    return real, actions, seed_frame


@torch.no_grad()
def compute_rollout_metrics(gen: np.ndarray, real: np.ndarray, device: str,
                             ssim_metric, lpips_metric) -> dict:
    """Mean PSNR/SSIM/LPIPS over every frame of a full rollout (gen) vs ground truth (real),
    both (T, H, W, 3) uint8. SSIM/LPIPS need [0,1] float, channel-first, batched -- same
    convention finetune_oasis.py's compute_eval_metrics uses for its (much cheaper) one-step
    check, applied here per-frame over the whole rollout instead."""
    T = gen.shape[0]
    psnr_per_frame = np.array([psnr(gen[t], real[t]) for t in range(T)], dtype=np.float32)

    gen_t = torch.from_numpy(gen).float().permute(0, 3, 1, 2).to(device) / 255.0
    real_t = torch.from_numpy(real).float().permute(0, 3, 1, 2).to(device) / 255.0
    ssim_vals, lpips_vals = [], []
    chunk = 32
    for i in range(0, T, chunk):
        g, r = gen_t[i:i + chunk], real_t[i:i + chunk]
        ssim_vals.append(ssim_metric(g, r).item())
        lpips_vals.append(lpips_metric(g, r).item())
    return {
        "psnr_per_frame": psnr_per_frame,
        "psnr_mean": float(psnr_per_frame.mean()),
        "ssim_mean": float(np.mean(ssim_vals)),
        "lpips_mean": float(np.mean(lpips_vals)),
    }


@torch.no_grad()
def main(args: Args):
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)

    from vae import VAE_models
    from safetensors.torch import load_file

    vae = VAE_models["vit-l-20-shallow-encoder"]()
    vae.load_state_dict(load_file(args.vae_ckpt))
    vae = vae.to(device).eval()

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)

    real, actions, seed_frame = load_real_and_native_actions(args.dataset_root, args.level_id, args.num_frames)

    models = [
        ("Oasis start (hudnav-61500)", args.oasis_start_ckpt),
        ("Finetuned latest (step 20000)", args.finetuned_latest_ckpt),
        ("Finetuned best (lowest val loss)", args.finetuned_best_ckpt),
    ]

    rollouts = {}
    metrics = {}
    for name, ckpt_path in models:
        torch.manual_seed(args.seed)
        model, step = load_finetuned_dit(ckpt_path, device)
        print(f"[{name}] loaded checkpoint at step={step} from {ckpt_path}")
        gen = generate_rollout(
            model, vae, seed_frame, actions, args.num_frames, device,
            ddim_steps=args.ddim_steps, desc=f"{name} ({args.level_id})", show_progress=True,
        ).numpy()  # (T, H, W, 3) uint8
        n = min(real.shape[0], gen.shape[0])
        m = compute_rollout_metrics(gen[:n], real[:n], device, ssim_metric, lpips_metric)
        rollouts[name] = gen[:n]
        metrics[name] = m
        print(f"[{name}] PSNR={m['psnr_mean']:.2f}dB SSIM={m['ssim_mean']:.4f} LPIPS={m['lpips_mean']:.4f}")
        del model
        torch.cuda.empty_cache()

    n = min(real.shape[0], *[r.shape[0] for r in rollouts.values()])
    real_n = real[:n]

    headers = {
        name: f"PSNR {metrics[name]['psnr_mean']:.1f}dB  SSIM {metrics[name]['ssim_mean']:.3f}  "
              f"LPIPS {metrics[name]['lpips_mean']:.3f}"
        for name, _ in models
    }

    frames_out = []
    for t in range(n):
        panels = [label_panel(real_n[t], "GT video", "", "")]
        for name, _ in models:
            gen = rollouts[name]
            panels.append(label_panel(
                gen[t], name, headers[name], f"frame PSNR: {metrics[name]['psnr_per_frame'][t]:.1f}dB"
            ))
        frames_out.append(np.concatenate(panels, axis=1))

    split_tag = f"_{args.split_name}" if args.split_name else ""
    out_path = os.path.join(args.output_dir, f"grid_{args.level_id}{split_tag}.mp4")
    imageio.mimsave(out_path, frames_out, fps=args.fps)
    print(f"Saved comparison grid to {out_path} ({n} frames)")

    metrics_path = out_path.replace(".mp4", "_metrics.json")
    json.dump({
        "level_id": args.level_id, "split_name": args.split_name, "num_frames": n,
        "metrics": {name: {k: v for k, v in m.items() if k != "psnr_per_frame"} for name, m in metrics.items()},
    }, open(metrics_path, "w"), indent=2)
    print(f"Saved metrics to {metrics_path}")

    npz_path = out_path.replace(".mp4", ".npz")
    np.savez(
        npz_path, real=real_n, level_id=args.level_id,
        **{name.replace(" ", "_").replace("(", "").replace(")", ""): rollouts[name] for name, _ in models},
        **{f"psnr_{name.replace(' ', '_').replace('(', '').replace(')', '')}": metrics[name]["psnr_per_frame"]
           for name, _ in models},
    )
    print(f"Saved raw arrays to {npz_path}")


if __name__ == "__main__":
    import tyro

    main(tyro.cli(Args))
