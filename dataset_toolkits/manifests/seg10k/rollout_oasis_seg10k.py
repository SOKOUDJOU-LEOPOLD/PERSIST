"""Generate Oasis rollouts on seg10k's `eval1` eval set, sha256-named (Oasis_<sha256>.mp4) so the
SAME unmodified FVD/PSNR/SSIM/LPIPS scoring code used for PERSIST's XL_<sha256>.mp4 rollouts can
score both models identically (eval_oasis_finetuned_fvd.py's own {level_id}.mp4 naming and
level_*-glob --all-episodes mode don't match seg10k's bare-numeric-id episodes, hence this driver
instead of reusing that script directly).

Correction established this session: outputs/finetune_oasis_seg10k/best.pt expects the 25-dim
NATIVE Oasis action layout (external_cond.linear.weight.shape == (1024, 25)), not the raw 23-dim
Craftium layout -- load_finetuned_dit() auto-detects this from the checkpoint's own weight shape,
but the ACTIONS tensor must still be built with augment_actions_to_oasis_native_layout() to match,
exactly as compare_oasis_checkpoints_grid.py's load_real_and_native_actions() does.

Batches multiple episodes together per generate_rollout_batch call (amortizes DiT compute), shards
episodes across independent single-GPU processes via --shard-index/--num-shards (no SLURM on this
machine, and no DDP needed -- each shard is a fully independent process on its own GPU).

Usage: CUDA_VISIBLE_DEVICES=<gpu> python -m dataset_toolkits.manifests.seg10k.rollout_oasis_seg10k \
    --shard-index 0 --num-shards 2 [--max-episodes 3] [--num-frames 60]
"""
import dataclasses
import os
import sys

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch
import tyro

BASELINES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "baselines")
sys.path.insert(0, os.path.abspath(BASELINES_DIR))
sys.path.insert(0, os.path.abspath(os.path.join(BASELINES_DIR, "open-oasis")))

from finetune_oasis import load_finetuned_dit  # noqa: E402
from finetune_oasis_rollout import generate_rollout_batch, shift_actions  # noqa: E402
from craftium_action_features import augment_actions_to_oasis_native_layout  # noqa: E402


@dataclasses.dataclass
class Args:
    ckpt_path: str = "outputs/finetune_oasis_seg10k/best.pt"
    vae_ckpt: str = "baselines/open-oasis/vit-l-20.safetensors"
    dataset_path: str = "/data/lsokoudj/seg10k/eval1"
    output_dir: str = "/data/lsokoudj/eval_seg10k/rollouts/oasis"
    num_frames: int = 600
    ddim_steps: int = 10
    batch_size: int = 4
    device: str = "cuda:0"
    shard_index: int = 0
    num_shards: int = 1
    max_episodes: int = -1  # -1 = no cap; set e.g. 3 for a smoke test
    episode_shas: str = ""  # comma-separated sha256 list; overrides shard/max-episodes selection


def load_episode(dataset_path, local_path, num_frames):
    """Mirrors compare_oasis_checkpoints_grid.py's load_real_and_native_actions, but reads only
    the first frame via av (we don't need the full real video here -- that comes from the
    ground-truth rgb.mp4 directly at scoring time, no need to duplicate it in this rollout step)."""
    import av
    level_dir = os.path.join(dataset_path, local_path)
    with av.open(os.path.join(level_dir, "rgb.mp4")) as container:
        first_frame = next(container.decode(container.streams.video[0])).to_ndarray(format="rgb24")

    npz = np.load(os.path.join(level_dir, "data.npz"))
    action_pool = augment_actions_to_oasis_native_layout(
        npz["action"], npz["player_yaw"], npz["player_pitch"]
    )  # (600, 25)
    raw_action = torch.from_numpy(action_pool[:num_frames].astype(np.float32))
    actions = shift_actions(raw_action)
    seed_frame = torch.from_numpy(first_frame).float().permute(2, 0, 1) / 255.0
    return seed_frame, actions


def main():
    args = tyro.cli(Args)
    os.makedirs(args.output_dir, exist_ok=True)

    meta = pd.read_csv(os.path.join(args.dataset_path, "metadata.csv"))
    meta = meta[(meta.validation_set == True) & (meta.level_quality_score >= 1.0)].sort_values("sha256")  # noqa: E712
    episodes = list(zip(meta.sha256, meta.local_path))
    if args.episode_shas:
        wanted = set(args.episode_shas.split(","))
        episodes = [(s, lp) for s, lp in episodes if s in wanted]
    else:
        episodes = episodes[args.shard_index::args.num_shards]
        if args.max_episodes > 0:
            episodes = episodes[: args.max_episodes]
    episodes = [(sha, lp) for sha, lp in episodes
                if not os.path.exists(os.path.join(args.output_dir, f"Oasis_{sha}.mp4"))]
    print(f"shard {args.shard_index}/{args.num_shards}: {len(episodes)} episode(s) to generate "
          f"(already-present ones skipped)")
    if not episodes:
        return

    model, ckpt_step = load_finetuned_dit(args.ckpt_path, args.device)
    print(f"loaded {args.ckpt_path} (step={ckpt_step}, action_dim={model.external_cond.weight.shape[1] if hasattr(model.external_cond, 'weight') else model.external_cond.linear.weight.shape[1]})")

    from vae import VAE_models
    from safetensors.torch import load_file
    vae = VAE_models["vit-l-20-shallow-encoder"]()
    vae.load_state_dict(load_file(args.vae_ckpt))
    vae = vae.to(args.device).eval()

    for i in range(0, len(episodes), args.batch_size):
        batch = episodes[i : i + args.batch_size]
        seed_frames, actions = [], []
        for sha, local_path in batch:
            sf, ac = load_episode(args.dataset_path, local_path, args.num_frames)
            seed_frames.append(sf)
            actions.append(ac)
        seed_frames = torch.stack(seed_frames)
        actions = torch.stack(actions)
        print(f"generating batch {i // args.batch_size + 1}/{(len(episodes) + args.batch_size - 1) // args.batch_size}: "
              f"{[s[:12] for s, _ in batch]}", flush=True)
        rollouts = generate_rollout_batch(
            model, vae, seed_frames, actions, args.num_frames, args.device,
            ddim_steps=args.ddim_steps, desc=f"batch {i // args.batch_size}",
        )  # (B, num_frames, H, W, 3) uint8
        for (sha, _), frames in zip(batch, rollouts):
            out_path = os.path.join(args.output_dir, f"Oasis_{sha}.mp4")
            imageio.mimsave(out_path, frames.numpy(), fps=24, macro_block_size=None)
            print(f"  saved {out_path}", flush=True)

    print(f"shard {args.shard_index}/{args.num_shards} done.")


if __name__ == "__main__":
    main()
