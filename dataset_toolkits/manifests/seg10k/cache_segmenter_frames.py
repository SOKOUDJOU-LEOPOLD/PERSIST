"""One-time cache step for the agent-segmenter training manifest (build_segmenter_dataset.py).

Decoding seg.mp4 frame-by-frame via `av` for agent_mask() is slow (~14s/episode for the full
600-frame lossless video), and we only need every Nth frame. Re-decoding from raw video on every
training epoch would be wasteful, so this script decodes each selected episode ONCE, keeps only the
manifest's subsampled frame indices, and caches them as a compact .npz (rgb uint8 + binary mask) per
episode. Parallelized across CPU cores (decode is CPU-bound, no GPU needed) since there are 256
available on this machine.

Usage: python -m dataset_toolkits.manifests.seg10k.cache_segmenter_frames \
    [--dataset-path /path/to/seg10k/train] \
    [--manifest dataset_toolkits/manifests/seg10k/segmenter_manifest.csv] \
    [--cache-dir outputs/seg10k_segmenter_cache] [--workers 64]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torchvision.io as io

sys.path.insert(0, os.path.dirname(__file__))
from compose_pixel_trials import agent_mask  # noqa: E402


def cache_one(args):
    sha256, local_path, frame_idxs, cache_dir, ds = args
    out_path = f"{cache_dir}/{sha256}.npz"
    if os.path.exists(out_path):
        return sha256, "skipped"
    try:
        path = f"{ds}/{local_path}"
        rgb, _, _ = io.read_video(f"{path}/rgb.mp4", pts_unit="sec")  # (T, H, W, 3) uint8
        mask = agent_mask(path)  # (T, H, W, 1) float
        frame_idxs = [i for i in frame_idxs if i < len(rgb) and i < len(mask)]
        rgb_sub = rgb[frame_idxs].numpy().astype(np.uint8)
        mask_sub = (mask[frame_idxs, ..., 0] > 0.5).numpy().astype(np.bool_)
        np.savez_compressed(out_path, rgb=rgb_sub, mask=mask_sub, frame_idxs=np.array(frame_idxs))
        return sha256, "ok"
    except Exception as e:  # noqa: BLE001
        return sha256, f"error: {e}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", default="datasets/seg10k/train")
    p.add_argument("--manifest", default="dataset_toolkits/manifests/seg10k/segmenter_manifest.csv")
    p.add_argument("--cache-dir", default="outputs/seg10k_segmenter_cache")
    p.add_argument("--workers", type=int, default=64)
    args = p.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    episodes = manifest.groupby(["sha256", "local_path"])["frame_index"].apply(lambda s: sorted(s.unique())).reset_index()
    jobs = [(row.sha256, row.local_path, row.frame_index, args.cache_dir, args.dataset_path) for row in episodes.itertuples()]
    print(f"caching {len(jobs)} episodes with {args.workers} workers -> {args.cache_dir}")

    ok, skipped, errors = 0, 0, []
    with Pool(args.workers) as pool:
        for i, (sha, status) in enumerate(pool.imap_unordered(cache_one, jobs), 1):
            if status == "ok":
                ok += 1
            elif status == "skipped":
                skipped += 1
            else:
                errors.append((sha, status))
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done (ok={ok}, skipped={skipped}, errors={len(errors)})", flush=True)

    print(f"done: ok={ok}, skipped={skipped}, errors={len(errors)}")
    for sha, status in errors[:20]:
        print(f"  ERROR {sha[:12]}: {status}")


if __name__ == "__main__":
    main()
