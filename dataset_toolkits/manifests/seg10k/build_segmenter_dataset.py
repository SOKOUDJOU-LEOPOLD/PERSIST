"""Build a frame-level manifest for training the agent segmenter, from seg10k's `train` pool only
(never touches `eval1`, which is reserved for the final PERSIST-vs-Oasis evaluation).

Selects ~N episodes from `train`'s validation_set==False & level_quality_score>=1.0 pool (9277
episodes), stratified by agent-screen-coverage score (same formula as pick_agent_episodes.py: sum
over "entity"-kind seg_classes.json classes of pixel_fraction * frames) so the segmenter sees a
realistic range of agent sizes/counts/distances, not just the most agent-heavy episodes. Splits by
EPISODE (not frame) into segmenter_train/segmenter_val. Subsamples every Kth frame per episode.
Labels (agent masks) are computed on the fly at training time via agent_mask(), not precomputed here
-- this manifest only lists which (sha256, local_path, frame_index) rows exist and which split they
belong to.

Usage: python -m dataset_toolkits.manifests.seg10k.build_segmenter_dataset \
    [--dataset-path /path/to/seg10k/train] [--n-episodes 500] [--frame-stride 5] \
    [--val-frac 0.1] [--seed 0] [--out dataset_toolkits/manifests/seg10k/segmenter_manifest.csv]
"""
import argparse
import json

import numpy as np
import pandas as pd

N_FRAMES = 600


def agent_coverage_score(ds, local_path):
    classes = json.load(open(f"{ds}/{local_path}/seg_classes.json"))["classes"]
    agents = [c for c in classes if c["kind"] == "entity"]
    return sum(c["pixel_fraction"] * c["frames"] for c in agents)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", default="datasets/seg10k/train")
    p.add_argument("--n-episodes", type=int, default=500)
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--n-bins", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="dataset_toolkits/manifests/seg10k/segmenter_manifest.csv")
    args = p.parse_args()
    DS = args.dataset_path

    meta = pd.read_csv(f"{DS}/metadata.csv")
    pool = meta[(meta.validation_set == False) & (meta.level_quality_score >= 1.0)].reset_index(drop=True)
    print(f"train pool (validation_set==False & level_quality_score>=1.0): {len(pool)} episodes")

    rng = np.random.default_rng(args.seed)
    scores = np.array([agent_coverage_score(DS, p_) for p_ in pool.local_path], dtype=np.float64)
    pool = pool.assign(agent_score=scores)
    print("agent_score quantiles:", pool.agent_score.quantile([0, .1, .25, .5, .75, .9, 1.0]).to_dict())

    # Stratify by score decile so the segmenter sees a realistic spread of agent coverage, not only
    # the most agent-heavy episodes (what pick_agent_episodes.py's top-N selection would give).
    bins = pd.qcut(pool.agent_score, q=args.n_bins, duplicates="drop", labels=False)
    pool = pool.assign(bin=bins)
    per_bin = max(1, args.n_episodes // pool.bin.nunique())
    selected = (
        pool.groupby("bin", group_keys=False)
        .apply(lambda g: g.sample(n=min(per_bin, len(g)), random_state=args.seed))
    )
    if len(selected) < args.n_episodes:
        remaining = pool.drop(selected.index)
        extra = remaining.sample(n=min(args.n_episodes - len(selected), len(remaining)), random_state=args.seed)
        selected = pd.concat([selected, extra])
    selected = selected.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    print(f"selected {len(selected)} episodes, stratified across {pool.bin.nunique()} score-deciles")

    n_val_eps = max(1, int(round(len(selected) * args.val_frac)))
    val_eps = set(selected.sample(n=n_val_eps, random_state=args.seed).sha256)
    frame_idxs = list(range(0, N_FRAMES, args.frame_stride))

    rows = []
    for _, row in selected.iterrows():
        split = "segmenter_val" if row.sha256 in val_eps else "segmenter_train"
        for fi in frame_idxs:
            rows.append(dict(sha256=row.sha256, local_path=row.local_path, frame_index=fi,
                              agent_score=row.agent_score, split=split))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.out, index=False)
    print(f"wrote {len(manifest)} frame rows ({manifest.split.value_counts().to_dict()}) to {args.out}")
    print(f"episodes: train={len(selected) - n_val_eps}, val={n_val_eps}")


if __name__ == "__main__":
    main()
