"""Builds an Oasis fine-tuning split for the seg10k dataset (dynamic, moving-agent Craftium
episodes), from the dataset's own metadata.csv -- unlike scripts/make_luanti_1000ep_split.py (which
sources from a raw HF splits.json), seg10k has already been preprocessed locally and has its own
metadata.csv with a validation_set column assigned by dataset_toolkits/assign_validation_split.py.

- val: the existing `validation_set == True` episodes in metadata.csv (200, by construction) --
  reused as-is, NOT a fresh random draw, so Oasis is held out on the exact same episodes PERSIST's
  own voxel/pixel seg10k fine-tunes already treat as held-out. Keeps a single, consistent held-out
  set across every model trained on this dataset.
- train: all remaining episodes with level_quality_score > 0 (voxelized == True -- the 123
  level_quality_score == 0 rows are corrupted/invalid raw episodes, excluded here too since it's
  the same raw data Oasis would read) and validation_set == False.
- train_eval: a fixed seeded subsample of train (default 200, capped at len(train)), for
  finetune_oasis.py's train-loss tracking metric (the "fixed" dataset mode).

Output shape matches the existing oasis_*ep.json split files -- {"train": [...], "train_eval":
[...], "val": [...]} with level_ids as bare episode directory names (the metadata.csv local_path's
basename, e.g. "1000202722") -- so CraftiumOasisDataset's existing load_split()/--split-path
mechanism works unchanged, once --dataset-root is pointed at
/data/lsokoudj/seg10k/train/raw/OpenWorldCreative-v0.

Example:
    python -m scripts.make_oasis_seg10k_split
"""
import json
import os
import random
from dataclasses import dataclass

import pandas as pd
import tyro


@dataclass
class Args:
    metadata_path: str = "/data/lsokoudj/seg10k/train/metadata.csv"
    output_path: str = "outputs/oasis_seg10k_split.json"
    train_eval_cap: int = 200
    seed: int = 0


def main(args: Args):
    metadata = pd.read_csv(args.metadata_path, dtype={"sha256": str})
    episode_id = metadata["local_path"].str.rsplit("/", n=1).str[-1]

    valid = metadata["level_quality_score"] > 0
    val_mask = valid & metadata["validation_set"]
    train_mask = valid & ~metadata["validation_set"]

    val_ids = sorted(episode_id[val_mask])
    train_ids = sorted(episode_id[train_mask])

    rng = random.Random(args.seed)
    shuffled_train = train_ids.copy()
    rng.shuffle(shuffled_train)
    train_eval_ids = sorted(shuffled_train[: min(args.train_eval_cap, len(shuffled_train))])

    assert set(train_ids).isdisjoint(val_ids), "train/val overlap -- bug in metadata filtering"
    assert set(train_eval_ids) <= set(train_ids), "train_eval must be a subset of train"

    out = {
        "seed": args.seed,
        "source": args.metadata_path,
        "train": train_ids,
        "train_eval": train_eval_ids,
        "val": val_ids,
    }
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"train={len(train_ids)} train_eval={len(train_eval_ids)} val={len(val_ids)} "
          f"-> {args.output_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
