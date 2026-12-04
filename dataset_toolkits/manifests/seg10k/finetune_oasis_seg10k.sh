#!/bin/bash
# Oasis fine-tune on seg10k (moving agents), starting from the static hudnav-1000ep checkpoint.
# Reconstructed from this run's own saved checkpoint args (outputs/finetune_oasis_seg10k/best.pt's
# "args" dict) -- the original launch command wasn't saved to a script. Needs the seg10k split
# file from make_oasis_seg10k_split.py (datasets/seg10k/train/metadata.csv -> outputs/oasis_seg10k_split.json)
# and the static hudnav-1000ep checkpoint (outputs/finetune_oasis_luanti_hudnav_1000ep/step_061500.pt)
# to already exist.
# Usage: run from the repo root, on a single GPU:
#   CUDA_VISIBLE_DEVICES=<gpu> bash dataset_toolkits/manifests/seg10k/finetune_oasis_seg10k.sh
set -uo pipefail

: "${DATASET_ROOT:=$(pwd)/datasets/seg10k/train/raw/OpenWorldCreative-v0}"
: "${SPLIT_PATH:=$(pwd)/outputs/oasis_seg10k_split.json}"
: "${INIT_FROM:=outputs/finetune_oasis_luanti_hudnav_1000ep/step_061500.pt}"
: "${OUTPUT_DIR:=$(pwd)/outputs/finetune_oasis_seg10k}"

python -m baselines.finetune_oasis \
    --split-path "$SPLIT_PATH" --dataset-root "$DATASET_ROOT" \
    --oasis-ckpt baselines/open-oasis/oasis500m.safetensors \
    --vae-ckpt baselines/open-oasis/vit-l-20.safetensors \
    --window-len 32 --batch-size 4 \
    --lr-adaln 1e-5 --lr-new-layer 1e-4 --lr-pretrained 1e-6 \
    --use-oasis-native-action-layout \
    --warmup-steps 200 --grad-clip-norm 1.0 --mixed-precision bf16 --grad-accumulation-steps 1 \
    --num-steps 20000 --init-from "$INIT_FROM" \
    --log-every 10 --checkpoint-every 250 --checkpoint-retention latest_and_best \
    --output-dir "$OUTPUT_DIR" --num-workers 4 --seed 0 --val-every 250 --eval-ddim-steps 10 \
    --use-wandb --wandb-project persist-oasis-finetune --wandb-run-name oasis-seg10k-init-from-hudnav61500
