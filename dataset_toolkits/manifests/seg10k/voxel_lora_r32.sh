#!/bin/bash
# Voxel-denoiser (XL) LoRA fine-tune on seg10k (moving agents), starting from the best static LoRA
# voxel checkpoint. Reconstructed from this project's actual wandb run metadata (the original launch
# wasn't saved to a script) -- args here match run "seg10k-voxel-denoiser-xl-lora-r32" exactly.
# Usage: run from the repo root:
#   [NODES=8] bash dataset_toolkits/manifests/seg10k/voxel_lora_r32.sh
M=dataset_toolkits/manifests/full29k
R="$(pwd)/outputs/runs_seg10k"
mkdir -p "$R/logs"
export DATASET=datasets/seg10k/train OUT_DIR=$R WANDB_DIR=$R WANDB_PROJECT=persist-seg10k RUN_PREFIX=seg10k
export INIT_CKPT=outputs/runs_full29k/inference_weights/voxel_lora-r32_upd10000.safetensors
export LORA_RANK=32 NOISE_COND=0.1
export TOTAL_STEPS=40000 I_VAL=250 I_SAVE=250 GRAD_ACC=4 LR=1e-4 WARMUP=1000
sbatch --nodes=${NODES:-8} --gres=gpu:a100:1 --cpus-per-task=24 --mem=180G --time=4-00:00:00 \
    --job-name=seg10k-voxel-lora-r32 --output="$R/logs/%x_%j.log" $M/train_full29k.slurm voxel
