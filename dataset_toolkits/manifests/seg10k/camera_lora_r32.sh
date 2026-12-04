#!/bin/bash
# Camera-model LoRA fine-tune on seg10k (moving agents), starting from the best static LoRA camera
# checkpoint. Reconstructed from this project's actual wandb run metadata (the original launch
# wasn't saved to a script) -- args here match run "seg10k-camera-model-lora-r32" exactly (the
# template's defaults already match this run for total-steps/lr/warmup/grad-accum/i-val/i-save, so
# only the overrides actually needed are set below).
# Usage: run from the repo root:
#   [NODES=1] bash dataset_toolkits/manifests/seg10k/camera_lora_r32.sh
M=dataset_toolkits/manifests/full29k
R="$(pwd)/outputs/runs_seg10k"
mkdir -p "$R/logs"
export DATASET=datasets/seg10k/train OUT_DIR=$R WANDB_DIR=$R WANDB_PROJECT=persist-seg10k RUN_PREFIX=seg10k
export INIT_CKPT=outputs/runs_full29k/inference_weights/camera_lora-r32_step116000.safetensors
export LORA_RANK=32 VAL_AT_START=1
sbatch --nodes=${NODES:-1} --gres=gpu:a100:2 --cpus-per-task=24 --mem=180G --time=4-00:00:00 \
    --job-name=seg10k-camera-lora-r32 --output="$R/logs/%x_%j.log" $M/train_full29k.slurm camera
