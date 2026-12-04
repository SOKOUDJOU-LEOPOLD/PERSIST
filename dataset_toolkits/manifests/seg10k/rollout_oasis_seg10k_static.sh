#!/bin/bash
# Ablation: Oasis's STATIC-dataset (hudnav-1000ep) checkpoint, evaluated directly on seg10k's eval1
# -- before any dynamic-dataset (seg10k) fine-tuning. Rolls out all 197 eval1 validation episodes
# on a single GPU (rollout_oasis_seg10k.py already batches internally), then chains into FVD/FID/
# global-metric scoring on the same GPU. Compares against the already-computed dynamic
# (seg10k-finetuned) results at /data/lsokoudj/eval_seg10k/{fvd,fid,global_metrics}/oasis.
#
# Usage: nohup setsid bash rollout_oasis_seg10k_static.sh <gpu> \
#          > outputs/eval_seg10k/logs/oasis_static_rollouts.log 2>&1 &
# Paths are overridable without editing this file, e.g.:
#   DATASET=/path/to/seg10k/eval1 OUT_ROOT=/path/to/eval_seg10k bash rollout_oasis_seg10k_static.sh 2
set -uo pipefail

GPU="${1:?single GPU index required, e.g. 2}"

cd ~/PERSIST || exit 1
source .venv/bin/activate
export PYTHONPATH=.
export PATH="$HOME/PERSIST/.venv/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

: "${DATASET:=$(pwd)/datasets/seg10k/eval1}"
: "${OUT_ROOT:=$(pwd)/outputs/eval_seg10k}"
OUT="$OUT_ROOT/rollouts/oasis_static_hudnav"
FVD_OUT="$OUT_ROOT/fvd/oasis_static"
FID_OUT="$OUT_ROOT/fid/oasis_static"
GLOBAL_OUT="$OUT_ROOT/global_metrics/oasis_static"
CKPT="outputs/finetune_oasis_luanti_hudnav_1000ep/step_061500.pt"
mkdir -p "$OUT" "$FVD_OUT" "$FID_OUT" "$GLOBAL_OUT"

echo "=== seg10k/eval1 oasis STATIC(hudnav-1000ep) rollout starting on GPU $GPU, $(date) ==="
MAX_TRIES=3
try=0
while [ "$try" -lt "$MAX_TRIES" ]; do
  try=$((try + 1))
  echo "=== rollout attempt $try/$MAX_TRIES, $(date) ==="
  CUDA_VISIBLE_DEVICES="$GPU" python -m dataset_toolkits.manifests.seg10k.rollout_oasis_seg10k \
    --ckpt-path "$CKPT" --dataset-path "$DATASET" --output-dir "$OUT" \
    --batch-size 4 --device cuda:0 && break
  echo "=== rollout attempt $try failed (continuing/retrying -- script is resumable, skips done episodes) ==="
done
echo "=== rollout stage finished (or exhausted retries), $(date) ==="

echo "=== starting scoring on GPU $GPU, $(date) ==="
CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.score_fvd_videos_bootstrap \
  --dataset-path "$DATASET" --rollout-dir "$OUT" --frame-lengths 200 400 600 \
  --output-dir "$FVD_OUT" --set-name seg10k_eval1 --mode-name oasis_static --device cuda:0
echo "=== FVD done, $(date) ==="

CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.score_fid_videos_bootstrap \
  --dataset-path "$DATASET" --rollout-dir "$OUT" --frame-lengths 200 400 600 \
  --output-dir "$FID_OUT" --set-name seg10k_eval1 --mode-name oasis_static --device cuda:0
echo "=== FID done, $(date) ==="

CUDA_VISIBLE_DEVICES="$GPU" python -m dataset_toolkits.manifests.seg10k.score_global_metrics \
  --dataset-path "$DATASET" --rollout-dir "$OUT" --output-dir "$GLOBAL_OUT" --device cuda:0
echo "=== global metrics done, $(date) ==="

echo "=== seg10k/eval1 oasis STATIC(hudnav-1000ep) ablation all done, $(date) ==="
