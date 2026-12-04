#!/bin/bash
# Ablation: PERSIST's STATIC-dataset (full29k) checkpoints, evaluated directly on seg10k's eval1 --
# i.e. before any dynamic-dataset (seg10k) fine-tuning. Clone of rollouts_seg10k.sh, repointed at
# outputs/runs_full29k/inference_weights instead of outputs/runs_seg10k/inference_weights. Compares
# against the already-computed dynamic (seg10k-finetuned) results at
# /data/lsokoudj/eval_seg10k/{fvd,fid,global_metrics}/persist.
#
# Full29k checkpoints used (most-trained LoRA checkpoint per component, see outputs/runs_full29k/
# inference_weights/): camera r32 step 140000, voxel r32 step 70000, pixel r32 step 70000.
#
# After all rollouts are present, chains straight into FVD/FID/global-metric scoring on the FIRST
# listed GPU only (scoring isn't distributed) -- so this one script does the whole ablation
# unattended: rollout -> score -> done.
#
# Usage: nohup setsid bash rollouts_seg10k_static.sh <gpu0,gpu1,...> [batch] \
#          > outputs/eval_seg10k/logs/persist_static_rollouts.log 2>&1 &
# Paths are overridable without editing this file, e.g.:
#   DATASET=/path/to/seg10k/eval1 OUT_ROOT=/path/to/eval_seg10k bash rollouts_seg10k_static.sh 0,1
set -uo pipefail

GPUS="${1:?comma-separated GPU list required, e.g. 0,1}"
BATCH="${2:-1}"
MAX_BATCH_TRIES=3

cd ~/PERSIST || exit 1
source .venv/bin/activate
export PYTHONPATH=.
export PATH="$HOME/PERSIST/.venv/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPUS"
NUM_GPUS=$(python3 -c "print(len('$GPUS'.split(',')))")

: "${DATASET:=$(pwd)/datasets/seg10k/eval1}"
: "${OUT_ROOT:=$(pwd)/outputs/eval_seg10k}"
P=checkpoints/pretrained
W=outputs/runs_full29k/inference_weights
OUT="$OUT_ROOT/rollouts/persist/static_full29k"
FVD_OUT="$OUT_ROOT/fvd/persist_static"
FID_OUT="$OUT_ROOT/fid/persist_static"
GLOBAL_OUT="$OUT_ROOT/global_metrics/persist_static"
mkdir -p "$OUT" "$FVD_OUT" "$FID_OUT" "$GLOBAL_OUT"

CKPT_FLAGS="--checkpoints.voxel-encoder $P/voxel-encoder/model.safetensors \
  --checkpoints.voxel-decoder $P/voxel-decoder/model.safetensors \
  --checkpoints.pixel-vae $P/pixel-vae/model.safetensors \
  --checkpoints.voxel-denoiser $W/voxel_lora-r32_step70000.safetensors \
  --checkpoints.camera-model $W/camera_lora-r32_step140000.safetensors \
  --checkpoints.pixel-denoiser $W/pixel_lora-r32_step70000.safetensors \
  --checkpoints.voxel-class-embedder $P/voxel-class-embedder/model.safetensors"

all_validation_shas() {
  python3 -c "
import pandas as pd
m = pd.read_csv('$DATASET/metadata.csv')
m = m[(m['validation_set'] == True) & (m['level_quality_score'] >= 1.0)]
print(','.join(m['sha256'].tolist()))
"
}

missing_shas() {
  python3 -c "
import os
candidates = '$1'.split(',') if '$1' else []
missing = [s for s in candidates if not os.path.exists(os.path.join('$OUT', f'XL_{s}.mp4'))]
print(','.join(missing))
"
}

run_batch() {
  accelerate launch --multi_gpu --num_processes "$NUM_GPUS" --mixed_precision bf16 --dynamo_backend no \
    -m scripts.run_inference \
    --pipeline-variant XL --dataset-path "$DATASET" --eval-instances "$1" --num-frames 600 \
    --include-initial-voxel-frame --include-initial-pixel-frame --seed 0 --mixed-precision bf16 \
    --batch-size "$BATCH" --output-dir "$OUT" \
    $CKPT_FLAGS
}

run_single() {
  gpu_a="${GPUS%%,*}"
  CUDA_VISIBLE_DEVICES="$gpu_a" python -m scripts.run_inference \
    --pipeline-variant XL --dataset-path "$DATASET" --eval-instances "$1" --num-frames 600 \
    --include-initial-voxel-frame --include-initial-pixel-frame --seed 0 --mixed-precision bf16 \
    --batch-size 1 --output-dir "$OUT" \
    $CKPT_FLAGS
}

ALL=$(all_validation_shas)
TOTAL=$(python3 -c "print(len('$ALL'.split(',')) if '$ALL' else 0)")
echo "=== seg10k/eval1 persist STATIC(full29k) w_v0: $TOTAL validation episode(s), $(date) ==="

try=0
while [ "$try" -lt "$MAX_BATCH_TRIES" ]; do
  MISSING=$(missing_shas "$ALL")
  if [ -z "$MISSING" ]; then
    echo "=== all $TOTAL episodes present after $try batch attempt(s) ==="
    break
  fi
  N_MISSING=$(python3 -c "print(len('$MISSING'.split(',')))")
  try=$((try + 1))
  echo "=== batch attempt $try/$MAX_BATCH_TRIES: $N_MISSING missing, $(date) ==="
  run_batch "$MISSING" || echo "=== batch attempt $try failed (continuing, will retry/isolate) ==="
done

MISSING=$(missing_shas "$ALL")
if [ -n "$MISSING" ]; then
  echo "=== $MAX_BATCH_TRIES batch attempts exhausted; isolating remaining episodes one at a time ==="
  FAILED=""
  IFS=',' read -ra REMAINING <<< "$MISSING"
  for sha in "${REMAINING[@]}"; do
    echo "--- isolating $sha, $(date) ---"
    if ! run_single "$sha"; then
      echo "--- FAILED (isolated): $sha ---"
      FAILED="$FAILED,$sha"
    fi
  done
  if [ -n "$FAILED" ]; then
    echo "=== giving up on: ${FAILED#,} -- report this to the user ==="
  fi
fi

FINAL_MISSING=$(missing_shas "$ALL")
N_DONE=$(python3 -c "print($TOTAL - (len('$FINAL_MISSING'.split(',')) if '$FINAL_MISSING' else 0))")
echo "=== rollouts done: $N_DONE/$TOTAL present, $(date) ==="

echo "=== starting scoring on GPU ${GPUS%%,*} only, $(date) ==="
SCORE_GPU="${GPUS%%,*}"
CUDA_VISIBLE_DEVICES="$SCORE_GPU" python -m scripts.score_fvd_videos_bootstrap \
  --dataset-path "$DATASET" --rollout-dir "$OUT" --frame-lengths 200 400 600 \
  --output-dir "$FVD_OUT" --set-name seg10k_eval1 --mode-name persist_static --device cuda:0
echo "=== FVD done, $(date) ==="

CUDA_VISIBLE_DEVICES="$SCORE_GPU" python -m scripts.score_fid_videos_bootstrap \
  --dataset-path "$DATASET" --rollout-dir "$OUT" --frame-lengths 200 400 600 \
  --output-dir "$FID_OUT" --set-name seg10k_eval1 --mode-name persist_static --device cuda:0
echo "=== FID done, $(date) ==="

CUDA_VISIBLE_DEVICES="$SCORE_GPU" python -m dataset_toolkits.manifests.seg10k.score_global_metrics \
  --dataset-path "$DATASET" --rollout-dir "$OUT" --output-dir "$GLOBAL_OUT" --device cuda:0
echo "=== global metrics done, $(date) ==="

echo "=== seg10k/eval1 persist STATIC(full29k) ablation all done, $(date) ==="
