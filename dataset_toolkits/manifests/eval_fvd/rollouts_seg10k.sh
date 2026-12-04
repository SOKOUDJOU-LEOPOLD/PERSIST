#!/bin/bash
# Seg10k eval rollouts (N GPUs): generate `XL_<sha256>.mp4` rollouts for every validation episode of
# `eval1` (seg10k's real held-out eval split, preprocessed via dataset_toolkits/build_dataset.sh
# --default-classdict reusing train's mt_voxel_classdict.json), in w_v0 mode (voxel+pixel initial
# frame given), then score FVD at 200/400/600 frames. Clone of
# dataset_toolkits/manifests/eval_fvd/rollouts_chzhang.sh, repointed at seg10k's checkpoints/dataset.
#
# Seg10k best LoRA system: voxel r32 step 8000 (best), camera r32 step 8000 (best), pixel r64 step
# 16000 (best) -- see outputs/runs_seg10k/inference_weights/.
#
# Each launch only generates episodes whose mp4 is still missing from the output dir, so a crash or
# a restart resumes rather than regenerating everything. After `MAX_BATCH_TRIES` batched attempts,
# any still-missing episodes are retried one at a time (first listed GPU, single episode) so a crash
# pinpoints the exact offending sha256 in the log instead of hiding inside a batch.
#
# Usage: nohup setsid bash rollouts_seg10k.sh <gpu0,gpu1,...> [batch] \
#          > outputs/eval_seg10k/logs/persist_rollouts.log 2>&1 &
# Paths are overridable without editing this file, e.g.:
#   DATASET=/path/to/seg10k/eval1 OUT_ROOT=/path/to/eval_seg10k bash rollouts_seg10k.sh 0,1
set -uo pipefail

GPUS="${1:?comma-separated GPU list required, e.g. 0,1,2,3}"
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
W=outputs/runs_seg10k/inference_weights
OUT="$OUT_ROOT/rollouts/persist/w_v0"
FVD_OUT="$OUT_ROOT/fvd/persist"
mkdir -p "$OUT" "$FVD_OUT"

CKPT_FLAGS="--checkpoints.voxel-encoder $P/voxel-encoder/model.safetensors \
  --checkpoints.voxel-decoder $P/voxel-decoder/model.safetensors \
  --checkpoints.pixel-vae $P/pixel-vae/model.safetensors \
  --checkpoints.voxel-denoiser $W/voxel_seg10k_lora-r32_best.safetensors \
  --checkpoints.camera-model $W/camera_seg10k_lora-r32_best.safetensors \
  --checkpoints.pixel-denoiser $W/pixel_seg10k_lora-r64_best.safetensors \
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
  # $1 = comma-separated candidate shas
  python3 -c "
import os
candidates = '$1'.split(',') if '$1' else []
missing = [s for s in candidates if not os.path.exists(os.path.join('$OUT', f'XL_{s}.mp4'))]
print(','.join(missing))
"
}

run_batch() {
  # $1 = comma-separated shas to roll out
  accelerate launch --multi_gpu --num_processes "$NUM_GPUS" --mixed_precision bf16 --dynamo_backend no \
    -m scripts.run_inference \
    --pipeline-variant XL --dataset-path "$DATASET" --eval-instances "$1" --num-frames 600 \
    --include-initial-voxel-frame --include-initial-pixel-frame --seed 0 --mixed-precision bf16 \
    --batch-size "$BATCH" --output-dir "$OUT" \
    $CKPT_FLAGS
}

run_single() {
  # $1 = one sha256, on GPU A only (single process, no accelerate multi_gpu)
  gpu_a="${GPUS%%,*}"
  CUDA_VISIBLE_DEVICES="$gpu_a" python -m scripts.run_inference \
    --pipeline-variant XL --dataset-path "$DATASET" --eval-instances "$1" --num-frames 600 \
    --include-initial-voxel-frame --include-initial-pixel-frame --seed 0 --mixed-precision bf16 \
    --batch-size 1 --output-dir "$OUT" \
    $CKPT_FLAGS
}

ALL=$(all_validation_shas)
TOTAL=$(python3 -c "print(len('$ALL'.split(',')) if '$ALL' else 0)")
echo "=== seg10k/eval1 persist w_v0: $TOTAL validation episode(s), $(date) ==="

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
echo "=== seg10k/eval1 persist w_v0 all done, $(date) ==="
