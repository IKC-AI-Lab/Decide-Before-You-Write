#!/usr/bin/env bash
# Stage 09 (EDM encoder): the anatomy head, so the system reads the CT alone (the RadGenome anatomy masks are training
# targets only). 1. caches the frozen 3D encoder's stage-3/4 features and the mask targets (~170 GB, one process per GPU in GPUS);
# 2. trains the head on train (1 GPU), selects the epoch and the post-processing on dev; 3. predicts the mask caches
# of dev and valid (PRED_FINE_MASKS) and scores them (ANATOMY/metrics_{dev,valid}.json).
# Usage: GPUS="0 1" bash scripts/09_train_anatomy_head.sh. Recorded: features ~45 min (2 GPU), training ~1.2 h, prediction ~10 min per split.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
read -r -a GPUS <<< "${GPUS:-0}"
path() { "$PYTHON" -c "from src.common import paths; print(paths.$1)"; }
FEATURES=$(path ANATOMY_FEATURES); ANATOMY=$(path ANATOMY)

for split in train dev valid; do
  if [[ -f "$FEATURES/$split/complete" ]]; then echo "skip features $split: $FEATURES/$split/complete exists"; continue; fi
  [[ -f "$FEATURES/$split/names.txt" ]] || "$PYTHON" -m src.edm.anatomy.precompute --split "$split" --init-only
  pids=()
  for shard in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" "$PYTHON" -m src.edm.anatomy.precompute --split "$split" \
      --shard "$shard" --shards "${#GPUS[@]}" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  touch "$FEATURES/$split/complete"
done

if [[ -f "$ANATOMY/metrics.json" ]]; then
  echo "skip training: $ANATOMY/metrics.json exists"
else
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -m src.edm.anatomy.train --epochs 30 --patience 6 --batch 16 --seed 42
fi
for split in dev valid; do
  if [[ -f "$ANATOMY/metrics_$split.json" ]]; then echo "skip masks $split: $ANATOMY/metrics_$split.json exists"; continue; fi
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -m src.edm.anatomy.predict --split "$split" --evaluate
done
