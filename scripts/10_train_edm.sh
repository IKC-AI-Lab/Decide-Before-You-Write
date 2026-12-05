#!/usr/bin/env bash
# Stage 10 (EDM decision readout): the region-token encoder (3D encoder + 10 coarse-region tokens, initialised from the
# 3D encoder; recorded 2 GPUs, per-GPU batch 8, ~13 h), then the anatomy readout (per-anatomy region readout on the
# frozen region-token encoder; ONE GPU, ~7 h). Writes REGION_ENCODER_CKPT and READOUT_CKPT.
# Reads the volume cache, coarse and fine masks, region targets, anatomy inventory. Select GPUs with CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
path() { "$PYTHON" -c "from src.common import paths; print(paths.$1)"; }

RE=$(path REGION_ENCODER_CKPT)
if [[ -f "$(dirname "$RE")/metrics.json" ]]; then
  echo "skip region-token encoder: $(dirname "$RE")/metrics.json exists"
else
  "$TORCHRUN" --standalone --nproc_per_node="${NPROC:-2}" -m src.edm.train_region_encoder \
    --batch "${BATCH_REGION_ENCODER:-$((16 / ${NPROC:-2}))}" --evaluation-batch 16 --lr 0.00001 --region-lr 0.0001 --max-train 22931 \
    --epochs 30 --patience 6 --seed 42
fi

RO=$(path READOUT_CKPT)
if [[ -f "$(dirname "$RO")/metrics.json" ]]; then
  echo "skip anatomy readout: $(dirname "$RO")/metrics.json exists"
else
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" -m src.edm.train_anatomy_readout \
    --batch 8 --evaluation-batch 16 --region-lr 0.0003 --cell-weight 2.0 --auxiliary-weight 0.5 \
    --counterfactual-weight 1.0 --margin 0.05 --epochs 30 --max-train 22931 --patience 5 --seed 42 \
    --encoder-stage 3 --top-k 4 --fusion-logit-init -1.0 --selection-window 3
fi
