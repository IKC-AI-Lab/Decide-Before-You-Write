#!/usr/bin/env bash
# Stage 07 (EDM encoder): train the 3D encoder from scratch (recorded: 2 GPUs, per-GPU batch 8, bf16, ~53 h). Writes ENCODER_CKPT (best.pt).
# Reads the volume cache, splits and CT-RATE labels. Select GPUs with CUDA_VISIBLE_DEVICES; NPROC must match.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

CKPT=$("$PYTHON" -c "from src.common import paths; print(paths.ENCODER_CKPT)")
if [[ -f "$(dirname "$CKPT")/metrics.json" ]]; then
  echo "skip: $(dirname "$CKPT")/metrics.json exists"
  exit 0
fi
INIT=()   # CTRG: start from the RadGenome-trained 3D encoder (config `pretrained`), as the CTRG papers start from pretrained ones
INIT_CKPT=$("$PYTHON" -c "from src.common import paths; print(paths._resolve(paths.dataset_setting('pretrained', 'work')) / 'encoder' / 'best.pt' if paths.DATASET == 'ctrg' else '')")
[[ -n "$INIT_CKPT" ]] && INIT=(--init "$INIT_CKPT")
"$TORCHRUN" --standalone --nproc_per_node="${NPROC:-2}" -m src.edm.encoder.train_encoder \
  --batch "${BATCH_ENCODER:-$((16 / ${NPROC:-2}))}" --lr 0.0001 --max-train 22931 --epochs 30 --patience 6 --seed 42 ${INIT[@]+"${INIT[@]}"}
