#!/usr/bin/env bash
# Stage 08 (EDM encoder): frozen 3D-encoder stage-4 features (864x512 fp16 per volume) for train, dev and valid; one GPU, ~1 h.
# Reads ENCODER_CKPT and the volume cache; writes FEATURES/<split>/<volume>.nii.gz.pt + manifest.json.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

FEATURES=$("$PYTHON" -c "from src.common import paths; print(paths.FEATURES)")
for split in train dev valid; do
  if [[ -f "$FEATURES/$split/manifest.json" ]]; then
    echo "skip $split: $FEATURES/$split/manifest.json exists"
  else
    "$PYTHON" -m src.edm.encoder.extract_features --split "$split" --batch 8
  fi
done
