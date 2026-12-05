#!/usr/bin/env bash
# Stage 05 (data): fine (24x24x12) and coarse (12x12x6) anatomy mask caches; CTRG: masks predicted by the RadGenome anatomy head.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python}
DATASET=$($PYTHON -c "from src.common import paths; print(paths.DATASET)")
if [ "$DATASET" = ctrg ]; then   # CTRG has no anatomy masks: predicted from the CT by the RadGenome-trained EDM anatomy head
  $PYTHON -m src.common.data.ctrg masks --batch 8; exit 0
fi
# Fine (24x24x12, 195+15 channels): GPU pooling, SHARDS processes round-robin over visible GPUs.
# Coarse (12x12x6, 10 regions): CPU. Both skip existing files.
SHARDS=${SHARDS:-24}
WORKERS=${WORKERS:-24}
$PYTHON -m src.common.data.masks fine --num-shards "$SHARDS" --class-batch 2
$PYTHON -m src.common.data.masks coarse --workers "$WORKERS"
