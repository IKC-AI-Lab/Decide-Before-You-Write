#!/usr/bin/env bash
# Stage 04 (data): the 210-row anatomy reliability inventory (RadGenome only; CTRG copies it in stage 05).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python}
DATASET=$($PYTHON -c "from src.common import paths; print(paths.DATASET)")
if [ "$DATASET" = ctrg ]; then echo "CTRG: the RadGenome inventory is copied by stage 05"; exit 0; fi
# 210-row reliability inventory; core+expanded rows (195) are the region channels.
INV=$($PYTHON -c "from src.common import paths; print(paths.ANATOMY_INVENTORY)")
if [ -s "$INV" ]; then echo "skip: $INV exists"; exit 0; fi
$PYTHON -m src.common.data.anatomy_inventory --config configs/anatomy_inventory.yaml
