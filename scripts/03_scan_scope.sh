#!/usr/bin/env bash
# Stage 03 (data): candidate list and train mask-quality scan (RadGenome only; CPU, resumable, hours).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python}
DATASET=$($PYTHON -c "from src.common import paths; print(paths.DATASET)")
if [ "$DATASET" = ctrg ]; then echo "skip: CTRG has no reference masks to scan (stage 05 predicts them)"; exit 0; fi
# Candidate list + train mask-quality scan (CPU, ~25k volumes x 210 masks; resumable, hours).
WORKERS=${WORKERS:-32}
$PYTHON -m src.common.data.scope candidates
$PYTHON -m src.common.data.scope scan --workers "$WORKERS"
$PYTHON -m src.common.data.scope summarize
