#!/usr/bin/env bash
# Stage 06 (data): region-by-finding targets from the presence VQA tables (CPU, minutes).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python}
# v1 (fine nodes only) region-by-finding targets from the presence VQA tables; CPU, minutes.
OUT=$($PYTHON -c "from src.common import paths; print(paths.REGION_TARGETS)")
if [ -s "$OUT/manifest.json" ]; then echo "skip: $OUT exists"; exit 0; fi
$PYTHON -m src.common.data.region_targets
