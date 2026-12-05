#!/usr/bin/env bash
# Stage 02 (data): 192x192x96 float16 volume cache (~163 GB, ~12 min with 24 workers); existing volumes are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python}
# 192x192x96 float16 cache, ~163 GB, ~12 min with 24 workers. Existing files are skipped per volume.
WORKERS=${WORKERS:-24}
$PYTHON -m src.common.data.volume_cache --workers "$WORKERS"
