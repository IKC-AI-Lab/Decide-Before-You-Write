#!/usr/bin/env bash
# Run the stages in order for the dataset the config selects (configs/experiment.yaml, or CTERG_CONFIG=<file>).
#   bash scripts/run_all.sh [FIRST] [LAST]      # stage numbers, default 00 21; each log -> <work_root>/logs/<stage>.log
# Every stage skips what it already finished, so a stopped run resumes by running the same command again.
# GPUs: CUDA_VISIBLE_DEVICES / NPROC (torchrun stages), GPUS (stage 09), METRIC_GPU (stage 18), M3D_GPU (stage 16).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python}
FIRST=${1:-00}; LAST=${2:-21}
read -r DATASET WORK < <("$PYTHON" -c "from src.common import paths; print(paths.DATASET, paths.WORK_ROOT)")
LOGS="$WORK/logs"; mkdir -p "$LOGS"
echo "dataset=$DATASET work_root=$WORK stages $FIRST..$LAST (config: $("$PYTHON" -c "from src.common import paths; print(paths.CONFIG_FILE)"))"
for script in scripts/[0-9][0-9]_*.sh; do
  stage=$(basename "$script" .sh); number=${stage%%_*}
  [[ 10#$number -lt 10#$FIRST || 10#$number -gt 10#$LAST ]] && continue
  echo "$(date '+%F %T') start $stage" | tee -a "$LOGS/run_all.log"
  bash "$script" 2>&1 | tee "$LOGS/$stage.log"
  echo "$(date '+%F %T') done  $stage" | tee -a "$LOGS/run_all.log"
done
