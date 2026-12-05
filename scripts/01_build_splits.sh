#!/usr/bin/env bash
# Stage 01 (data): train / dev / valid splits (5% of train patients -> dev, seed 42); CTRG: the RadGenome-shaped view first.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python}
DATASET=$($PYTHON -c "from src.common import paths; print(paths.DATASET)")
if [ "$DATASET" = ctrg ]; then   # CTRG: build the RadGenome-shaped view (split, reports, labels) first
  DATA=$($PYTHON -c "from src.common import paths; print(paths.data_root())")
  [ -s "$DATA/manifest.json" ] || $PYTHON -m src.common.data.ctrg prepare
  # region-combined training/dev targets, segmented by the LLM as Reg2RG did (needs CTERG_LLM_BASE_URL/_API_KEY/_MODEL)
  [ -s "$DATA/segmentation.json" ] || $PYTHON -m src.common.data.ctrg segment --reasoning-effort none
fi
# Eligible = whole-report row AND preprocessed CT; 5% of train patients -> dev (seed 42).
# Also writes train_calibration_validation_1200.txt (calibrator held-out check).
SPLITS=$($PYTHON -c "from src.common import paths; print(paths.SPLITS)")
if [ -s "$SPLITS/valid_volumes.txt" ] && [ -s "$SPLITS/train_calibration_validation_1200.txt" ]; then
  echo "skip: splits exist in $SPLITS"; exit 0
fi
$PYTHON -m src.common.data.splits --seed 42   # dev share: dev_ratio of the dataset in configs/experiment.yaml
