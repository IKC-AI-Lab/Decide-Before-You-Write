#!/usr/bin/env bash
# Stage 11 (EDM): calibrate the anatomy-readout global logits on dev (CALIBRATOR), export the evidence records E and decisions z.
#   EVIDENCE/{train,dev,valid}  from the reference masks; train fits the thresholds and region calibrators on dev (DECISIONS),
#                               dev and valid reuse them; train is the writer's training input
#   CT_EVIDENCE/{dev,valid}     from the masks predicted by the anatomy head (stage 09), same calibrator and decisions:
#                               the CT-only evidence every reported dev / test number reads
# One GPU, ~1 h in total. Reads READOUT_CKPT, masks, targets, inventory, splits.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
path() { "$PYTHON" -c "from src.common import paths; print(paths.$1)"; }
CALIBRATOR=$(path CALIBRATOR); EVIDENCE=$(path EVIDENCE); CT_EVIDENCE=$(path CT_EVIDENCE); MASKS=$(path PRED_FINE_MASKS)
EXPORT=(--min-support 50 --min-negative-rate 0.10 --min-negative-volumes 20 --batch 16 --workers 8)

[[ -f "$CALIBRATOR" ]] && echo "skip calibration: $CALIBRATOR exists" || "$PYTHON" -m src.edm.calibration
for split in train dev valid; do
  if [[ -f "$EVIDENCE/$split/manifest.json" ]]; then echo "skip $split: $EVIDENCE/$split/manifest.json exists"; continue; fi
  "$PYTHON" -m src.edm.export_evidence --split "$split" "${EXPORT[@]}"
done
for split in dev valid; do
  if [[ -f "$CT_EVIDENCE/$split/manifest.json" ]]; then echo "skip CT-only $split: exists"; continue; fi
  "$PYTHON" -m src.edm.export_evidence --split "$split" --mask-root "$MASKS" --output-root "$CT_EVIDENCE/$split" \
    --run-id "evidence_ct_only_$split" "${EXPORT[@]}"
done
