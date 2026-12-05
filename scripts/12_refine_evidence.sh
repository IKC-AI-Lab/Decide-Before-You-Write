#!/usr/bin/env bash
# Stage 12 (EDM): image-refined evidence readout, fitted on train (REFINER, REFINED/train), applied to the reference-mask
# evidence of dev / valid (REFINED) and to the CT-only evidence (CT_REFINED, what the writer and ECC read); then the
# report-mined findings (src.edm.evidence.aux: LLM mining of the train/dev reports, needs CTERG_LLM_*; cross-fitted
# classifier on the 3D-encoder features -> AUX_EVIDENCE). CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
path() { "$PYTHON" -c "from src.common import paths; print(paths.$1)"; }
REFINER=$(path REFINER); REFINED=$(path REFINED); CT_EVIDENCE=$(path CT_EVIDENCE); CT_REFINED=$(path CT_REFINED)

if [[ -f "$REFINER" && -f "$REFINED/train/manifest.json" ]]; then
  echo "skip fit: $REFINER exists"
else
  "$PYTHON" -m src.edm.evidence.refine fit --run-id evidence_refine --fold-seed 20260905
fi
for split in valid dev; do
  [[ -f "$REFINED/$split/manifest.json" ]] || "$PYTHON" -m src.edm.evidence.refine apply --split "$split" --run-id evidence_refine
  [[ -f "$CT_REFINED/$split/manifest.json" ]] || "$PYTHON" -m src.edm.evidence.refine apply --split "$split" \
    --records "$CT_EVIDENCE/$split" --output "$CT_REFINED/$split" --run-id evidence_refine
done

AUX=$(path AUX_EVIDENCE)
MINED=$("$PYTHON" -c "from src.edm.evidence import aux; print(aux.mined_path())")
[[ -s "$MINED" ]] || "$PYTHON" -m src.edm.evidence.aux mine
[[ -f "$AUX/manifest.json" ]] || "$PYTHON" -m src.edm.evidence.aux fit
