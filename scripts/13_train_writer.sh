#!/usr/bin/env bash
# Stage 13 (ECW): fit the casing table and the ECC phrase bank on the TRAIN reports (RECASE_TABLE, PHRASE_BANK; CPU,
# seconds), retrieve the exemplar of every training volume (leave-one-out over the training bank), then train the
# BioGPT writer (arm `evidence`: prefix = EDM evidence, no image tokens) for seeds 42 / 7 / 123 (WRITER/seed<S>/model.pt)
# with the dev-chosen recipe (src.ecw.recipe): pretrained weights at lr 5e-5, new weights at the grid value with the
# lowest dev loss (seed 42); 10 alignment epochs training only the new weights, then the dataset's joint epochs,
# best joint epoch on the dev loss; WRITER/recipe/final/.
# Effective batch 32. The dev and valid exemplars are retrieved here too (the dev loss reads the dev ones).
# Needs REFINED/train, FEATURES/train, SPLITS, the train region report and the microsoft/biogpt weights (stage 00).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
NPROC="${NPROC:-2}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
path() { "$PYTHON" -c "from src.common import paths; print(paths.$1)"; }
TABLE=$(path RECASE_TABLE); BANK=$(path PHRASE_BANK); WRITER=$(path WRITER)

[[ -f "$TABLE" ]] || "$PYTHON" -m src.ecw.recase
[[ -f "$BANK" ]] || "$PYTHON" -m src.ecc.phrases
for split in train dev valid; do
  [[ -f "$WRITER/exemplars/$split.json" ]] || "$PYTHON" -m src.ecw.retrieval --split "$split"
done
TORCHRUN="$TORCHRUN" NPROC="$NPROC" "$PYTHON" -m src.ecw.recipe train --cell "$WRITER/recipe/final" \
  --output "$WRITER/seed{seed}/model.pt"
