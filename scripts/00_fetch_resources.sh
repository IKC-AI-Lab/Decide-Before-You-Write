#!/usr/bin/env bash
# Stage 00 (data): download the third-party resources into $CTERG_RESOURCES (default ./resources) and the HF cache. sha256-checked, safe to rerun.
#   Reg2RG released predictions + reference text, DiffVP released RadGenome predictions, Reg2RG CE classifier weights, BioGPT, RadBERT base,
#   M3D-LaMed-Phi-3-4B (zero-shot baseline, stage 16), nltk data, HF `evaluate` metric scripts.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

RES=$("$PYTHON" -c "from src.common import paths; print(paths.RESOURCES)")
mkdir -p "$RES"

fetch() {  # fetch URL DEST SHA256
  local url=$1 dest=$2 sha=$3
  if [[ -f "$dest" ]] && [[ "$(sha256sum "$dest" | cut -d' ' -f1)" == "$sha" ]]; then
    echo "skip $(basename "$dest"): sha256 ok"
    return
  fi
  curl -fL --retry 3 -C - -o "$dest.part" "$url"
  local got
  got=$(sha256sum "$dest.part" | cut -d' ' -f1)
  if [[ "$got" != "$sha" ]]; then
    echo "sha256 mismatch for $url: got $got, expected $sha" >&2
    rm -f "$dest.part"
    exit 1
  fi
  mv "$dest.part" "$dest"
  echo "fetched $(basename "$dest")"
}

# Reference text (GT_combined_report) of every valid lexical score, and Reg2RG's own outputs.
fetch https://raw.githubusercontent.com/zhi-xuan-chen/Reg2RG/main/results/Reg2RG_radgenome/label_inferred.csv \
  "$RES/reg2rg_label_inferred.csv" 887638c64cfbf10296a742bc6405f2e9a90ee2d03f19c9e3e559193299ec1599

# The same for CTRG-Chest-548K: Reg2RG's 361 test volumes, their region-combined reference text and Reg2RG's outputs
# (the file its published CTRG scores are computed from).
fetch https://raw.githubusercontent.com/zhi-xuan-chen/Reg2RG/main/results/Reg2RG_ctrg/ctrg_combined_reports_rm_region_text.csv \
  "$RES/reg2rg_ctrg_combined_reports_rm_region_text.csv" 3524613342dd9e75ed056aa1395d79d0f5dab28bba14ca23887f7ed139007b74

# DiffVP's released RadGenome valid predictions (re-trained checkpoint), a baseline of stage 16.
fetch https://raw.githubusercontent.com/ArielTYH/DiffVP/19b5231cf363aac0e47d722cb410fced851048e4/results/radgenome/diffvp_valid_results.csv \
  "$RES/diffvp_radgenome_valid_results.csv" 810d6c36e9f63e860682b5693b162b9d5c1ab0f8f93dfde87ceb6a514f95b5d8

# CE classifier head of the compared papers (~500 MB).
fetch https://huggingface.co/Trusure/Reg2RG/resolve/main/RadBertClassifier.pth \
  "$RES/RadBertClassifier.pth" 3ce74736ea6900313c8ecb2e3d287c13186420ccc9c0b14e6978ffa2b38bc249

# HF snapshots (into the HF cache; honours HF_HOME): the writer's BioGPT and the CE classifier's RadBERT base at its pinned revision.
"$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
from src.common.metrics.radbert_ce import HF_REPO, HF_REVISION, sha256_file
from pathlib import Path
from src.ecw.model import BIOGPT_REVISION

biogpt = Path(snapshot_download("microsoft/biogpt", revision=BIOGPT_REVISION))
sha = sha256_file(biogpt / "pytorch_model.bin")
expected = "11b9d608003652a84595aecee376d5c09156779228639b0ecb147cafb43cd409"
if sha != expected:
    raise SystemExit(f"microsoft/biogpt pytorch_model.bin sha256 {sha} != {expected}")
print("microsoft/biogpt", biogpt.name)
print(HF_REPO, Path(snapshot_download(HF_REPO, revision=HF_REVISION)).name)
from src.common import paths
from src.common.baselines.m3d import MODEL_DIR, MODEL_ID
print(MODEL_ID, snapshot_download(MODEL_ID, local_dir=MODEL_DIR))
PY

# nltk data and the pinned HF `evaluate` bleu/meteor/rouge scripts (hash-checked) for the lexical metrics.
"$PYTHON" -m src.common.metrics.environment fetch
