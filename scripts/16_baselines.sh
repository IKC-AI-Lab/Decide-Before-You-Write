#!/usr/bin/env bash
# Stage 16 (evaluation): baselines as decodes of this work root, alone and with the same ECC (CPU, except M3D)
#   reg2rg_valid, reg2rg_ecc_valid          Reg2RG's released predictions (both datasets)
#   diffvp_valid, diffvp_ecc_valid          DiffVP's released predictions (RadGenome)
#   m3d_valid, m3d_ecc_valid                M3D-LaMed-Phi-3-4B zero-shot (RadGenome; GPU, own environment M3D_PYTHON)
#   base_template_edit_valid                matched template arm: no writer, ECC completion of the decisions + the same edit
#   base_retrieval_edit_valid               matched retrieval arm: nearest training report, filtered and completed + the same edit
# <name>_ecc: ECC completion with CT_REFINED, then the consensus edit with the CT_EVIDENCE decisions (as published); the
# generator's own text is the draft and no setting is re-tuned for it. The matched arms read the same decision roots as the final system.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
read -r DATASET WORK WRITER EVIDENCE DIFFVP < <("$PYTHON" -c \
  "from src.common import paths as p; print(p.DATASET, p.WORK_ROOT, p.WRITER, p.CT_EVIDENCE, p.DIFFVP_RADGENOME)")
D=$WRITER/decodes
ecc() {  # name: <name>_completed_valid -> <name>_ecc_valid
  [[ -f "$D/$1_ecc_valid/generations.json" ]] || "$PYTHON" -m src.ecc.consensus apply \
    --decode "$1_completed_valid" --name "$1_ecc_valid" --decisions "$EVIDENCE/valid"
}
external() {  # name, source args
  local name=$1; shift
  [[ -f "$D/${name}_completed_valid/generations.json" ]] || "$PYTHON" -m src.common.baselines.external --name "$name" "$@"
  ecc "$name"
}
external reg2rg --reg2rg
if [[ $DATASET == radgenome ]]; then
  external diffvp --csv "$DIFFVP"
  if [[ -n ${M3D_PYTHON:-} ]]; then
    [[ -f "$D/m3d_valid/generations.json" ]] || CUDA_VISIBLE_DEVICES="${M3D_GPU:-0}" "$M3D_PYTHON" -m src.common.baselines.m3d --split valid
    external m3d
  else
    echo "skip M3D: set M3D_PYTHON (an environment from src/common/baselines/m3d_requirements.txt)"
  fi
fi
for kind in template retrieval; do
  [[ -f "$D/base_${kind}_valid/generations.json" ]] || "$PYTHON" -m src.common.baselines.matched --kind "$kind" --splits valid --prefix base
  [[ -f "$D/base_${kind}_edit_valid/generations.json" ]] || "$PYTHON" -m src.ecc.consensus apply \
    --decode "base_${kind}_valid" --name "base_${kind}_edit_valid" --decisions "$EVIDENCE/valid" --no-numbers
done
