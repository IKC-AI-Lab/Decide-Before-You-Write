#!/usr/bin/env bash
# Stage 17 (evaluation): test-split scores of the reported system (stage 15) and the baselines (stage 16), CPU only
# -> RESULTS/final/
#   cmp_<a>_vs_<b>/     paired lexical + CE (src.common.evaluation.compare_decodes; patient bootstrap per writer seed):
#                       final system vs Reg2RG / DiffVP / M3D, each baseline + ECC vs itself (ECC on other generators),
#                       final system vs the matched template+edit and retrieval+ECC arms, the consensus edit's
#                       contribution (final vs its pre-edit report), Reg2RG + completion vs Reg2RG, the gate vs final
#   safety.json         false stated / false denied findings per report, CE micro precision / recall
#   calibration.json    ECE and Brier of the CT-only decisions and refined records
#   gate_curve.json     decision-level precision-recall curve of the gate threshold
#   swap_eval/seed<S>/  dev evidence-swap test (does the writer read the evidence?)
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=
SEEDS=(42 7 123)
read -r DATASET WORK WRITER RESULTS EVIDENCE REFINED < <("$PYTHON" -c \
  "from src.common import paths as p; print(p.DATASET, p.WORK_ROOT, p.WRITER, p.RESULTS, p.CT_EVIDENCE, p.CT_REFINED)")
D=$WRITER/decodes; O=$RESULTS/final; mkdir -p "$O"
have() { [[ -f "$D/${1//\{S\}/42}/generations.json" ]]; }
compare() {  # name, reference decode, candidate decode ({S} = writer seed; a name without {S} is used for every seed)
  local name=$1 args=() s
  [[ -e $O/cmp_$name ]] && return
  have "$2" && have "$3" || { echo "skip cmp_$name: missing decodes"; return; }
  for s in "${SEEDS[@]}"; do args+=(--reference "$s=$D/${2//\{S\}/$s}/generations.json" --candidate "$s=$D/${3//\{S\}/$s}/generations.json"); done
  "$PYTHON" -m src.common.evaluation.compare_decodes --split valid "${args[@]}" --out "$O/cmp_$name" --cache-root "$O/eval_cache"
}
F='final_seed{S}_valid'
compare final_vs_reg2rg reg2rg_valid "$F"
compare reg2rg_ecc_vs_reg2rg reg2rg_valid reg2rg_ecc_valid
compare reg2rg_completed_vs_reg2rg reg2rg_valid reg2rg_completed_valid
compare final_vs_template_edit base_template_edit_valid "$F"
compare final_vs_retrieval_ecc base_retrieval_edit_valid "$F"
compare final_vs_preedit 'final_override_seed{S}_valid' "$F"
compare gated_vs_final "$F" 'gated_seed{S}_valid'
systems=(reg2rg=$D/reg2rg_valid reg2rg_ecc=$D/reg2rg_ecc_valid template_edit=$D/base_template_edit_valid
         retrieval_ecc=$D/base_retrieval_edit_valid)
if [[ $DATASET == radgenome ]]; then
  compare final_vs_diffvp diffvp_valid "$F"
  compare diffvp_ecc_vs_diffvp diffvp_valid diffvp_ecc_valid
  systems+=(diffvp=$D/diffvp_valid diffvp_ecc=$D/diffvp_ecc_valid)
  if have m3d_valid; then
    compare final_vs_m3d m3d_valid "$F"
    compare m3d_ecc_vs_m3d m3d_valid m3d_ecc_valid
    systems+=(m3d=$D/m3d_valid m3d_ecc=$D/m3d_ecc_valid)
  fi
fi
for s in "${SEEDS[@]}"; do
  systems+=(final_seed$s=$D/final_seed${s}_valid)
  have "gated_seed${s}_valid" && systems+=(gated_seed$s=$D/gated_seed${s}_valid)
done
[[ -e $O/safety.json ]] || "$PYTHON" -m src.common.evaluation.safety --split valid --out "$O/safety.json" "${systems[@]}"

[[ -e $O/calibration.json ]] || "$PYTHON" -m src.common.evaluation.ece --split valid --out "$O/calibration.json" \
  decisions="$EVIDENCE" refined="$REFINED"
if [[ ! -e $O/gate_curve.json && -f $WORK/gate/selection.json ]]; then
  read -r SOURCE TAU < <("$PYTHON" -c "import json,sys; c=json.load(open(sys.argv[1]))['choice']; print(*(c and (c['source'], c['tau']) or ('none', 0)))" "$WORK/gate/selection.json")
  ROOT=$([[ $SOURCE == decisions ]] && echo "$EVIDENCE" || echo "$REFINED")
  [[ $SOURCE == none ]] || "$PYTHON" -m src.common.evaluation.gate_curve --refined "$ROOT" --split valid --out "$O/gate_curve.json" --mark "$TAU"
fi

for s in "${SEEDS[@]}"; do
  out=$RESULTS/swap_eval/seed$s
  [[ -n $(ls "$out"/swap_eval*.json 2>/dev/null) ]] || "$PYTHON" -m src.common.evaluation.swap_eval \
    --matched "$D/seed${s}_dev/generations.json" --swapped "$D/seed${s}_dev_swapev/generations.json" --out "$out"
done
