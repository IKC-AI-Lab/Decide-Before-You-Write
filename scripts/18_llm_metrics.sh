#!/usr/bin/env bash
# Stage 18 (evaluation): LLM-based report metrics on the test split and the multiplicity-corrected contrasts (GPU)
# -> RESULTS/final/
#   green/green_<system>.json      GREEN (StanfordAIMI/GREEN-RadLlama2-7b; the package's prompt, template and parser;
#                                  vLLM greedy, ~42 GB GPU memory); environments from src/common/metrics/green/setup.sh
#   green_<b>_vs_<a>.json          paired GREEN differences and clinically significant errors per report
#   green_types.json               clinically significant errors by GREEN category
#   ratescore/                     RaTEScore per report (src/common/metrics/text_metrics/setup.sh) and paired deltas
#   holm.json, SUMMARY.md          pre-specified contrasts, two-level bootstrap + Holm; one summary table
# GREEN_ENV / TEXT_METRICS_ENV: the environment folders; GPU: METRIC_GPU (default 0).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
SEEDS=(42 7 123); GPU=${METRIC_GPU:-0}
: "${GREEN_ENV:?set GREEN_ENV (src/common/metrics/green/setup.sh)}"
TM=${TEXT_METRICS_ENV:-resources/text_metrics}
read -r DATASET WRITER RESULTS < <("$PYTHON" -c "from src.common import paths as p; print(p.DATASET, p.WRITER, p.RESULTS)")
D=$WRITER/decodes; O=$RESULTS/final; mkdir -p "$O"
have() { [[ -f "$D/$1/generations.json" ]]; }

systems=(reg2rg=$D/reg2rg_valid reg2rg_ecc=$D/reg2rg_ecc_valid template_edit=$D/base_template_edit_valid
         retrieval_ecc=$D/base_retrieval_edit_valid)
[[ $DATASET == radgenome ]] && systems+=(diffvp=$D/diffvp_valid diffvp_ecc=$D/diffvp_ecc_valid)
have m3d_valid && systems+=(m3d=$D/m3d_valid m3d_ecc=$D/m3d_ecc_valid)
GATED=0; have gated_seed42_valid && GATED=1
for s in "${SEEDS[@]}"; do
  systems+=(final_seed$s=$D/final_seed${s}_valid)
  [[ $GATED == 1 ]] && systems+=(gated_seed$s=$D/gated_seed${s}_valid)
done

# GREEN: texts (project env) -> prompts and parsing (venv_green) -> generation (venv_vllm)
G=$O/green; W=$G/work; mkdir -p "$W"
names=(); specs=()
for spec in "${systems[@]}"; do n=${spec%%=*}; [[ -e $G/green_$n.json ]] || { names+=("$n"); specs+=("$spec"); }; done
if [[ ${#names[@]} -gt 0 ]]; then
  genv=(HF_HOME="$GREEN_ENV/model_cache/green" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
        VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.85}")   # the GREEN environments only
  texts=$W/texts_$(printf '%s\n' "${names[@]}" | md5sum | cut -c1-8).json
  [[ -e $texts ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.metrics.texts "$texts" "${specs[@]}"
  GV=src/common/metrics/green/green_vllm.py
  env "${genv[@]}" CUDA_VISIBLE_DEVICES= "$GREEN_ENV/venv_green/bin/python" $GV prep "$texts" "$W" "${names[@]}"
  env "${genv[@]}" CUDA_VISIBLE_DEVICES=$GPU PATH=$GREEN_ENV/venv_vllm/bin:$PATH "$GREEN_ENV/venv_vllm/bin/python" $GV gen "$W" "${names[@]}"
  env "${genv[@]}" CUDA_VISIBLE_DEVICES= "$GREEN_ENV/venv_green/bin/python" $GV parse "$texts" "$W" "$G" "${names[@]}"
fi

seeds() { local f="" s; for s in "${SEEDS[@]}"; do f+=${f:+,}$G/green_$1_seed$s.json; done; echo "$f"; }
delta() {  # name a b
  [[ -f $O/green_$1.json ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.green_delta --out "$O/green_$1.json" --a "$2" --b "$3"
}
F=$(seeds final)
delta final_vs_reg2rg "$G/green_reg2rg.json" "$F"
delta final_vs_template_edit "$G/green_template_edit.json" "$F"
delta final_vs_retrieval_ecc "$G/green_retrieval_ecc.json" "$F"
delta reg2rg_ecc_vs_reg2rg "$G/green_reg2rg.json" "$G/green_reg2rg_ecc.json"
[[ $DATASET == radgenome ]] && delta final_vs_diffvp "$G/green_diffvp.json" "$F"
have m3d_valid && delta final_vs_m3d "$G/green_m3d.json" "$F"
[[ $GATED == 1 ]] && delta gated_vs_final "$F" "$(seeds gated)"
types=(final=$F reg2rg=$G/green_reg2rg.json reg2rg_ecc=$G/green_reg2rg_ecc.json template_edit=$G/green_template_edit.json)
[[ -f $O/green_types.json ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.green_types --out "$O/green_types.json" "${types[@]}"

# RaTEScore: the final system against the matched template+edit arm and Reg2RG
R=$O/ratescore; mkdir -p "$R"
rs=(template_edit=$D/base_template_edit_valid reg2rg=$D/reg2rg_valid)
for s in "${SEEDS[@]}"; do rs+=(final_seed$s=$D/final_seed${s}_valid); done
[[ -f $R/texts.json ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.metrics.texts "$R/texts.json" "${rs[@]}"
[[ -f $R/scores_ratescore.json ]] || CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$TM/model_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$TM/venv_ratescore/bin/python" src/common/metrics/text_metrics/score.py "$R" ratescore
for ref in template_edit reg2rg; do
  [[ -f $R/ratescore_final_vs_$ref.json ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.ratescore_pair "$R" "$ref" final
done

# pre-specified contrasts (lexical, CE and GREEN), two-level bootstrap + Holm, and the summary table
[[ -e $O/holm.json ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" - "$O" "$D" "$DATASET" "$GATED" <<'PY'
import json, sys
from pathlib import Path
out, d, ds, gated = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
seeds = ("42", "7", "123")
per_seed = lambda n: {s: f"{d}/{n}_seed{s}_valid" for s in seeds}
one = lambda n: {"42": f"{d}/{n}"}
final = per_seed("final")
contrasts = {"final-reg2rg": {"a": final, "b": one("reg2rg_valid")},
             "reg2rg_ecc-reg2rg": {"a": one("reg2rg_ecc_valid"), "b": one("reg2rg_valid")},
             "final-template_edit": {"a": final, "b": one("base_template_edit_valid")},
             "final-retrieval_ecc": {"a": final, "b": one("base_retrieval_edit_valid")}}
if gated:
    contrasts["gated-final"] = {"a": per_seed("gated"), "b": final}
if ds == "radgenome":
    contrasts |= {"final-diffvp": {"a": final, "b": one("diffvp_valid")},
                  "diffvp_ecc-diffvp": {"a": one("diffvp_ecc_valid"), "b": one("diffvp_valid")}}
g = out / "green"
gf = lambda n: str(g / f"green_{n}.json")
green = {"final-reg2rg": {"a": {s: gf(f"final_seed{s}") for s in seeds}, "b": {"42": gf("reg2rg")}},
         "final-template_edit": {"a": {s: gf(f"final_seed{s}") for s in seeds}, "b": {"42": gf("template_edit")}}}
if gated:
    green["gated-final"] = {"a": {s: gf(f"gated_seed{s}") for s in seeds}, "b": {s: gf(f"final_seed{s}") for s in seeds}}
(out / "holm_spec.json").write_text(json.dumps({"contrasts": contrasts, "green": green}, indent=1) + "\n")
PY
[[ -e $O/holm.json ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.holm --spec "$O/holm_spec.json" --out "$O/holm.json"
CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.summary --root "$O"
