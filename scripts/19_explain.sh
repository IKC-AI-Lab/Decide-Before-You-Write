#!/usr/bin/env bash
# Stage 19 (GEM): the explanation layer, applied after scoring (changes no reported number).
#   1. EXPLANATIONS/final_seed42_{dev,valid}/   sentence labels against the model's own evidence (src.gem.run)
#   2. RESULTS/final/gem_flags/                  claim risk flags: threshold chosen on dev (seed 42), applied once to test
#   3. example/<volume>/                         seven example CTs through the one-CT pipeline (src.common.infer --rag),
#                                                timed as a running system: selected by GEM support labels, run with
#                                                the local Qwen3.8-27B at each thinking level and with Claude Opus 5.5
#   4. example/llm_comparison.csv                speed and quality of the GEM report per LLM run (rule checks, blind ratings)
# Needs CTERG_DATA_ROOT (the CTs), CTERG_LLM_BASE_URL / CTERG_LLM_API_KEY (local LLM server), the `claude` CLI for the
# Claude run and the `codex` CLI for the verdict judge. EXAMPLES=0 skips steps 3-4.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
read -r WORK WRITER RESULTS EXPLANATIONS EVIDENCE < <("$PYTHON" -c \
  "from src.common import paths as p; print(p.WORK_ROOT, p.WRITER, p.RESULTS, p.EXPLANATIONS, p.CT_EVIDENCE)")
D=$WRITER/decodes

# 1-2. GEM on the final system and the risk flags
for split in dev valid; do
  [[ -f "$EXPLANATIONS/final_seed42_$split/summary.json" ]] || "$PYTHON" -m src.gem.run --decode "final_seed42_$split"
done
F=$RESULTS/final/gem_flags; mkdir -p "$F"
[[ -f $F/dev.json ]] || "$PYTHON" -m src.gem.flags score --split dev --decode "$D/final_seed42_dev" --records "$EVIDENCE" --out "$F/dev.json"
[[ -f $F/threshold.json ]] || "$PYTHON" -m src.gem.flags choose --dev "$F/dev.json" --out "$F/threshold.json"
[[ -f $F/valid.json ]] || "$PYTHON" -m src.gem.flags score --split valid --decode "$D/final_seed42_valid" --records "$EVIDENCE" --out "$F/valid.json"
[[ -f $F/result_valid.json ]] || "$PYTHON" -m src.gem.flags apply --theta "$F/threshold.json" --scored "$F/valid.json" --out "$F/result_valid.json"
[[ ${EXAMPLES:-1} == 1 ]] || exit 0

# 3. examples: selection (batch GEM, then the one-CT pipeline on the candidates), then one timed run per LLM setting
E=$WORK/examples; mkdir -p "$E"
ct() {  # valid_736_a_1 -> <data>/valid_preprocessed/valid_736/valid_736a/valid_736_a_1.nii.gz
  local patient=${1%_*_*} series=${1#"${1%_*_*}"_}
  echo "$CTERG_DATA_ROOT/valid_preprocessed/$patient/$patient${series%_*}/$1.nii.gz"
}
pick() { "$PYTHON" -c "import json,sys; s=json.load(open(sys.argv[1])); print(' '.join($1))" "$E/selection.json"; }
if [[ ! -f $E/selection.json ]]; then
  "$PYTHON" -m src.gem.examples.select --out "$E/selection.json"
  CTS=(); for v in $(pick "c['volume'] for c in s['candidates']"); do CTS+=("$(ct "$v")"); done
  "$PYTHON" -m src.common.infer --explain --out "$E/candidates" --ct "${CTS[@]}"
  "$PYTHON" -m src.gem.examples.select --out "$E/selection.json" --confirm "$E/candidates"
fi
SHOWN=(); for v in $(pick "s['selected']"); do SHOWN+=("$(ct "$v")"); done
WARMUP=$(ct "$(pick "[next(c['volume'] for c in s['candidates'] if c['volume'] not in s['selected'])]")")
run() {  # condition [env assignments] -- infer args
  local name=$1; shift
  [[ -f $E/$name/done ]] && return
  rm -rf "${E:?}/$name"
  env "$@" "$PYTHON" -m src.common.infer --rag --warmup "$WARMUP" --out "$E/$name" --ct "${SHOWN[@]}" ${INFER_ARGS[@]+"${INFER_ARGS[@]}"}
  touch "$E/$name/done"
}
for level in none low medium xhigh; do
  tokens=4096; [[ $level == xhigh ]] && tokens=16384      # thinking tokens count toward the reply limit
  INFER_ARGS=(--reasoning-effort "$level" --llm-max-tokens "$tokens"); run "qwen_$level" CTERG_LLM_REASONING_EFFORT="$level"
done
INFER_ARGS=(); run claude CTERG_LLM_BASE_URL=claude-cli CTERG_LLM_MODEL="${CLAUDE_MODEL:-claude-opus-5-5}"
"$PYTHON" -m src.gem.examples.export --runs "$E/qwen_low" --selection "$E/selection.json"

# 4. LLM comparison: blind ratings by three judges, then the table
judge() {  # name [env assignments] -- compare args
  local name=$1; shift
  [[ -f $E/judge_$name.json ]] || env "$@" "$PYTHON" -m src.gem.examples.compare judge --judge "$name" ${JUDGE_ARGS[@]+"${JUDGE_ARGS[@]}"}
}
JUDGE_ARGS=(); judge gpt-6.1-sol CTERG_LLM_BASE_URL=codex-cli CTERG_LLM_MODEL=gpt-6.1-sol
JUDGE_ARGS=(); judge claude-opus-5.5 CTERG_LLM_BASE_URL=claude-cli CTERG_LLM_MODEL="${CLAUDE_MODEL:-claude-opus-5-5}"
JUDGE_ARGS=(--llm-max-tokens 16384); judge qwen3.8-27b   # local server; at 4096 its thinking can use every token
"$PYTHON" -m src.gem.examples.compare table
