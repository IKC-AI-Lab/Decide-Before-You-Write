#!/usr/bin/env bash
# Stage 21: collect the result JSON of the configured dataset under <work_root>/results_json/ and write the reported numbers
# as the CSV tables in results/<dataset>/ (src.common.evaluation.results_to_csv; columns in results/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
read -r DATASET WORK RESULTS ANATOMY ENC RE RO CAL < <("$PYTHON" -c "from src.common import paths as p; print(p.DATASET, p.WORK_ROOT, p.RESULTS, p.ANATOMY, p.ENCODER_CKPT.parent, p.REGION_ENCODER_CKPT.parent, p.READOUT_CKPT.parent, p.CALIBRATOR)")
OUT=$WORK/results_json
rm -rf "$OUT"
copy() {  # source_root dest_dir [find args]: every *.json under source_root, relative paths kept
  local src=$1 dst=$2; shift 2
  [[ -d $src ]] || { echo "skip $src: missing"; return; }
  (cd "$src" && find . -name '*.json' -not -path '*/eval_cache/*' -not -path '*/work/*' -not -name 'texts*.json' \
     -not -name 'scores_*.json' -not -name 'gen_*.json' -not -name 'prompts_*.json' "$@" -print0) |
    while IFS= read -r -d '' f; do mkdir -p "$dst/$(dirname "$f")"; cp "$src/$f" "$dst/$f"; done
}
mkdir -p "$OUT/edm"
for f in "$ANATOMY"/metrics*.json; do [[ -f $f ]] && cp "$f" "$OUT/edm/anatomy_head_$(basename "$f")"; done
for pair in "encoder:$ENC" "region_encoder:$RE" "anatomy_readout:$RO"; do
  [[ -f ${pair#*:}/metrics.json ]] && cp "${pair#*:}/metrics.json" "$OUT/edm/${pair%%:*}_metrics.json"
done
[[ -f $CAL ]] && cp "$CAL" "$OUT/edm/calibration.json"
[[ -f $WORK/gate/selection.json ]] && { mkdir -p "$OUT/ecc"; cp "$WORK/gate/selection.json" "$OUT/ecc/gate_selection.json"; }
copy "$RESULTS/final" "$OUT/final"
copy "$RESULTS/ablation" "$OUT/ablation"
copy "$RESULTS/swap_eval" "$OUT/swap_eval"

"$PYTHON" -m src.common.evaluation.results_to_csv "$OUT" "results/$DATASET"
echo "results -> results/$DATASET"
