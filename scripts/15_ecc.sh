#!/usr/bin/env bash
# Stage 15 (ECC): the final system on the writer drafts of stage 14 (CPU only) -> WRITER/decodes/<name>/generations.json
#   1. consensus edit setup: neighbour space on train, then (K, length weight, sentence reorder) chosen on dev
#   2. final_seed<S>_<split>  final system: override filter of the draft against CT_REFINED + completion (src.ecc.override),
#                            then with the CT_EVIDENCE decisions the evidence-consistency filter, completion and the
#                            consensus edit of the draft, neighbours found from the image, the evidence and the draft
#                            (DRAFT_WEIGHT), without neighbour sentences that contain a digit
#                            (src.ecc.consensus apply --no-numbers)
#   3. optional confidence gate: dev grid over decision-probability and refined-score thresholds on writer seed 42, chosen by
#      src.ecc.gate_select (GATE/selection.json); the chosen gate -> gated_seed<S>_<split> (dev and valid, 3 seeds)
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
SEEDS=(42 7 123)
read -r WORK WRITER REFINED EVIDENCE < <("$PYTHON" -c \
  "from src.common import paths as p; print(p.WORK_ROOT, p.WRITER, p.CT_REFINED, p.CT_EVIDENCE)")
D=$WRITER/decodes

# 1. consensus edit setup
[[ -f "$WRITER/consensus_space.npz" ]] || "$PYTHON" -m src.ecc.consensus fit
[[ -f "$WRITER/consensus_config.json" ]] || "$PYTHON" -m src.ecc.consensus select

system() {  # prefix refined_root decisions_root split seeds...
  local prefix=$1 refined=$2 decisions=$3 split=$4; shift 4
  [[ -f "$D/${prefix}_override_seed$1_$split/generations.json" ]] || \
    "$PYTHON" -m src.ecc.override --prefix "$prefix" --variants override --splits "$split" --seeds "$@" --refined "$refined"
  for s in "$@"; do
    [[ -f "$D/${prefix}_seed${s}_$split/generations.json" ]] || "$PYTHON" -m src.ecc.consensus apply \
      --decode "${prefix}_override_seed${s}_$split" --name "${prefix}_seed${s}_$split" --decisions "$decisions/$split" --no-numbers
  done
}

# 2. final system
for split in dev valid; do system final "$REFINED" "$EVIDENCE" "$split" "${SEEDS[@]}"; done

# 3. confidence gate, chosen on dev (seed 42) against the final system
GATE=$WORK/gate
mkdir -p "$GATE"
while read -r name source tau; do
  G=$GATE/$name
  [[ -d $G/roots ]] || { mkdir -p "$G"; "$PYTHON" -m src.ecc.gate --source "$source" --refined "$REFINED" --decisions "$EVIDENCE" \
                           --tau "$tau" --splits dev --out "$G/roots" > /dev/null; cp "$G/roots/gate_stats.json" "$G/"; }
  system "gate_$name" "$G/roots/refined" "$G/roots/decisions" dev 42
  C=$D/gate_${name}_seed42_dev
  [[ -f $G/safety.json ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.safety --split dev --out "$G/safety.json" \
    final="$D/final_seed42_dev" gated="$C" > /dev/null
  [[ -e $G/cmp ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.compare_decodes --split dev \
    --reference "42=$D/final_seed42_dev/generations.json" --candidate "42=$C/generations.json" --out "$G/cmp" \
    --cache-root "$GATE/eval_cache" > "$G/cmp.log" 2>&1
  [[ -f $G/gem_dev.json ]] || "$PYTHON" -m src.gem.flags score --split dev --decode "$C" --records "$G/roots/decisions" \
    --out "$G/gem_dev.json" > /dev/null
done < <("$PYTHON" -m src.ecc.gate_select grid --split dev)
[[ -f $GATE/selection.json ]] || "$PYTHON" -m src.ecc.gate_select choose --root "$GATE"
read -r SOURCE TAU < <("$PYTHON" -c "import json,sys; c=json.load(open(sys.argv[1]))['choice']; print(*(c and (c['source'], c['tau']) or ('none', 0)))" "$GATE/selection.json")
if [[ $SOURCE == none ]]; then echo "no gate chosen on dev ($GATE/selection.json)"; exit 0; fi
CHOSEN=$GATE/chosen
[[ -d $CHOSEN ]] || "$PYTHON" -m src.ecc.gate --source "$SOURCE" --refined "$REFINED" --decisions "$EVIDENCE" --tau "$TAU" \
  --splits dev valid --out "$CHOSEN"
for split in dev valid; do system gated "$CHOSEN/refined" "$CHOSEN/decisions" "$split" "${SEEDS[@]}"; done
