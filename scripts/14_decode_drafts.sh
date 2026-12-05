#!/usr/bin/env bash
# Stage 14 (ECW): choose the decoding on dev (src.ecw.select_decoding -> WRITER/decode_config.json), then decode the
# drafts of the three writers from the CT-only evidence (CT_REFINED) -> WRITER/decodes/<name>/generations.json:
#   seed<S>_valid       test split   (draft R0 of the reported system; ECC follows in stage 15)
#   seed<S>_dev         dev split    (ECC selection; evidence-swap control, matched)
#   seed<S>_dev_swapev  dev split, --swap-evidence (evidence-swap control, derangement seed 1701)
# Recorded: 2 GPUs, per-GPU batch 16, ~3 min per decode.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
NPROC="${NPROC:-2}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
WRITER=$("$PYTHON" -c "from src.common import paths; print(paths.WRITER)")

for split in dev valid; do   # exemplars from the CT-only evidence
  [[ -f "$WRITER/exemplars/$split.json" ]] || "$PYTHON" -m src.ecw.retrieval --split "$split"
done
[[ -f "$WRITER/decode_config.json" ]] || TORCHRUN="$TORCHRUN" NPROC="$NPROC" "$PYTHON" -m src.ecw.select_decoding
decode() {  # seed split name [extra args]
  local seed=$1 split=$2 name=$3; shift 3
  if [[ -f "$WRITER/decodes/$name/generations.json" ]]; then echo "skip $name: generations.json exists"; return; fi
  "$TORCHRUN" --standalone --nproc_per_node="$NPROC" -m src.ecw.decode \
    --seed "$seed" --split "$split" --name "$name" --batch-size $((32 / NPROC)) "$@"
}
for seed in 42 7 123; do
  decode "$seed" valid "seed${seed}_valid"
  decode "$seed" dev "seed${seed}_dev"
  decode "$seed" dev "seed${seed}_dev_swapev" --swap-evidence
done
