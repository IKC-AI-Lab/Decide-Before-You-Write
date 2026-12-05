#!/usr/bin/env bash
# Stage 20 (ablation), seeds 42 / 7 / 123, dev and valid -> RESULTS/ablation/
#   1. module ablation: a base encoder-decoder (src.ablation.v1base), EDM in place of its encoder, ECW in place of its
#      decoder, ECC added on top = 8 rows (EDM x ECW x ECC). EDM off = a 3D ResNet-18 trained from scratch (one global
#      token); EDM on = EDM's evidence, the CT-only evidence of the final system. ECW off = a 4-layer Transformer decoder
#      over a word-level vocabulary, greedy, its output used as decoded; ECW on = the BioGPT writer. ECC on = the final
#      system's ECC (override filter, completion, consensus edit without digit sentences) on that row's decisions:
#      EDM's evidence when EDM is on, else the linear probe on the frozen base encoder (src.ablation.vanilla_head); ECC
#      off = the draft. The ECW-off cells train with the base's own settings (src.ablation.v1base, best epoch by dev
#      BLEU-4); row edm0_ecw1's BioGPT writer reads the volume through its own 3D ResNet-18, trained with it from scratch
#      (--from-volume --volume-encoder resnet), with the recipe search of the final writer (src.ecw.recipe). The probe
#      is fitted on the global vector of row edm0_ecw0's seed-42 encoder, frozen. Cells: WRITER/ablation/<cell>/. Row
#      edm1_ecw1_ecc1 is the final system (stage 15).
#      Decodes: WRITER/decodes/ablation_<row>_seed<S>_<split>. GREEN of every row on valid with stage 18's scorer
#      -> RESULTS/ablation/green/green_<row>_seed<S>.json (row edm1_ecw1_ecc1: the final system's, from stage 18).
#   2. consensus edit parts on the final system: neighbours only (empty start), no evidence locks, no length matching,
#      no sentence reorder, each with the dev-chosen setting of the others -> consensus_<part>_seed<S>_<split>
#   3. without refinement: the final system with the unrefined CT_EVIDENCE decisions in place of the refined records
#      for the override filter and completion, same edit -> norefine_seed<S>_valid, compared with the final system
# Costs (one GPU, RadGenome): BioGPT ~20 min per epoch, the base ~10 min per epoch; ~5 min per decode;
# GREEN (21 decodes, ~42 GB GPU memory) a few minutes per decode. GREEN_ENV: as stage 18; GPU: METRIC_GPU (default 0).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
NPROC="${NPROC:-2}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
: "${GREEN_ENV:?set GREEN_ENV (src/common/metrics/green/setup.sh)}"
read -r WRITER RESULTS ABL CT_REFINED CT_EVIDENCE < <("$PYTHON" -c \
  "from src.common import paths as p; print(p.WRITER, p.RESULTS, p.ABLATION, p.CT_REFINED, p.CT_EVIDENCE)")
D=$WRITER/decodes; VAN=$ABL/vanilla; VFEAT=$ABL/vanilla/features; HEAD=$ABL/vanilla/head
SEEDS=(42 7 123); SPLITS=(valid dev)
CELLS=(edm0_ecw0 edm1_ecw0 edm0_ecw1)   # edm0_ecw0 first: its encoder feeds the probe
[[ -f "$D/final_seed42_valid/generations.json" ]] || { echo "run stage 15 first" >&2; exit 1; }

edm() { [[ $1 == *edm1* ]] && echo 1 || echo 0; }
base_arm() {  # cell -> the base writer's arm (ECW off), empty for the BioGPT cell
  case $1 in edm0_ecw0) echo image ;; edm1_ecw0) echo evidence ;; esac
}
decode_args() {  # cell split
  [[ $(edm "$1") == 1 ]] || echo "--decisions-root $HEAD/$2"
}
refined_root() { [[ $(edm "$1") == 1 ]] && echo "$CT_REFINED" || echo "$HEAD"; }
decisions_root() { [[ $(edm "$1") == 1 ]] && echo "$CT_EVIDENCE" || echo "$HEAD"; }
neighbours() {  # the edit's neighbour space for the rows without EDM
  [[ $(edm "$1") == 1 ]] || echo "--records $HEAD/$2 --space $VAN/space.npz --no-mined"
}
ecc() {  # row seed split: override + completion, then the consensus edit without digit sentences
  local row=$1 seed=$2 split=$3
  [[ -f "$D/ablation_${row}_override_seed${seed}_$split/generations.json" ]] || "$PYTHON" -m src.ecc.override \
    --prefix "ablation_$row" --variants override --splits "$split" --seeds "$seed" --refined "$(refined_root "$row")" \
    --source "ablation_${row}_completed_seed{seed}_{split}"
  # shellcheck disable=SC2046
  [[ -f "$D/ablation_${row}_ecc1_seed${seed}_$split/generations.json" ]] || "$PYTHON" -m src.ecc.consensus apply \
    --decode "ablation_${row}_override_seed${seed}_$split" --name "ablation_${row}_ecc1_seed${seed}_$split" \
    --decisions "$(decisions_root "$row")/$split" --no-numbers $(neighbours "$row" "$split")
}
draft() {  # source name: the writer's narrative before completion (ECC off)
  [[ -f "$D/$2/generations.json" ]] || "$PYTHON" -m src.ecw.narrative "$D/$1/generations.json" "$D/$2/generations.json" --run-id "$2"
}

# 1. module ablation; the final system is row edm1_ecw1_ecc1
for seed in "${SEEDS[@]}"; do for split in "${SPLITS[@]}"; do
  row=ablation_edm1_ecw1
  [[ -f "$D/${row}_ecc1_seed${seed}_$split/generations.json" ]] || { mkdir -p "$D/${row}_ecc1_seed${seed}_$split"
    cp "$D/final_seed${seed}_$split/generations.json" "$D/${row}_ecc1_seed${seed}_$split/"; }
  draft "seed${seed}_$split" "${row}_ecc0_seed${seed}_$split"
done; done
for cell in "${CELLS[@]}"; do
  if [[ -n $(base_arm "$cell") ]]; then
    for seed in "${SEEDS[@]}"; do
      [[ -f "$WRITER/ablation/$cell/seed$seed/model.pt" ]] || "$PYTHON" -m src.ablation.v1base train \
        --arm "$(base_arm "$cell")" --seed "$seed" --output "$WRITER/ablation/$cell/seed$seed/model.pt"
    done
  else
    TORCHRUN="$TORCHRUN" NPROC="$NPROC" "$PYTHON" -m src.ecw.recipe train --cell "$WRITER/ablation/$cell" \
      --output "$WRITER/ablation/$cell/seed{seed}/model.pt" -- --arm image --decoder biogpt --from-volume --volume-encoder resnet
  fi
  if [[ $cell == edm0_ecw0 ]]; then   # the frozen base encoder: its vectors, the probe's decisions, their neighbour space
    [[ -f "$VFEAT/valid/manifest.json" ]] || "$PYTHON" -m src.ablation.v1base extract \
      --checkpoint "$WRITER/ablation/edm0_ecw0/seed42/model.pt" --out "$VFEAT"
    [[ -f "$HEAD/valid/manifest.json" ]] || "$PYTHON" -m src.ablation.vanilla_head --features "$VFEAT" --out "$HEAD"
    [[ -f "$VAN/space.npz" ]] || "$PYTHON" -m src.ecc.consensus fit --train-records "$HEAD/train" --space "$VAN/space.npz" --no-mined
  fi
  for seed in "${SEEDS[@]}"; do
    ckpt="$WRITER/ablation/$cell/seed$seed/model.pt"
    for split in "${SPLITS[@]}"; do
      name="ablation_${cell}_completed_seed${seed}_${split}"
      # shellcheck disable=SC2046
      if [[ -n $(base_arm "$cell") ]]; then
        [[ -f "$D/$name/generations.json" ]] || "$PYTHON" -m src.ablation.v1base decode \
          --split "$split" --checkpoint "$ckpt" --name "$name" $(decode_args "$cell" "$split")
      else
        [[ -f "$D/$name/generations.json" ]] || "$TORCHRUN" --standalone --nproc_per_node="$NPROC" -m src.ecw.decode \
          --seed "$seed" --split "$split" --checkpoint "$ckpt" --name "$name" --batch-size $((32 / NPROC)) \
          $(decode_args "$cell" "$split")
      fi
      draft "$name" "ablation_${cell}_ecc0_seed${seed}_${split}"
      ecc "$cell" "$seed" "$split"
    done
  done
done
# GREEN of the rows on valid (stage 18's scorer: texts -> prompts and parsing in venv_green -> generation in venv_vllm)
G=$RESULTS/ablation/green; GW=$G/work; mkdir -p "$GW"
for s in "${SEEDS[@]}"; do
  [[ -f $G/green_edm1_ecw1_ecc1_seed$s.json ]] || cp "$RESULTS/final/green/green_final_seed$s.json" "$G/green_edm1_ecw1_ecc1_seed$s.json"
done
names=(); specs=()
for row in edm0_ecw0_ecc0 edm0_ecw0_ecc1 edm0_ecw1_ecc0 edm0_ecw1_ecc1 edm1_ecw0_ecc0 edm1_ecw0_ecc1 edm1_ecw1_ecc0; do
  for s in "${SEEDS[@]}"; do
    n=${row}_seed$s; [[ -e $G/green_$n.json ]] || { names+=("$n"); specs+=("$n=$D/ablation_${n}_valid"); }
  done
done
if [[ ${#names[@]} -gt 0 ]]; then
  genv=(HF_HOME="$GREEN_ENV/model_cache/green" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
        VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.85}")
  texts=$GW/texts_$(printf '%s\n' "${names[@]}" | md5sum | cut -c1-8).json
  [[ -e $texts ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.metrics.texts "$texts" "${specs[@]}"
  GV=src/common/metrics/green/green_vllm.py
  env "${genv[@]}" CUDA_VISIBLE_DEVICES= "$GREEN_ENV/venv_green/bin/python" $GV prep "$texts" "$GW" "${names[@]}"
  env "${genv[@]}" CUDA_VISIBLE_DEVICES="${METRIC_GPU:-0}" PATH=$GREEN_ENV/venv_vllm/bin:$PATH "$GREEN_ENV/venv_vllm/bin/python" $GV gen "$GW" "${names[@]}"
  env "${genv[@]}" CUDA_VISIBLE_DEVICES= "$GREEN_ENV/venv_green/bin/python" $GV parse "$texts" "$GW" "$G" "${names[@]}"
fi
"$PYTHON" -m src.ablation.ablation_eval --design modules --decodes "$D" --out "$RESULTS/ablation" --green "$G"

# 2. consensus edit parts on the final system
part() {  # source name [apply args]
  local source=$1 name=$2; shift 2
  [[ -f "$D/$name/generations.json" ]] || "$PYTHON" -m src.ecc.consensus apply --decode "$source" --name "$name" \
    --decisions "$CT_EVIDENCE/$split" --no-numbers "$@"
}
for split in "${SPLITS[@]}"; do
  part "final_override_seed42_$split" "consensus_empty_seed42_$split" --empty-start
  for seed in "${SEEDS[@]}"; do
    [[ $seed == 42 ]] || [[ -f "$D/consensus_empty_seed${seed}_$split/generations.json" ]] || { mkdir -p "$D/consensus_empty_seed${seed}_$split"
      cp "$D/consensus_empty_seed42_$split/generations.json" "$D/consensus_empty_seed${seed}_$split/"; }   # same reports for every seed
    part "final_override_seed${seed}_$split" "consensus_nolocks_seed${seed}_$split" --no-locks
    part "final_override_seed${seed}_$split" "consensus_nolength_seed${seed}_$split" --length-weight 0
    part "final_override_seed${seed}_$split" "consensus_noreorder_seed${seed}_$split" --no-reorder
  done
done
"$PYTHON" -m src.ablation.ablation_eval --design consensus --decodes "$D" --out "$RESULTS/ablation"

# 3. without refinement (test split)
[[ -f "$D/norefine_override_seed42_valid/generations.json" ]] || "$PYTHON" -m src.ecc.override --prefix norefine \
  --variants override --splits valid --seeds "${SEEDS[@]}" --refined "$CT_EVIDENCE"
args=()
for s in "${SEEDS[@]}"; do
  [[ -f "$D/norefine_seed${s}_valid/generations.json" ]] || "$PYTHON" -m src.ecc.consensus apply \
    --decode "norefine_override_seed${s}_valid" --name "norefine_seed${s}_valid" --decisions "$CT_EVIDENCE/valid" --no-numbers
  args+=(--reference "$s=$D/norefine_seed${s}_valid/generations.json" --candidate "$s=$D/final_seed${s}_valid/generations.json")
done
O=$RESULTS/ablation
[[ -e $O/cmp_final_vs_norefine ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.compare_decodes --split valid "${args[@]}" \
  --out "$O/cmp_final_vs_norefine" --cache-root "$O/eval_cache"
specs=(); for s in "${SEEDS[@]}"; do specs+=(final_seed$s=$D/final_seed${s}_valid norefine_seed$s=$D/norefine_seed${s}_valid); done
[[ -e $O/safety_norefine.json ]] || CUDA_VISIBLE_DEVICES= "$PYTHON" -m src.common.evaluation.safety --split valid --out "$O/safety_norefine.json" "${specs[@]}"
