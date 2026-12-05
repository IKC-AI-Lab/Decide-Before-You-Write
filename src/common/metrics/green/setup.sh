#!/usr/bin/env bash
# GREEN environments under $GREEN_ENV: venv_green (official package Stanford-AIMI/GREEN at the pinned commit, python
# 3.12), venv_vllm (vLLM for generation) and model_cache/green (StanfordAIMI/GREEN-RadLlama2-7b).
set -euo pipefail
: "${GREEN_ENV:?set GREEN_ENV}"
HERE=$(cd "$(dirname "$0")" && pwd); COMMIT=$(cat "$HERE/GREEN.commit")
mkdir -p "$GREEN_ENV"; cd "$GREEN_ENV"
[[ -d GREEN ]] || git clone -q https://github.com/Stanford-AIMI/GREEN.git
git -C GREEN checkout -q "$COMMIT"
[[ -x venv_green/bin/python ]] || conda create -y -q -p venv_green python=3.12.1
venv_green/bin/pip install -q -e GREEN
[[ -x venv_vllm/bin/python ]] || { python3 -m venv venv_vllm && venv_vllm/bin/pip install -q -r "$HERE/venv_vllm.freeze.txt"; }
HF_HOME=$GREEN_ENV/model_cache/green venv_green/bin/python -c \
  "from huggingface_hub import snapshot_download as s; print(s('StanfordAIMI/GREEN-RadLlama2-7b'))"
