#!/usr/bin/env bash
# RaTEScore and RadGraph virtual environments under $TEXT_METRICS_ENV (default ./resources/text_metrics): venv_ratescore,
# venv_radgraph (Python 3.10, torch 2.14.1 CUDA 13.0, the pinned packages of req_<metric>.txt), model cache model_cache/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ENV=${TEXT_METRICS_ENV:-resources/text_metrics}; PYBASE=${PYBASE:-python3.10}
mkdir -p "$ENV"
for m in ratescore radgraph; do
  V=$ENV/venv_$m; [[ -x $V/bin/python ]] && continue
  "$PYBASE" -m venv "$V"
  "$V/bin/pip" install -q --upgrade pip
  "$V/bin/pip" install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
  "$V/bin/pip" install -q --no-deps -r "$HERE/req_$m.txt"
  "$V/bin/python" -c "import torch; print('$m', torch.__version__, torch.cuda.is_available())"
done
