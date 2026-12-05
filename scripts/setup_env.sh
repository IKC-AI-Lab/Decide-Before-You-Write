#!/usr/bin/env bash
# Creates ./.conda_env with the pinned versions every reported number was produced with.
set -euo pipefail
cd "$(dirname "$0")/.."
conda create -y -p ./.conda_env python=3.10
./.conda_env/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
./.conda_env/bin/pip install -r requirements.txt
./.conda_env/bin/pip install -e . --no-deps
