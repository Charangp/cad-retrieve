#!/usr/bin/env bash
# One-time setup on a Mac with Apple Silicon (M1-M4). Uses the Mac GPU (MPS) automatically.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
$PY -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[pretrained,api,dev]"
python -c "import torch; print('torch', torch.__version__, '| Apple GPU (mps):', torch.backends.mps.is_available())"
python -m pytest -q
echo "Setup done. Next:  source .venv/bin/activate && bash scripts/run_all.sh"
