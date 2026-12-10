#!/usr/bin/env bash
# Full experiment: 360 parts, pretrained encoders (DINOv2 + MiniLM), training, evaluation, galleries.
# About 10-20 minutes on a MacBook M-series. Models are downloaded once from Hugging Face.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_ENABLE_MPS_FALLBACK=1
BACKEND=${BACKEND:-pretrained}
python -m cadretrieve all --backend "$BACKEND" --per-family 40 --epochs 80 --out "results/$BACKEND"
echo "Done. Open results/$BACKEND/report.md and the gallery images."
