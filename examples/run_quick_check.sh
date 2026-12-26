#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python examples/synthetic.py results_sccapp_quick/data/example.npz
python scripts/run_sccapp.py \
  --dataset-file results_sccapp_quick/data/example.npz \
  --output-root results_sccapp_quick \
  --seeds 0 \
  --panel-sizes 100 \
  --n-epochs 3 \
  --device cpu
