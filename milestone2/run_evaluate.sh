#!/bin/bash
# Run the full evaluation pipeline for all three methods.
# Usage:
#   bash milestone2/run_evaluate.sh              # train + eval all methods
#   bash milestone2/run_evaluate.sh --skip_train # reload from checkpoints

cd "$(dirname "$0")/.."   # run from repo root so imports resolve

python -m milestone2.evaluate \
    --methods zlib likelihood_ratio perturbation \
    --output_dir milestone2/results \
    "$@"
