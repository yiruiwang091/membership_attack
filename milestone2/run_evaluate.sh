#!/bin/bash
# Run the full evaluation pipeline for all three methods.
# Usage:
#   bash milestone2/run_evaluate.sh                    # train + eval all methods
#   bash milestone2/run_evaluate.sh --skip_train       # reload from checkpoints
#   bash milestone2/run_evaluate.sh --batch_size 32
#   bash milestone2/run_evaluate.sh --submission_only  # score test set only, no dev eval

cd "$(dirname "$0")/.."   # run from repo root so imports resolve

python -m milestone2.evaluate \
    --methods windowed_calibrated \
    --output_dir milestone2/results \
    --skip_train \
    --batch_size 32 \
    "$@"
