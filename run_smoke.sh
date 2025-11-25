#!/usr/bin/env bash
set -euo pipefail
# Single-GPU smoke test (5% train, 1 epoch)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CFG_PATH="$(dirname "$0")/configs/cd4mt_smoke.yaml"
python "$(dirname "$0")/train.py"

