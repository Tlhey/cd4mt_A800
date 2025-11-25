#!/usr/bin/env bash
set -euo pipefail
# Pick GPUs, e.g., export CUDA_VISIBLE_DEVICES=0,1 for A800x2
: "${CUDA_VISIBLE_DEVICES:=0,1}"
export CFG_PATH="$(dirname "$0")/configs/cd4mt_3day_ddp.yaml"
# Optional warm start from EMA .pth under checkpoints
# export RESUME_PTH="$(dirname "$0")/checkpoints/ct_unet_ema_best_val0.073735.pth"
python "$(dirname "$0")/train.py"
