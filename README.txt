CD4MT A800 Training (DDP, 3-day plan)
====================================

1) Create environment
---------------------
# Conda
mamba env create -f env_a800.yml
conda activate cd4mt-a800

# Or pip (CUDA toolkit must match your driver; adjust torch wheels if needed)
# pip install -r <generate yourself>

2) Configure GPUs and dataset paths
-----------------------------------
- Edit configs/cd4mt_3day_ddp.yaml if your dataset paths differ from /data1/yuchen/MusicLDM-Ext/data/41000/*.
- Choose GPUs via environment: CUDA_VISIBLE_DEVICES=0,1 (A800x2 example).
- Per-GPU batch size defaults to 12; override with BATCH_SIZE env if needed.

3) Optional: warm start from EMA weights
---------------------------------------
- Put your best EMA .pth into checkpoints/.
- Export RESUME_PTH=./checkpoints/<file>.pth before running.

4) Launch training
------------------
# Optional SwanLab logging
# export SWAN=1
# export SWAN_EXPNAME="a800_run_$(date +%m%d_%H%M)"

./run_train.sh

Outputs
-------
- Lightning checkpoints: training_logs/checkpoints/
- Logs to stdout (Lightning). Integrate external loggers if desired.
