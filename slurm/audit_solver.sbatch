#!/bin/bash
# Equal-NFE sensitivity analysis for the existing teacher, no downstream training.
#SBATCH --job-name=solver
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=00:30:00
#SBATCH --array=0-1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OPENBLAS_NUM_THREADS=1
modes=(target real)
mode=${modes[$SLURM_ARRAY_TASK_ID]}
prefix=${OUT_DIR:-runs/audit}/solver_$mode
.venv/bin/python -u -m enhancer_flow.eval.frontier \
    --ckpt runs/2026-12-18_02-56-11/phase2_cond_cfg/checkpoints \
    --oracle_dir runs/oracle_v1 --second_oracle_dir runs/oracle_v0 \
    --cfg_weight 2 --also_log_grid --cond_mode "$mode" --nfe 100,20,5,2 \
    --out "$prefix.json" --plot "$prefix.png"
