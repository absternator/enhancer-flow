#! /bin/bash

#SBATCH --job-name=train_enhancer_flow
#SBATCH --output=slurm_logs/train_enhancer_flow_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=08:00:00
#SBATCH --array=0-1

# uv run -m enhancer_flow.train +experiment=phase2 use_wandb=True
# uv run -m enhancer_flow.oracle.train --data_dir ./data_cache --variant 1 --use_wandb
MODES=(distill reflow)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
uv run -m enhancer_flow.train_accel +experiment=phase3_accel mode=$MODE use_wandb=True \
    teacher_dir=runs/2026-12-18_02-56-11/phase2_cond_cfg/checkpoints