#! /bin/bash

#SBATCH --job-name=train_enhancer_flow
#SBATCH --output=slurm_logs/train_enhancer_flow_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=08:00:00
#SBATCH --array=0-2

# uv run -m enhancer_flow.train +experiment=phase1 use_wandb=True eval_every=400 total_steps=2000
# uv run -m enhancer_flow.oracle.train --data_dir ./data_cache --variant 1 --use_wandb
MODES=(ar diffusion dfm)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
uv run -m enhancer_flow.train_baseline +experiment=phase3_baseline mode=$MODE use_wandb=True eval_every=500
