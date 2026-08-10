#! /bin/bash

#SBATCH --job-name=train_stateMINT
#SBATCH --output=slurm_logs/train_stateMINT_%j.out
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpu5

uv run -m enhancer_flow.train +experiment=phase1 use_wandb=True