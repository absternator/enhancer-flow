#! /bin/bash

#SBATCH --job-name=train_stateMINT
#SBATCH --output=slurm_logs/train_stateMINT_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1

uv run -m enhancer_flow.train +experiment=phase1 use_wandb=True eval_every=400 total_steps=2000