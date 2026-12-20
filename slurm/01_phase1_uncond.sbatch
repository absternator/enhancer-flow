#!/bin/bash
# Phase 1: unconditional Dirichlet flow matching.   sbatch slurm/01_phase1_uncond.sbatch
# Output: runs/<timestamp>/phase1_uncond/checkpoints
# Extra hydra overrides can be passed via EXTRA, e.g.  sbatch --export=ALL,EXTRA="total_steps=2000" ...
#SBATCH --job-name=phase1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=08:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && source slurm/_common.sh

uv run -m enhancer_flow.train +experiment=phase1 use_wandb=True ${EXTRA:-}
