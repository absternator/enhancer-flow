#!/bin/bash
# Phase 2: conditional generation + classifier-free guidance (the teacher for phases 3/4).
#   sbatch slurm/02_phase2_cond_cfg.sbatch
# Output: runs/<timestamp>/phase2_cond_cfg/checkpoints
#SBATCH --job-name=phase2
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=08:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && source slurm/_common.sh

uv run -m enhancer_flow.train +experiment=phase2 use_wandb=True ${EXTRA:-}
