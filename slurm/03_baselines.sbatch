#!/bin/bash
# Phase 3 baselines. Array: 0 = ar, 1 = diffusion, 2 = dfm.
#   sbatch slurm/03_baselines.sbatch              # all three
#   sbatch --array=0 slurm/03_baselines.sbatch    # just ar
# Output: runs/<timestamp>/phase3_baseline_<mode>
#SBATCH --job-name=baseline
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=08:00:00
#SBATCH --array=0-2

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && source slurm/_common.sh

MODES=(ar diffusion dfm)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
echo "task=$SLURM_ARRAY_TASK_ID mode=$MODE"

uv run -m enhancer_flow.train_baseline +experiment=phase3_baseline mode=$MODE use_wandb=True ${EXTRA:-}
