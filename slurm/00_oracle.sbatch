#!/bin/bash
# DeepSTARR scoring oracles. Array: 0 = variant 0 (main), 1 = variant 1 (held-out, used by eval.frontier).
#   sbatch slurm/00_oracle.sbatch            # both
#   sbatch --array=1 slurm/00_oracle.sbatch  # only the held-out one
# Output: runs/oracle_v<variant>
#SBATCH --job-name=oracle
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=04:00:00
#SBATCH --array=0-1

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && source slurm/_common.sh

uv run -m enhancer_flow.oracle.train --data_dir ./data_cache \
    --variant "$SLURM_ARRAY_TASK_ID" --use_wandb
