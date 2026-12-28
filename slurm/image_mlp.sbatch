#!/bin/bash
#SBATCH --job-name=img_mlp
#SBATCH --partition=cpu
#SBATCH --array=41-50%6
#SBATCH --cpus-per-task=6
#SBATCH --mem=10G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -u paper/image_run.py mlp "$SLURM_ARRAY_TASK_ID" runs/image_extension
