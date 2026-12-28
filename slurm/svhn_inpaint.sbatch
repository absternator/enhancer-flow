#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --array=41-45%5
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=runs/svhn_inpaint
(cd "$root/code" && sha256sum -c manifest.sha256)
nvidia-smi --query-gpu=name,memory.free --format=csv
.venv/bin/python -u "$root/code/svhn_run.py" "$root" "$SLURM_ARRAY_TASK_ID" "$1"
