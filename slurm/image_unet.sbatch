#!/bin/bash
#SBATCH --job-name=img_unet
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --array=0-9%5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
models=(fashion cifar)
task=$SLURM_ARRAY_TASK_ID
nvidia-smi --query-gpu=name,memory.free --format=csv
.venv/bin/python -u paper/image_run.py "${models[task%2]}" "$((41+task/2))" runs/image_extension
