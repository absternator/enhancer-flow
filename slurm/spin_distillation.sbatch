#!/bin/bash
#SBATCH --job-name=spin-distill
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --array=2,4,8
#SBATCH --partition=cpu
#SBATCH --output=slurm_logs/spin_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
radius="${SLURM_ARRAY_TASK_ID:?Use sbatch to set the radius}"
out="research/spin_distillation/${SLURM_ARRAY_JOB_ID}/radius_${radius}.json"
.venv/bin/python -m enhancer_flow.experiments.spin_distillation \
    --length 64 --radius "$radius" --strength 2 --start 100 --reps 20 \
    --requests 512 --draws 64 --out "$out"
echo "Saved $out"
