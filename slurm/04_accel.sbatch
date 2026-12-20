#!/bin/bash
# Phase 3 acceleration of the phase-2 teacher. Array: 0 = distill (1-step student), 1 = reflow.
#   sbatch slurm/04_accel.sbatch
#   sbatch --array=0 slurm/04_accel.sbatch                      # distill only
# Env (all optional):
#   TEACHER_DIR    teacher <run>/checkpoints   (default: newest phase2_cond_cfg run)
#   FM_CFG_WEIGHT  >0 bakes CFG weight w into the student (config default 0 = unguided).
#                  Use 2 to match the guided flow-map students.
#   EXTRA          more hydra overrides
# Output: runs/<timestamp>/phase3_accel_<mode>/checkpoints
#SBATCH --job-name=accel
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=08:00:00
#SBATCH --array=0-1

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && source slurm/_common.sh

TEACHER_DIR=${TEACHER_DIR:-$(latest_ckpt phase2_cond_cfg)}
require TEACHER_DIR "$TEACHER_DIR"
MODES=(distill reflow)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
echo "task=$SLURM_ARRAY_TASK_ID mode=$MODE teacher=$TEACHER_DIR"

uv run -m enhancer_flow.train_accel +experiment=phase3_accel use_wandb=True \
    mode=$MODE teacher_dir="$TEACHER_DIR" \
    ${FM_CFG_WEIGHT:+fm_cfg_weight=$FM_CFG_WEIGHT} ${EXTRA:-}
