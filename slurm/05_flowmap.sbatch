#!/bin/bash
# Phase 4 flow maps. Array of 8 = 4 modes x 2 parametrizations:
#   0 lmm/endpoint   1 lmm/velocity   2 consistency/endpoint   3 consistency/velocity
#   4 endpoint/endpoint 5 endpoint/velocity   6 bootstrap/endpoint   7 bootstrap/velocity
#   sbatch slurm/05_flowmap.sbatch                 # all 8
#   sbatch --array=0,1 slurm/05_flowmap.sbatch     # just lmm
# Env (all optional):
#   TEACHER_DIR    teacher <run>/checkpoints   (default: newest phase2_cond_cfg run; bootstrap ignores it)
#   FM_CFG_WEIGHT  guidance baked into the student (config default 2.0; bootstrap ignores it)
#   EXTRA          more hydra overrides
# Output: runs/<timestamp>/phase4_flowmap_<mode>_<param>/checkpoints
#SBATCH --job-name=flowmap
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=08:00:00
#SBATCH --array=0-7

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && source slurm/_common.sh

TEACHER_DIR=${TEACHER_DIR:-$(latest_ckpt phase2_cond_cfg)}
MODES=(lmm consistency endpoint bootstrap)
PARAMS=(endpoint velocity)
MODE=${MODES[$((SLURM_ARRAY_TASK_ID / ${#PARAMS[@]}))]}
PARAM=${PARAMS[$((SLURM_ARRAY_TASK_ID % ${#PARAMS[@]}))]}
if [[ "$MODE" == bootstrap ]]; then TEACHER_DIR=""; else require TEACHER_DIR "$TEACHER_DIR"; fi
echo "task=$SLURM_ARRAY_TASK_ID mode=$MODE param=$PARAM teacher=$TEACHER_DIR"

uv run -m enhancer_flow.train_flowmap +experiment=phase4_flowmap use_wandb=True \
    mode=$MODE fm_parametrization=$PARAM teacher_dir="$TEACHER_DIR" \
    ${FM_CFG_WEIGHT:+fm_cfg_weight=$FM_CFG_WEIGHT} ${EXTRA:-}
