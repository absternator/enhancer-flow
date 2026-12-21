#!/bin/bash
# Historical configuration, including the old field and terminal-only extrapolations.
#SBATCH --job-name=replay
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OPENBLAS_NUM_THREADS=1
prefix=${OUT_DIR:-runs/audit}/replay
mapfile -t maps < <(.venv/bin/python -c 'import json; print(*json.load(open("runs/frontier_w2.json"))["meta"]["flow_map"], sep="\n")')
[[ ${#maps[@]} == 8 ]]
.venv/bin/python -u -m enhancer_flow.eval.frontier \
    --ckpt runs/2026-12-18_02-56-11/phase2_cond_cfg/checkpoints \
    --distilled runs/2026-12-20_07-35-42/phase3_accel_distill/checkpoints \
    --flow_map "${maps[@]}" --legacy_field --include_untrained_jumps \
    --cfg_weight 2 --cond_mode target --n 512 --seeds 0,1,2 \
    --out "$prefix.json" --plot "$prefix.png"
