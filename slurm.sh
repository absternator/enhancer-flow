#! /bin/bash

#SBATCH --job-name=train_enhancer_flow
#SBATCH --output=slurm_logs/train_enhancer_flow_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=08:00:00

# uv run -m enhancer_flow.train +experiment=phase2 use_wandb=True
# uv run -m enhancer_flow.oracle.train --data_dir ./data_cache --variant 1 --use_wandb
# MODES=(lmm consistency endpoint bootstrap)
# PARAMS=(endpoint velocity)
# MODE=${MODES[$((SLURM_ARRAY_TASK_ID / ${#PARAMS[@]}))]}
# PARAM=${PARAMS[$((SLURM_ARRAY_TASK_ID % ${#PARAMS[@]}))]}

# echo "task=$SLURM_ARRAY_TASK_ID mode=$MODE param=$PARAM"

uv run -m enhancer_flow.eval.frontier \
    --ckpt runs/2026-12-18_02-56-11/phase2_cond_cfg/checkpoints \
    --distilled runs/2026-12-20_07-35-42/phase3_accel_distill/checkpoints \
    --flow_map \
        runs/2026-12-20_21-04-44/phase4_flowmap_lmm_endpoint/checkpoints \
        runs/2026-12-20_21-04-13/phase4_flowmap_lmm_velocity/checkpoints \
        runs/2026-12-20_21-04-16/phase4_flowmap_endpoint_endpoint/checkpoints \
        runs/2026-12-20_21-03-48/phase4_flowmap_endpoint_velocity/checkpoints \
        runs/2026-12-20_21-03-46/phase4_flowmap_consistency_endpoint/checkpoints \
        runs/2026-12-20_21-03-48/phase4_flowmap_consistency_velocity/checkpoints \
        runs/2026-12-20_21-03-46/phase4_flowmap_bootstrap_endpoint/checkpoints \
        runs/2026-12-20_21-03-46/phase4_flowmap_bootstrap_velocity/checkpoints \
    --oracle_dir runs/oracle_v1 --cfg_weight 2 \
    --n 512 --seeds 0,1,2 \
    --out runs/frontier_w2.json --plot runs/frontier_w2.png