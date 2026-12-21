#!/bin/bash
# NFE-vs-quality frontier. By default it auto-discovers the NEWEST run of every stage:
# phase2 teacher, phase3 distill/reflow students, configured baselines, and all phase4_flowmap_<mode>_<param> students.
# Set variables by prefixing the command (safe for values with commas/spaces; don't use --export):
#   sbatch slurm/06_frontier.sbatch                               # guided ODE (w=2), fixed target
#   CFG_WEIGHT=1 sbatch slurm/06_frontier.sbatch                   # unguided ODE curve
#   COND_MODE=real sbatch slurm/06_frontier.sbatch                 # like-for-like FBD
#   EXTRA="--nfe 100,20,5,2" sbatch slurm/06_frontier.sbatch       # custom ODE step counts
#   for w in 1 2; do for c in target real; do
#       CFG_WEIGHT=$w COND_MODE=$c sbatch slurm/06_frontier.sbatch; done; done
# Env (all optional):
#   CKPT DISTILLED FLOW_MAPS (space-separated dirs)   override the auto-discovered checkpoints
#   REFLOW BASELINES (space-separated dirs or DIR=CONFIG) SECOND_ORACLE_DIR
#   ORACLE_DIR (runs/oracle_v1)  CFG_WEIGHT (2)  COND_MODE (target|real)  N (512)  SEEDS (0,1,2)
#   OUT  output prefix (default runs/frontier_w<CFG_WEIGHT>_<COND_MODE>) -> <OUT>.json / <OUT>.png
#   EXTRA  more frontier.py flags, e.g. "--nfe 100,20,5,2 --target_dev 1.5"
#SBATCH --job-name=frontier
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=03:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && source slurm/_common.sh

CKPT=${CKPT:-$(latest_ckpt phase2_cond_cfg)}
DISTILLED=${DISTILLED-$(latest_ckpt phase3_accel_distill)}
REFLOW=${REFLOW-$(latest_ckpt phase3_accel_reflow)}
if [[ ! -v BASELINES ]]; then
    BASELINES=""
    for method in ar dfm diffusion; do
        config=$(ls -d runs/*/phase3_baseline_"$method"/config.yaml 2>/dev/null | sort | tail -1 || true)
        if [[ -n $config ]]; then BASELINES="$BASELINES ${config%/*}"; fi
    done
fi
if [[ ! -v FLOW_MAPS ]]; then
    FLOW_MAPS=""
    for m in lmm endpoint consistency bootstrap; do
        for p in endpoint velocity; do
            d=$(latest_ckpt "phase4_flowmap_${m}_${p}")
            [ -n "$d" ] && FLOW_MAPS="$FLOW_MAPS $d"
        done
    done
fi
ORACLE_DIR=${ORACLE_DIR:-runs/oracle_v1}
CFG_WEIGHT=${CFG_WEIGHT:-2}
COND_MODE=${COND_MODE:-target}
N=${N:-512}
SEEDS=${SEEDS:-0,1,2}
OUT=${OUT:-runs/frontier_w${CFG_WEIGHT}_${COND_MODE}}

require CKPT "$CKPT"
require ORACLE_DIR "$ORACLE_DIR"
args=(--ckpt "$CKPT" --oracle_dir "$ORACLE_DIR" --cfg_weight "$CFG_WEIGHT"
      --cond_mode "$COND_MODE" --n "$N" --seeds "$SEEDS" --out "$OUT.json" --plot "$OUT.png")
[ -n "$DISTILLED" ] && args+=(--distilled "$DISTILLED")
[ -n "$REFLOW" ] && args+=(--reflow "$REFLOW")
for d in $BASELINES; do args+=(--baseline "$d"); done
if [[ -n ${SECOND_ORACLE_DIR:-} ]]; then args+=(--second_oracle_dir "$SECOND_ORACLE_DIR"); fi
[ -n "$FLOW_MAPS" ] && args+=(--flow_map $FLOW_MAPS)

echo "teacher:   $CKPT"
echo "distilled: ${DISTILLED:-<none>}"
echo "flow maps:"; for d in $FLOW_MAPS; do echo "  $d"; done
echo "out:       $OUT.{json,png}"

uv run -m enhancer_flow.eval.frontier "${args[@]}" ${EXTRA:-}
