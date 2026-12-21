#!/bin/bash
# Re-evaluate the exact December checkpoint cohort. Run from the project root.
#SBATCH --job-name=audit
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --array=0-1
#SBATCH --time=00:40:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OPENBLAS_NUM_THREADS=1
modes=(target real)
mode=${modes[$SLURM_ARRAY_TASK_ID]}
out=${OUT_DIR:-runs/audit}
mkdir -p "$out"
py=.venv/bin/python
# The three historical baselines have no config sidecar. Recover the exact YAML
# printed by Hydra, after verifying that each log saved the requested directory.
args=()
for pair in ar:8325 dfm:8324 diffusion:8326; do
    method=${pair%:*}
    log=slurm_logs/train_enhancer_flow_${pair#*:}.out
    dir=runs/2026-12-20_19-33-27/phase3_baseline_$method
    if [[ $method == ar ]]; then dir=runs/2026-12-20_19-33-26/phase3_baseline_ar; fi
    grep -Fq "saved -> $PWD/$dir" "$log"
    config="$out/${mode}_${method}.yaml"
    sed -n '/^run_name: phase3_baseline$/,/^extra: {}/p' "$log" > "$config"
    grep -qx "mode: $method" "$config"
    args+=(--baseline "$dir=$config")
done
mapfile -t maps < <("$py" -c 'import json; print(*json.load(open("runs/frontier_w2.json"))["meta"]["flow_map"], sep="\n")')
[[ ${#maps[@]} == 8 ]]
prefix="$out/frontier_w2_${mode}"
"$py" -u -m enhancer_flow.eval.frontier --ckpt runs/2026-12-18_02-56-11/phase2_cond_cfg/checkpoints \
    --distilled runs/2026-12-20_07-35-42/phase3_accel_distill/checkpoints \
    --reflow runs/2026-12-20_07-35-42/phase3_accel_reflow/checkpoints \
    --flow_map "${maps[@]}" "${args[@]}" --baseline_steps 1,2,4,20,100 \
    --oracle_dir runs/oracle_v1 --second_oracle_dir runs/oracle_v0 \
    --cfg_weight 2 --also_plain --legacy_field --include_untrained_jumps --cond_mode "$mode" \
    --progress "$prefix.$SLURM_JOB_ID.jsonl" --out "$prefix.json" --plot "$prefix.png"
