teacher=runs/2026-12-18_02-56-11/phase2_cond_cfg/checkpoints
root=runs/paper_seed69_w2
maps=$(printf '%s ' "$root"/phase4_flowmap_*/checkpoints)
baselines="runs/2026-12-20_19-33-26/phase3_baseline_ar=runs/audit/real_ar.yaml"
baselines+=" runs/2026-12-20_19-33-27/phase3_baseline_dfm=runs/audit/real_dfm.yaml"
baselines+=" runs/2026-12-20_19-33-27/phase3_baseline_diffusion=runs/audit/real_diffusion.yaml"
for mode in real target; do
  CKPT="$teacher" DISTILLED="$root/phase3_accel_distill/checkpoints" \
    REFLOW="$root/phase3_accel_reflow/checkpoints" FLOW_MAPS="$maps" BASELINES="$baselines" \
    SECOND_ORACLE_DIR=runs/oracle_v0 CFG_WEIGHT=2 COND_MODE="$mode" \
    OUT="$root/frontier_$mode" EXTRA="--also_plain --also_log_grid" sbatch slurm/06_frontier.sbatch
done
