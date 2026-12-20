# Sourced by every slurm/*.sbatch. Submit from the REPO ROOT, e.g.:
#     sbatch slurm/02_phase2_cond_cfg.sbatch
# (slurm_logs/ must exist: sbatch opens the --output file before the script runs.)

# latest_ckpt <run_name>  ->  newest runs/<timestamp>/<run_name>/checkpoints ("" if none)
latest_ckpt() { ls -d runs/*/"$1"/checkpoints 2>/dev/null | sort | tail -1 || true; }

# require <label> <dir>  ->  abort with a clear message if the dir is missing
require() {
    if [ -z "$2" ] || [ ! -d "$2" ]; then
        echo "ERROR: $1 not found (got '$2'). Set it explicitly: sbatch --export=ALL,$1=<dir> ..." >&2
        exit 1
    fi
}
