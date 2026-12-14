#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/%u/slurm-%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root.}"
batch="${1:?Expected a batch name.}"
variant="${2:?Expected one experiment name.}"
# The previous Lucas commands accepted --fresh. New submissions already start fresh.
if [[ "$batch" == lucas && ${3:-} == --fresh && $# -eq 3 ]]; then
    set -- "$batch" "$variant"
fi
original_id="${3:-${SLURM_JOB_ID:?Missing Slurm job ID.}}"
if [[ $# -gt 3 || ! "$batch" =~ ^(lucas|george|noga)$ || ! "$variant" =~ ^[a-z0-9-]+$ || ! "$original_id" =~ ^[0-9]+$ ]]; then
    echo "Expected a batch, one experiment and optionally the original job ID." >&2
    exit 2
fi

scratch_dir="${HJEPA_SCRATCH:-/scratch/$USER}"
export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-$scratch_dir}"
run_dir="$scratch_dir/checkpoints/active_matter_hjepa/$batch/$variant/job-$original_id"
if [[ $# -eq 3 && ! -s "$run_dir/restart.pt" ]]; then
    echo "Cannot resume without $run_dir/restart.pt" >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    echo "Run uv sync --locked before submitting." >&2
    exit 1
fi
for split in train valid; do
    if [[ ! -d "$THE_WELL_DATA_DIR/active_matter/data/$split" ]]; then
        echo "Missing $THE_WELL_DATA_DIR/active_matter/data/$split. Check THE_WELL_DATA_DIR." >&2
        exit 1
    fi
done

# Read just the API key from the checkout's .env when the shell hasn't provided one.
env_file="${WANDB_ENV_FILE:-$PWD/.env}"
if [[ -z "${WANDB_API_KEY:-}" && -f "$env_file" ]]; then
    key="$(sed -nE "s/^[[:space:]]*(export[[:space:]]+)?WANDB_API_KEY[[:space:]]*=[[:space:]]*['\"]?([^[:space:]#'\"]+)['\"]?[[:space:]]*(#.*)?$/\2/p" "$env_file" | tail -n 1)"
    if [[ -n "$key" ]]; then
        export WANDB_API_KEY="$key"
    fi
fi

mkdir -p "$run_dir"
export WANDB_DIR="$run_dir"
export WANDB_ENTITY="${WANDB_ENTITY:-noga-nyu}"
export WANDB_PROJECT="${WANDB_PROJECT:-JEPA-anti-collapse}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_RUN_GROUP="hjepa-controls-$batch"
export WANDB_RUN_ID="hjepa-$batch-$variant-$original_id"
export WANDB_RESUME=allow

if [[ "$batch" == lucas ]]; then
    # The seed is part of the directory name because Lucas runs both seeds.
    [[ "$variant" =~ -seed[12]$ ]] || { echo "Missing seed in $variant" >&2; exit 2; }
    export WANDB_RUN_GROUP=hjepa-overlap-lucas
    set -- configs/train_activematter_hjepa_overlap.yaml \
        "experiment=${variant%-seed*}" "train.seed=${variant##*-seed}"
else
    set -- configs/train_activematter_hjepa_controls.yaml \
        "batch=$batch" "experiment=$variant"
fi
set -- "$@" '~launch' "out_path=$run_dir" "cache_path=$run_dir/cache" "++train.restart_path=$run_dir/restart.pt"

printf 'Training %s / %s with checkpoints in %s\n' "$batch" "$variant" "$run_dir"
exec .venv/bin/python -u -m physics_hjepa.train_hjepa "$@"
