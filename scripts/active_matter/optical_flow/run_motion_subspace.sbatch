#!/usr/bin/env bash
#SBATCH --job-name=motion-subspace-seed1
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=motion-subspace-seed1-%j.log

set -euo pipefail
variant="${1:-vicreg-binary16}"
if (( $# > 1 )); then
    echo "Pass at most one training variant." >&2
    exit 2
fi
case "$variant" in
    vicreg-binary16|vicreg-continuous16) ;;
    *) echo "Unknown training variant: $variant" >&2; exit 2 ;;
esac
epochs="${MOTION_EPOCHS:-5}"
if [[ ! "$epochs" =~ ^[1-9][0-9]*$ ]]; then
    echo "MOTION_EPOCHS must be a positive integer." >&2
    exit 2
fi
scratch_dir="/scratch/$USER"
scripts_dir="${SLURM_SUBMIT_DIR:?}"
repo_dir="${JEPA_REPO_DIR:-$scratch_dir/jepa_project/physical-representation-learning}"
python_bin="${JEPA_PYTHON:-$scratch_dir/fall26/jepa-env/bin/python}"
flow_python="$scratch_dir/fall26/flow-check-env/bin/python"
run_name="${variant}-seed1"
if [[ "$epochs" != 5 ]]; then
    run_name="$run_name-${epochs}ep"
fi
run_dir="${MOTION_RUN_DIR:-$scratch_dir/fall26/checkpoints/${run_name}-${SLURM_JOB_ID:?}}"
config="configs/train_activematter_fall26.yaml"
trainer="$scripts_dir/train_motion_seed1.py"

cd "$repo_dir"
if ! grep -q 'next_epoch.*epoch + 1' physics_jepa/train.py; then
    echo "Apply the project's vicreg-epoch-restart.patch before running." >&2
    exit 1
fi
export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-$scratch_dir/well}"
export WANDB_MODE=online
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_DIR="$run_dir"
export PYTHONHASHSEED=1
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Use the same window stride as the training dataset.
stride=$("$python_bin" -c 'import sys; from physics_jepa.utils.hydra import compose; cfg = compose(sys.argv[1]); print(cfg.dataset.get("offset") or cfg.dataset.num_frames)' "$config")
"$flow_python" -u "$trainer" cache --dataset-dir "$THE_WELL_DATA_DIR/active_matter" \
    --run-dir "$run_dir" --stride "$stride"
echo "Checkpoints and probe results: $run_dir"
exec "$python_bin" -u "$trainer" train --config "$config" --run-dir "$run_dir" \
    --variant "$variant" --epochs "$epochs"
