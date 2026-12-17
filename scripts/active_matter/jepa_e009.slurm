#!/bin/bash
#SBATCH --job-name=jepa-e009
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=1-12:00:00
#SBATCH --output=/scratch/%u/slurm-%x-%j.out
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
revision=${1:?Pass the approved Git revision}
config=configs/e009/jepa-seed1.yaml
if [[ $(git rev-parse HEAD) != "$revision" ]]; then
    echo "E009 checkout differs from the submitted revision $revision" >&2
    exit 1
fi
dirty=$(git status --porcelain -- "$config" index/E009/run.py physics_jepa physics_hjepa \
    regularizers eval scripts/active_matter/jepa_e009.slurm scripts/env_setup.sh uv.lock pyproject.toml)
if [[ -n $dirty ]]; then
    echo "E009 training files have local changes" >&2
    exit 1
fi

source scripts/env_setup.sh
job=${SLURM_JOB_ID:?Expected a Slurm allocation}
output="/scratch/$USER/jepacollapse/E009/$job"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export WANDB_ENTITY="${WANDB_ENTITY:-noga-nyu}"
export WANDB_PROJECT="${WANDB_PROJECT:-JEPA-anti-collapse}"
export WANDB_RUN_GROUP="jepa-e009" WANDB_RUN_ID="jepa-e009-$job-seed1"
export WANDB_DIR="$output" WANDB_RESUME=allow
echo "E009 job $job at $revision, output $output"
exec .venv/bin/python -u -m index.E009.run "$config" --train "$output"
