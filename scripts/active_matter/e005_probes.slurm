#!/bin/bash
#SBATCH --job-name=e005-probes
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/%u/slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ $(git rev-parse HEAD) == "${1:?Pass the submitted revision}" ]] || exit 1
source scripts/env_setup.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
root="/scratch/$USER/jepacollapse/E004-E005/81550"
exec .venv/bin/python -u -m index.E005.reprobe "$root" "$SLURM_ARRAY_TASK_ID"
