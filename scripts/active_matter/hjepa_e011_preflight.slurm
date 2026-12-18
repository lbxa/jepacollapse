#!/bin/bash
#SBATCH --job-name=e011-preflight
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/%u/slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
revision=$(git rev-parse HEAD)
if [[ $revision != "${1:?Pass the submission revision}" || -n $(git status --porcelain) ]]; then
    echo "E011 preflight requires the clean submission revision." >&2
    exit 1
fi
echo "E011 preflight $SLURM_JOB_ID at $revision"
source scripts/env_setup.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
exec .venv/bin/python -u -m index.E011.preflight
