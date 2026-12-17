#!/bin/bash
#SBATCH --job-name=checkpoint-backup
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/slurm-%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ $(git rev-parse HEAD) == "${1:?Pass the submitted revision}" ]] || exit 1
shift
source scripts/env_setup.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
exec python -m dotenv run --no-override -- python -u scripts/active_matter/backfill_checkpoints.py "$@"
