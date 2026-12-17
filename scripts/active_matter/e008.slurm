#!/bin/bash
#SBATCH --job-name=e008
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/slurm-%x-%j.out
#SBATCH --requeue
#SBATCH --open-mode=append

# The reference trainer cannot resume, so a requeued job starts training again from the beginning.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
exec bash scripts/active_matter/run_e008.sh --worker "$@"
