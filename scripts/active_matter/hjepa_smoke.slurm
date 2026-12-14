#!/bin/bash
#SBATCH --job-name=hjepa-smoke
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/slurm-%x-%j.out
#SBATCH --no-requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
exec bash scripts/active_matter/run_hjepa.sh smoke l1-w2s2c11_l2-w1s2c6
