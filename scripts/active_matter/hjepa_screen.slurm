#!/bin/bash
#SBATCH --job-name=hjepa-screen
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

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
# run_hjepa.sh --submit requests one task per experiment and a shorter limit for rapid.
if (( $# == 0 )); then set -- rapid; fi
exec bash scripts/active_matter/run_hjepa.sh "$@"
