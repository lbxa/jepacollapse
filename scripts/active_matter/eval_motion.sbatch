#!/bin/bash
#SBATCH --job-name=motion-eval
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/motion-eval-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
case "${1:-continuous16}" in
    best) run=vicreg-motion-seed1-55179 ;;
    continuous16) run=vicreg-continuous16-seed1-8ep-56780 ;;
    *) echo "Choose best or continuous16" >&2; exit 2 ;;
esac
export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-/scratch/$USER/well}"
export WANDB_ENTITY=noga-nyu WANDB_PROJECT=JEPA-anti-collapse WANDB_MODE=online
export OMP_NUM_THREADS=4
exec .venv/bin/python -u -m scripts.active_matter.eval_e007 --motion "/scratch/$USER/fall26/checkpoints/$run"
