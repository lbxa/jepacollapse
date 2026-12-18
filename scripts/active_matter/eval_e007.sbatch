#!/bin/bash
#SBATCH --job-name=E007-eval
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --array=0-2%1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/E007-eval-%A-%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-/scratch/$USER/well}"
export WANDB_ENTITY=noga-nyu WANDB_PROJECT=JEPA-anti-collapse WANDB_MODE=online HF_HUB_OFFLINE=0
export OMP_NUM_THREADS=4
runs=(E007-no_reg-full-s1-81660-0 E007-sigreg-full-s1-81661-0 E007-svreg-full-s1-81659-0)
if (( $# )); then
    [[ $# == 1 && "$SLURM_ARRAY_TASK_COUNT" == 1 ]] || exit 2
    source_dir=$1
else
    source_dir="checkpoints/${runs[$SLURM_ARRAY_TASK_ID]}"
fi
exec .venv/bin/python -u -m scripts.active_matter.eval_e007 "$source_dir"
