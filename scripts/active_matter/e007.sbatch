#!/bin/bash
#SBATCH --job-name=E007
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --array=0-2%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/E007-%A-%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python_bin="${JEPA_PYTHON:-${VIRTUAL_ENV:-$PWD/.venv}/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  python_bin="/scratch/$USER/fall26/jepa-env/bin/python"
fi
export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-/scratch/$USER/well}"
export HF_HUB_OFFLINE=0 WANDB_MODE=online WANDB_ENTITY=noga-nyu
export WANDB_PROJECT=JEPA-anti-collapse WANDB_RUN_GROUP=E007
export WANDB_BASE_URL=https://api.wandb.ai
export PYTHONHASHSEED=1
variants=(no_reg sigreg svreg)
mode=${1:-}
set --
case "$mode" in
  "") variant=${variants[$SLURM_ARRAY_TASK_ID]} ;;
  sigreg-b8)
    [[ "$SLURM_ARRAY_TASK_ID" == 1 && "$SLURM_ARRAY_TASK_COUNT" == 1 ]] || exit 2
    variant=sigreg-b8 ;;
  svreg-gb8|svreg-gb8-30ep)
    [[ "$SLURM_ARRAY_TASK_ID" == 2 && "$SLURM_ARRAY_TASK_COUNT" == 1 ]] || exit 2
    variant=svreg
    epochs=2
    if [[ "$mode" == svreg-gb8-30ep ]]; then epochs=30; fi
    set -- train.batch_size=2 +train.target_global_batch_size=8 "train.num_epochs=$epochs" train.collapse_every=547
    ;;
  *) exit 2 ;;
esac
id="E007-${mode:-$variant}-full-s1-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
export WANDB_RUN_ID="$id"
export WANDB_DIR="$PWD/checkpoints/$id"
mkdir -p "$WANDB_DIR"
record="index/E007/$id.md"
{
  echo "# $id"
  echo "Commit $(git rev-parse HEAD), Slurm $SLURM_JOB_ID, seed 1, group E007"
  echo "Requested [W&B run](https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT/runs/$id)"
  echo "Log logs/E007-${SLURM_ARRAY_JOB_ID}-$SLURM_ARRAY_TASK_ID.log"
} > "$record"
trap 'echo "Exit code $? at $(date -u)" >> "$record"' EXIT
cat "$record"
"$python_bin" -m eval.environment
"$python_bin" -u -m scripts.active_matter.train_e007 "$variant" \
  "train.run_name=$id" "out_path=$WANDB_DIR" \
  "cache_path=$WANDB_DIR/cache" results_path=results.tsv "$@"
results=results.tsv
awk -F '\t' -v id="$id" 'NR==1 || $1==id {print} $1==id && $6=="completed" {ok=1} END {exit !ok}' \
    "$results" > "index/E007/$id.tsv"
