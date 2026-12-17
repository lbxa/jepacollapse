#!/bin/bash
# E008: reference JEPA with run-level contrastive terms, one A100.
#   --check  [RUN_FILE]         parse the run file and print its settings (no data, GPU or credentials)
#   --smoke  [RUN_FILE]         40 training and 5 validation micro-batches (3 optimizer updates) in the current
#                               GPU session, without W&B, uploads or evaluation. Prints each loss term's share of
#                               the first loss.
#   --submit [RUN_FILE] [TIME]  submit a full run to Slurm with time limit TIME (default 08:00:00).
#                               Commit the code and run file first.
# RUN_FILE defaults to the five-epoch seed-1 run.
set -euo pipefail

default_config=configs/e008/contrastive-b64-seed1.yaml
action=${1:-}
case "$action" in
    --check|--smoke) config=${2:-$default_config} ;;
    --submit) config=${2:-$default_config}; time_limit=${3:-08:00:00} ;;
    --worker) revision=${2:?Missing submission revision}; config=${3:?Missing run file} ;;
    *) echo "Usage: bash $0 --check|--smoke [RUN_FILE] | --submit [RUN_FILE] [TIME]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
if [[ $config != configs/e008/*.yaml || ! -f $config ]]; then
    echo "Expected an E008 run file under configs/e008/, got $config" >&2
    exit 2
fi

if [[ $action == --submit || $action == --worker ]]; then
    commit=$(git rev-parse HEAD)
    if [[ $action == --worker && $revision != "$commit" ]]; then
        echo "The E008 checkout changed after submission." >&2
        exit 1
    fi
    dirty=$(git status --porcelain -- physics_jepa regularizers eval pyproject.toml uv.lock scripts/env_setup.sh \
        scripts/active_matter/{run_e008.sh,e008.slurm} "$config")
    if [[ -n $dirty ]]; then
        echo "Commit the training code, launchers and run file first." >&2
        exit 1
    fi
fi

source scripts/env_setup.sh
case "$action" in
    --check)
        python -c "from physics_jepa.utils.hydra import compose; from physics_jepa.train_contrastive import parse_settings; print(parse_settings(compose('$config')))" ;;
    --smoke)
        python -m eval.environment
        python -m physics_jepa.train_contrastive "$config" train.num_epochs=1 +smoke.train_batches=40 +smoke.val_batches=5 \
            train.wandb=false +embeddings_bucket=null results_path=null out_path=agent_space/e008-smoke ;;
    --submit)
        python -m eval.environment
        # Burst Jupyter sets NONE and requests a login environment on the compute node, as in the E004/E005 launcher.
        unset SLURM_EXPORT_ENV SLURM_GET_USER_ENV SLURM_DEPENDENCY SBATCH_DEPENDENCY SBATCH_WAIT
        sbatch --export=ALL --time="$time_limit" scripts/active_matter/e008.slurm "$(git rev-parse HEAD)" "$config" ;;
    --worker)
        python -m eval.environment
        exec python -m physics_jepa.train_contrastive "$config" ;;
esac
