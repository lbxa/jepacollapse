#!/bin/bash
# E008: reference JEPA with run-level contrastive terms, one A100.
#   --check   parse the run file and print its settings (no data, GPU or credentials)
#   --smoke   40 micro-batches (3 optimizer updates) in the current GPU session: no W&B, uploads or evaluation.
#             Prints each loss term's
#             share of the first loss, to check the InfoNCE weight before the full run.
#   --submit  submit the full run to Slurm. Commit the code and run file first.
set -euo pipefail

config=configs/e008/contrastive-b64-seed1.yaml
action=${1:-}
case "$action" in
    --check|--smoke|--submit) ;;
    --worker) revision=${2:?Missing submission revision} ;;
    *) echo "Usage: bash $0 --check|--smoke|--submit" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."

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
        python -m physics_jepa.train_contrastive "$config" train.num_epochs=1 +train.steps=40 +train.val_steps=5 \
            train.wandb=false +embeddings_bucket=null results_path=null out_path=agent_space/e008-smoke ;;
    --submit)
        python -m eval.environment
        # Burst Jupyter sets NONE and requests a login environment on the compute node, as in the E004/E005 launcher.
        unset SLURM_EXPORT_ENV SLURM_GET_USER_ENV SLURM_DEPENDENCY SBATCH_DEPENDENCY SBATCH_WAIT
        sbatch --export=ALL scripts/active_matter/e008.slurm "$(git rev-parse HEAD)" ;;
    --worker)
        python -m eval.environment
        exec python -m physics_jepa.train_contrastive "$config" ;;
esac
