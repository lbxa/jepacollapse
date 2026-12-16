#!/bin/bash
# Each array index identifies one seed and architecture, including on a sparse retry.
set -euo pipefail

action=${1:-}
case "$action" in
    --plan|--test-only|--submit) shift ;;
    --worker)
        revision=${2:?Missing submission revision}
        set -- "${SLURM_ARRAY_TASK_ID:?Missing Slurm task index}" ;;
    *) echo "Usage: bash $0 --plan|--test-only|--submit [TASK ...]" >&2; exit 2 ;;
esac

(( $# )) || set -- 0 1 2 3 4 5 6 7
seen=" "
for task in "$@"; do
    if [[ ! $task =~ ^[0-7]$ || $seen == *" $task "* ]]; then
        echo "Invalid or duplicate E004/E005 task: $task" >&2
        exit 2
    fi
    seen+="$task "
done

# A worker needs the shared code and its own YAML. Edits to another run cannot stop it.
if [[ $action != --plan ]]; then
    commit=$(git rev-parse HEAD)
    if [[ $action == --worker && $revision != "$commit" ]]; then
        echo "The E004/E005 checkout changed after submission." >&2
        exit 1
    fi
    dirty=$(git status --porcelain -- physics_hjepa physics_jepa regularizers eval pyproject.toml uv.lock \
        scripts/env_setup.sh scripts/active_matter/{run_hjepa_e004_e005.sh,hjepa_e004_e005.slurm})
    if [[ -n $dirty ]]; then
        echo "Commit the shared training code and launchers first." >&2
        exit 1
    fi
fi

files=()
skipped=()
shopt -s nullglob
for task in "$@"; do
    matches=(configs/e004_e005/"$task"-*.yaml)
    if (( ${#matches[@]} != 1 )) || [[ ! -f ${matches[0]} ]]; then
        echo "Expected one run file for task $task, found ${#matches[@]}" >&2
        skipped+=("$task")
        continue
    fi
    if [[ $action != --plan ]]; then
        dirty=$(git status --porcelain -- "${matches[0]}")
        if [[ -n $dirty ]]; then
            echo "Task $task has uncommitted settings in ${matches[0]}." >&2
            skipped+=("$task")
            continue
        fi
    fi
    files+=("${matches[0]}")
done
(( ${#files[@]} )) || { echo "No runnable tasks." >&2; exit 1; }
if [[ $action == --plan ]]; then
    .venv/bin/python -m physics_hjepa.run --plan "${files[@]}"
    (( ${#skipped[@]} == 0 )) || exit 1
    exit 0
fi
if [[ $action != --worker ]]; then
    # Keep the original indices even when a file is broken or two runs would collide.
    eligible=$(.venv/bin/python -m physics_hjepa.run --ready-files "${files[@]}")
    ready=()
    for file in "${files[@]}"; do
        name=${file##*/}
        task=${name%%-*}
        if grep -Fxq -- "$file" <<< "$eligible"; then
            ready+=("$task")
            echo "Ready task $task: $file"
        else
            skipped+=("$task")
        fi
    done
    (( ${#ready[@]} )) || { echo "No runnable tasks." >&2; exit 1; }
    .venv/bin/python -m eval.environment
    unset SLURM_EXPORT_ENV SLURM_GET_USER_ENV SLURM_DEPENDENCY SBATCH_DEPENDENCY SBATCH_WAIT
    options=(--export=ALL --parsable)
    if [[ $action == --test-only ]]; then options+=(--test-only); fi
    indices=$(IFS=,; echo "${ready[*]}")
    sbatch "${options[@]}" --array="$indices" scripts/active_matter/hjepa_e004_e005.slurm "$commit"
    if (( ${#skipped[@]} )); then
        echo "Partial $action for tasks $indices. Skipped tasks: ${skipped[*]}. Retry only those indices." >&2
        exit 3
    fi
    exit 0
fi

source scripts/env_setup.sh
array=${SLURM_ARRAY_JOB_ID:?Missing Slurm array ID}
root="${HJEPA_SCRATCH:-/scratch/$USER}/jepacollapse/E004-E005/$array"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export WANDB_ENTITY="${WANDB_ENTITY:-noga-nyu}"
export WANDB_PROJECT="${WANDB_PROJECT:-JEPA-anti-collapse}"
echo "Job ${SLURM_JOB_ID:?} at $revision, run file ${files[0]}"
exec .venv/bin/python -u -m physics_hjepa.run "${files[0]}" --root "$root" --group "hjepa-e004-e005-$array"
