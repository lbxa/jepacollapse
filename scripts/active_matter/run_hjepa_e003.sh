#!/bin/bash
# Submit E003 screens and the restart check as independent Burst jobs.
set -euo pipefail

action=${1:-}
if [[ $# -lt 2 || -z $2 || ( $action != --submit && $action != --test-only && $action != --worker ) ]]; then
    echo "Usage: bash $0 --submit|--test-only ROOT [CASE ...]" >&2
    exit 2
fi
root=${2%/}
shift 2
[[ $root == /* ]] || root="$PWD/$root"
group=${root##*/}
if [[ ! $group =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]]; then
    echo "Use a unique E003 directory name such as e003-20261216." >&2
    exit 2
fi

revision=$(git rev-parse HEAD)
dirty=$(git status --porcelain -- physics_hjepa physics_jepa regularizers eval configs pyproject.toml uv.lock \
    'index/E003/*.py' \
    scripts/env_setup.sh scripts/active_matter/{run_hjepa_e003.sh,hjepa_e003.slurm})
if [[ -n $dirty ]]; then
    echo "Commit the E003 training code, configs and launchers before running." >&2
    exit 1
fi

finished() {
    if [[ $1 == restart ]]; then
        [[ -s $root/restart.json ]]
    else
        local results="$root/$1/results.tsv"
        [[ -f $results ]] && awk -F '\t' -v id="hjepa-e003-$group-$1" '
            $1 == id && ($6 == "completed" || $6 == "collapsed") { done = 1 }
            END { exit !done }
        ' "$results"
    fi
}

if [[ $action == --worker ]]; then
    : "${SLURM_JOB_ID:?Use --submit from the repository root}"
    if [[ $# != 2 || $2 != "$revision" ]]; then
        echo "The E003 checkout changed after submission." >&2
        exit 1
    fi
    label=$1
    case "$label" in
        baseline) set -- train.num_workers=0 train.prefetch_factor=null ;;
        workers4|restart) set -- ;;
        workers4-chunk32) set -- model.levels.0.encoder_batch_size=32 ;;
        workers4-no-checkpoint) set -- model.checkpoint_encoder=false ;;
        *) echo "Unknown E003 case $label" >&2; exit 2 ;;
    esac
    source scripts/env_setup.sh
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
    exec 9>"$root/.$label.lock"
    flock -n 9 || { echo "Another attempt is running for $label." >&2; exit 1; }
    if finished "$label"; then
        echo "Skipping finished E003 job $label."
        exit 0
    fi
    config=configs/train_hjepa_e003.yaml
    if [[ $label == restart ]]; then
        exec .venv/bin/python -u -m index.E003.check_restart "$config" "$root"
    fi
    output="$root/$label"
    mkdir -p "$output"
    export WANDB_ENTITY="${WANDB_ENTITY:-noga-nyu}"
    export WANDB_PROJECT="${WANDB_PROJECT:-JEPA-anti-collapse}"
    export WANDB_DIR="$output" WANDB_RESUME=allow WANDB_RUN_GROUP="hjepa-e003-$group"
    export WANDB_RUN_ID="$WANDB_RUN_GROUP-$label"
    export WANDB_NAME="$WANDB_RUN_ID"
    exec .venv/bin/python -u -m physics_hjepa.train_hjepa "$config" \
        "out_path=$output" "results_path=$output/results.tsv" "+run_id=$WANDB_RUN_ID" "$@"
fi

(( $# )) || set -- baseline workers4 workers4-chunk32 workers4-no-checkpoint restart
seen=" "
for label in "$@"; do
    case "$label" in
        baseline|workers4|workers4-chunk32|workers4-no-checkpoint|restart) ;;
        *) echo "Unknown E003 case $label" >&2; exit 2 ;;
    esac
    if [[ $seen == *" $label "* ]]; then
        echo "Repeated E003 case $label" >&2
        exit 2
    fi
    seen+="$label "
done

unset SLURM_EXPORT_ENV SLURM_GET_USER_ENV SBATCH_DEPENDENCY
.venv/bin/python -m eval.environment
options=(--export=ALL --parsable)
if [[ $action == --test-only ]]; then
    options+=(--test-only)
else
    mkdir -p "$root"
    exec 8>>"$root/jobs.tsv"
    flock 8
    if [[ ! -s $root/jobs.tsv ]]; then
        printf 'case\tjob_id\tgit_commit\n' >&8
    elif ! awk -F '\t' -v sha="$revision" 'NR > 1 && $3 != sha { exit 1 }' "$root/jobs.tsv"; then
        echo "This E003 directory belongs to a different revision. Use a fresh directory." >&2
        exit 1
    fi
fi

failed=0
for label in "$@"; do
    if finished "$label"; then
        echo "Skipping finished E003 job $label."
        continue
    fi
    limit=08:00:00
    if [[ $label == restart ]]; then limit=00:15:00; fi
    if result=$(sbatch "${options[@]}" --time="$limit" --job-name="e003-$label" \
        --output="$root/%x-%j.log" scripts/active_matter/hjepa_e003.slurm "$root" "$label" "$revision"); then
        job=${result%%;*}
        echo "$label $job"
    else
        job=FAILED
        failed=1
        echo "Submission failed for $label." >&2
    fi
    if [[ $action == --submit ]]; then
        printf '%s\t%s\t%s\n' "$label" "$job" "$revision" >&8
    fi
done
exit "$failed"
