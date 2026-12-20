#!/bin/bash
# Resolve the same experiment list at submission and on each Burst worker.
set -euo pipefail

action=run
if [[ ${1:-} == --submit || ${1:-} == --test-only ]]; then
    action=$1
    shift
    # Burst Jupyter sets NONE and requests a login environment on the compute node.
    unset SLURM_EXPORT_ENV SLURM_GET_USER_ENV
    options=(--export=ALL)
    if [[ "$action" == --test-only ]]; then options+=(--test-only); fi
fi

mode=${1:?Expected smoke, rapid or standard followed by experiment names}
shift
python=.venv/bin/python
if [[ ! -x "$python" ]]; then
    echo "Submit from the repository root after running uv sync --locked." >&2
    exit 1
fi
"$python" -m eval.environment
case "$mode" in
    smoke)
        if [[ "$action" != run ]]; then
            (( $# == 0 )) || { echo "Smoke takes no experiment names." >&2; exit 2; }
            exec sbatch "${options[@]}" scripts/active_matter/hjepa_smoke.slurm
        fi
        config=configs/hjepa_smoke.yaml ;;
    # Job 77881 took up to 37.5 min training + 6.7 min evaluating on A100.
    # Allow for a second full pass at initialization (6.5 min in array 82998).
    rapid) directory=configs/e001/rapid; minutes=75 ;;
    # Keep the original mode for existing job directories and W&B IDs.
    standard|screen) directory=configs/e001/standard; minutes=480 ;;
    *) echo "Expected smoke, rapid or standard." >&2; exit 2 ;;
esac
scratch=${HJEPA_SCRATCH:-/scratch/$USER}
original_id=
if [[ ${1:-} == --resume ]]; then
    if [[ "$mode" == smoke || $# != 2 || ! ${2:-} =~ ^[0-9]+$ ]]; then
        echo "Usage: $mode --resume ORIGINAL_JOB_ID" >&2
        exit 2
    fi
    original_id=$2
    if [[ $mode == standard && ! -e "$scratch/jepacollapse/standard/$original_id" &&
          -f "$scratch/jepacollapse/screen/$original_id/experiments.txt" ]]; then
        mode=screen
    fi
    plan="$scratch/jepacollapse/$mode/$original_id/experiments.txt"
    [[ -s "$plan" ]] || { echo "No saved experiment list at $plan" >&2; exit 1; }
    set --
    while IFS= read -r experiment; do
        set -- "$@" "$experiment"
    done < "$plan"
elif [[ $mode == smoke ]]; then
    [[ $# == 1 && $1 == l1-w2s2c11_l2-w1s2c6 ]] || { echo "Unexpected smoke experiment." >&2; exit 2; }
elif [[ $# == 1 && $1 == --all ]]; then
    set --
    for file in "$directory"/*.yaml; do
        label=${file##*/}
        set -- "$@" "${label%.yaml}"
    done
elif [[ "$mode" == rapid && $# == 0 ]]; then
    set -- l1-w2s2c3_l2-w1s2c3 l1-w2s2c3_l2-w1s2c6 \
        l1-w2s2c11_l2-w1s2c3 l1-w2s2c11_l2-w1s2c6
fi
if (( $# == 0 )); then
    echo "Specify at least one experiment name from $directory/." >&2
    exit 2
fi
seen=" "
for label in "$@"; do
    if [[ $mode != smoke && ( ! "$label" =~ ^[a-z0-9_-]+$ || ! -f "$directory/$label.yaml" ) ]]; then
        echo "Unknown experiment: $label. See $directory/." >&2
        exit 2
    fi
    if [[ "$seen" == *" $label "* ]]; then
        echo "Repeated experiment: $label" >&2
        exit 2
    fi
    seen+="$label "
done

if [[ "$action" == run ]]; then
    : "${SLURM_JOB_ID:?Use --submit or --test-only from the repository root}"
    original_id=${original_id:-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}
fi
job="$scratch/jepacollapse/$mode/$original_id"
results="$job/results.tsv"
if [[ $mode == standard || $mode == screen ]]; then results="$PWD/results.tsv"; fi

experiment_finished() {
    [[ -f "$results" ]] && awk -F '\t' -v id="hjepa-$mode-$1-$original_id" '
        $1 == id && ($6 == "completed" || $6 == "collapsed") { done = 1 }
        END { exit !done }
    ' "$results"
}

# Keep the original indices when retrying only unfinished experiments.
labels=("$@")
if [[ "$action" != run || ( "$mode" != smoke && -z ${SLURM_ARRAY_TASK_ID:-} ) ]]; then
    pending=()
    for index in "${!labels[@]}"; do
        if [[ -z "$original_id" ]] || ! experiment_finished "${labels[$index]}"; then
            pending+=("$index")
        fi
    done
fi
if [[ "$action" != run ]]; then
    (( ${#pending[@]} )) || { echo "All experiments finished for $job"; exit 0; }
    indices=$(IFS=,; echo "${pending[*]}")
    if [[ -n "$original_id" ]]; then set -- --resume "$original_id"; fi
    exec sbatch "${options[@]}" --job-name="hjepa-$mode" --time="$minutes" \
        --array="$indices" --output='/scratch/%u/slurm-%x-%A_%a.out' \
        scripts/active_matter/hjepa_e001.slurm "$mode" "$@"
fi

source scripts/env_setup.sh
data=$(cd "$THE_WELL_DATA_DIR" && pwd -P)
if [[ "$mode" != smoke ]]; then
    if [[ -z ${SLURM_ARRAY_TASK_ID:-} && $# -gt 1 ]]; then
        # Respect explicit overrides for older serial sbatch submissions.
        available=480
        if [[ -n ${SLURM_JOB_END_TIME:-} && -n ${SLURM_JOB_START_TIME:-} ]]; then
            available=$(( (SLURM_JOB_END_TIME - SLURM_JOB_START_TIME) / 60 ))
        fi
        required=$(( ${#pending[@]} * minutes ))
        if (( required > available )); then
            echo "Serial plan needs $required minutes. Use run_hjepa.sh --submit $mode with the same arguments." >&2
            exit 2
        fi
    fi
    mkdir -p "$job"
    # Tasks may start in any order. Serialize only the shared plan, never training.
    (
        flock 9
        plan="$job/experiments.txt"
        if [[ -f "$plan" ]]; then
            printf '%s\n' "$@" | cmp -s - "$plan" || { echo "Experiment list changed for $job" >&2; exit 1; }
        else
            printf '%s\n' "$@" > "$plan.tmp"
            mv "$plan.tmp" "$plan"
        fi
    ) 9>"$job/.lock"
    if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
        set -- "${labels[$SLURM_ARRAY_TASK_ID]:?Array index outside the experiment list}"
    fi
    export WANDB_RESUME=allow
fi
export THE_WELL_DATA_DIR="$data"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export WANDB_ENTITY="${WANDB_ENTITY:-noga-nyu}"
export WANDB_PROJECT="${WANDB_PROJECT:-JEPA-anti-collapse}"
export WANDB_RUN_GROUP="hjepa-$mode-$original_id"

shopt -s nullglob
for split in train valid test; do
    shards=("$data/active_matter/data/$split"/*.h5 "$data/active_matter/data/$split"/*.hdf5)
    if (( ${#shards[@]} == 0 )); then
        echo "Missing Active Matter shards under $data/active_matter/data/$split" >&2
        exit 1
    fi
    if [[ "$mode" == smoke ]]; then
        # Keep all three splits disjoint. Score only this job's small dataset.
        subset="$job/subset/active_matter/data/$split"
        mkdir -p "$subset"
        ln -s "${shards[0]}" "$subset/"
        if (( ${#shards[@]} > 1 )); then
            ln -s "${shards[${#shards[@]}-1]}" "$subset/"
        fi
    fi
done

extra=("results_path=$results")
if [[ "$mode" == smoke ]]; then
    export THE_WELL_DATA_DIR="$job/subset"
else
    extra+=(+train.restart_every=50)
fi

echo "Active Matter: $THE_WELL_DATA_DIR/active_matter/data"
echo "Results: $results"
for label in "$@"; do
    if [[ $mode != smoke ]]; then config="$directory/$label.yaml"; fi
    output="$job/$label"
    mkdir -p "$output"
    if [[ "$mode" != smoke ]]; then
        exec 9>"$output/.lock"
        flock -n 9 || { echo "Another attempt is running in $output." >&2; exit 1; }
    fi
    export WANDB_DIR="$output"
    export WANDB_RUN_ID="hjepa-$mode-$label-$original_id"
    export WANDB_NAME="$WANDB_RUN_ID"
    # A completed result is durable even if the node died before the shell regained control.
    if [[ "$mode" != smoke ]] && experiment_finished "$label"; then
        echo "Skipping finished experiment $label"
        continue
    fi
    echo "Starting $label in $output"
    "$python" -u -m physics_hjepa.train_hjepa "$config" \
        "out_path=$output" "+run_id=$WANDB_RUN_ID" "${extra[@]}"
    if [[ "$mode" == smoke ]]; then
        probes=("$output"/probes/*/embeddings.npz)
        initial=("$output"/probes/*/collapse_0.npz)
        diagnostics=("$output"/probes/*/collapse_[1-9]*.npz)
        if [[ ! -s "$output/model.pt" || ! -s "$results" || ${#probes[@]} != 1 ||
              ${#initial[@]} != 1 || ${#diagnostics[@]} != 1 ]]; then
            echo "Smoke check failed. Inspect the checkpoint, eligibility and diagnostics under $output." >&2
            exit 1
        fi
    fi
    echo "Finished $label"
done
