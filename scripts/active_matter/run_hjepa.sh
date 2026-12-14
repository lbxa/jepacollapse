#!/bin/bash
# Shared by the smoke test and the ordered one-GPU screen.
set -euo pipefail

mode=${1:?Expected smoke, rapid or screen followed by experiment names}
shift
case "$mode" in
    smoke|rapid) config=configs/train_hjepa_rapid.yaml ;;
    screen) config=configs/train_hjepa_screen.yaml ;;
    *) echo "Expected smoke, rapid or screen." >&2; exit 2 ;;
esac
scratch=${HJEPA_SCRATCH:-/scratch/$USER}
original_id=${SLURM_JOB_ID:?Missing Slurm job ID}
if [[ ${1:-} == --resume ]]; then
    if [[ "$mode" == smoke || $# != 2 || ! ${2:-} =~ ^[0-9]+$ ]]; then
        echo "Usage: $mode --resume ORIGINAL_JOB_ID" >&2
        exit 2
    fi
    original_id=$2
    plan="$scratch/jepacollapse/$mode/$original_id/experiments.txt"
    [[ -s "$plan" ]] || { echo "No saved experiment list at $plan" >&2; exit 1; }
    set --
    while IFS= read -r experiment; do
        set -- "$@" "$experiment"
    done < "$plan"
fi
if (( $# == 0 )); then
    echo "Specify at least one experiment name from configs/screen/." >&2
    exit 2
fi
seen=" "
for label in "$@"; do
    if [[ ! "$label" =~ ^[a-z0-9_-]+$ || ! -f "configs/screen/$label.yaml" ]]; then
        echo "Unknown experiment: $label. See configs/screen/." >&2
        exit 2
    fi
    if [[ "$seen" == *" $label "* ]]; then
        echo "Repeated experiment: $label" >&2
        exit 2
    fi
    seen+="$label "
done

python=.venv/bin/python
if [[ ! -x "$python" || ! -f "$config" ]]; then
    echo "Submit from the repository root after running uv sync --locked." >&2
    exit 1
fi
source scripts/env_setup.sh
data=$(cd "$THE_WELL_DATA_DIR" && pwd -P)
job="$scratch/jepacollapse/$mode/$original_id"
if [[ "$mode" != smoke ]]; then
    mkdir -p "$job"
    exec 9>"$job/.lock"
    flock -n 9 || { echo "Cannot lock $job. Check for another running attempt." >&2; exit 1; }
    plan="$job/experiments.txt"
    if [[ -f "$plan" ]]; then
        printf '%s\n' "$@" | cmp -s - "$plan" || { echo "Experiment list changed for $job" >&2; exit 1; }
    else
        printf '%s\n' "$@" > "$plan.tmp"
        mv "$plan.tmp" "$plan"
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

results="$PWD/results.tsv"
if [[ "$mode" != screen ]]; then
    results="$job/results.tsv"
fi
extra=("results_path=$results")
if [[ "$mode" == smoke ]]; then
    export THE_WELL_DATA_DIR="$job/subset"
    extra+=(train.num_epochs=1 train.warmup_epochs=0 dataset.offset=32 train.wandb=false)
else
    extra+=(+train.restart_every=50)
fi

echo "Active Matter: $THE_WELL_DATA_DIR/active_matter/data"
echo "Results: $results"
for label in "$@"; do
    output="$job/$label"
    mkdir -p "$output"
    export WANDB_DIR="$output"
    export WANDB_RUN_ID="hjepa-$mode-$label-$original_id"
    export WANDB_NAME="$WANDB_RUN_ID"
    # A completed result is durable even if the node died before the shell regained control.
    if [[ "$mode" != smoke && -f "$results" ]] && awk -F '\t' -v id="$WANDB_RUN_ID" '
        $1 == id && ($6 == "completed" || $6 == "collapsed") { done = 1 }
        END { exit !done }
    ' "$results"; then
        echo "Skipping finished experiment $label"
        continue
    fi
    echo "Starting $label in $output"
    "$python" -u -m physics_hjepa.train_hjepa "$config" "screen=$label" \
        "out_path=$output" "+run_id=$WANDB_RUN_ID" "${extra[@]}"
    if [[ "$mode" == smoke ]]; then
        probes=("$output"/probes/*/embeddings.npz)
        diagnostics=("$output"/probes/*/collapse_*.npz)
        if [[ ! -s "$output/model.pt" || ! -s "$results" || ${#probes[@]} != 1 || ${#diagnostics[@]} != 1 ]]; then
            echo "Smoke check failed. Inspect the checkpoint, eligibility and diagnostics under $output." >&2
            exit 1
        fi
    fi
    echo "Finished $label"
done
