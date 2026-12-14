#!/bin/bash
# Source this from Bash for interactive training, export and scoring.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || return 1
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

# On Burst, active_matter/ is directly under the user's scratch directory.
export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-/scratch/$USER}"
