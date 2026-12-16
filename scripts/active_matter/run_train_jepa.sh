#!/bin/bash
source "$(dirname "$0")/../env_setup.sh"

python -m eval.environment || exit 1
torchrun --nproc_per_node=8 --standalone \
    -m physics_jepa.train_jepa \
    configs/train_activematter_small.yaml \
    "$@"
