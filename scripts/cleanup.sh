#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
git_dir=$(git rev-parse --absolute-git-dir)

# Only remove the environment that setup created for this checkout.
marker=.venv/.codex-worktree
if [[ -L .venv || -L "$marker" || ! -f "$marker" || "$(<"$marker")" != "$git_dir" ]]; then
    exit 0
fi

tracked=$(git ls-files -- .venv)
if [[ -z "$tracked" ]]; then
    rm -rf -- .venv
fi
