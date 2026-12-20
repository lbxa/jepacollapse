#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
git_dir=$(git rev-parse --absolute-git-dir)
[[ -f pyproject.toml && -f uv.lock ]] || exit 0

export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
marker=.venv/.codex-worktree
if [[ -e .venv || -L .venv ]]; then
    if [[ -L .venv || -L "$marker" || ! -f "$marker" || "$(<"$marker")" != "$git_dir" ]]; then
        echo "Leaving existing .venv untouched." >&2
        exit 0
    fi
else
    # Mark ownership before installing so a failed sync can be retried.
    uv venv .venv
    printf '%s\n' "$git_dir" > "$marker"
fi

uv sync --locked
