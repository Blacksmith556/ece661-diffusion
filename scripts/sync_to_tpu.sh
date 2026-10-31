#!/usr/bin/env bash
# Copy the repo (no venv/data/checkpoints) to a TPU VM alias from ~/.ssh/ece661_config, e.g.
#   bash scripts/sync_to_tpu.sh ece661-1a2b3c4d
set -euo pipefail
HOST="$1"
cd "$(dirname "$0")/.."
tar --exclude=.venv --exclude=data --exclude=checkpoints --exclude=samples --exclude=runs --exclude=.git \
    --exclude=__pycache__ --exclude=.pytest_cache --exclude=.env -czf - . | \
  ssh -F ~/.ssh/ece661_config "$HOST" 'mkdir -p ~/ece661-diffusion && tar -xzf - -C ~/ece661-diffusion && echo synced'
