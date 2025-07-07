#!/usr/bin/env bash
# Quick smoke experiment: runs the default config end-to-end.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/run_experiment.py --config configs/default.yaml --max-examples 4
