#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p examples_output
uv run python examples/bounded_replay.py | tee examples_output/bounded_replay.stdout.txt
