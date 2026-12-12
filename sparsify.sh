#!/usr/bin/env bash
# Fit a fair sparsifier on Karate Club, keeping half the edges by default.
# Example: ./sparsify.sh --graph cora --method full --device cuda
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m src run --task sparse --graph karate --trace full "$@"
