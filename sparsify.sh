#!/usr/bin/env bash
# Fit a fair sparsifier on Karate Club, keeping half the edges by default.
# Example: ./sparsify.sh --graph blocks --budget 0.30 --epochs 40
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m src run --task sparse --graph karate --epochs 12 --trace full "$@"
