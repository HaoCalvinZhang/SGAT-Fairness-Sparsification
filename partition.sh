#!/usr/bin/env bash
# Fit three balanced parts on Karate Club, with fairness and an optional teacher.
# Example: ./partition.sh --parts 4 --teacher-steps 8 --epochs 40
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m src run --task partition --graph karate --epochs 12 --trace full "$@"
