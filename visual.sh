#!/usr/bin/env bash
# Run in the allocated py312 session. The server binds to loopback.
# Example: ./visual.sh --port 8765 --device cuda
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
echo 'Open / for live training or /demo/ for the recorded GPU runs at the printed address.'
exec "${PYTHON:-python}" -m src serve "$@"
