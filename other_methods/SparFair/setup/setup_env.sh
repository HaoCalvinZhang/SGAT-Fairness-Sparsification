#!/usr/bin/env bash
# Mirrors EDSparse/setup/setup_env.sh so SparFair runs in the same stack.
set -euo pipefail

ENV_PATH="${1:-.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"

if command -v uv >/dev/null 2>&1; then
  uv venv "${ENV_PATH}" --python 3.12
  source "${ENV_PATH}/bin/activate"
  pip_install() { uv pip install "$@"; }
else
  if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Python 3.12 is required (set PYTHON_BIN if it has a nonstandard name)."
    exit 1
  fi
  "${PYTHON_BIN}" -m venv "${ENV_PATH}"
  source "${ENV_PATH}/bin/activate"
  python -m pip install --upgrade pip
  pip_install() { python -m pip install "$@"; }
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected: installing PyTorch 2.5.1 for CUDA 12.4."
  pip_install \
    torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124
  pip_install \
    pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
    --find-links https://data.pyg.org/whl/torch-2.5.1+cu124.html
else
  echo "No NVIDIA GPU detected: installing the platform PyTorch build."
  pip_install torch==2.5.1
  if [[ "$(uname -s)" == "Linux" ]]; then
    pip_install \
      pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
      --find-links https://data.pyg.org/whl/torch-2.5.1+cpu.html || \
      echo "Optional PyG extensions unavailable; SparFair's native sampler covers this."
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pip_install -e "${SCRIPT_DIR}[dev]"

python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
python -c "import torch_geometric; print('torch-geometric:', torch_geometric.__version__)"
python -c "import sparfair; print('sparfair:', sparfair.__version__)"

echo "Environment ready. Activate it with: source ${ENV_PATH}/bin/activate"
