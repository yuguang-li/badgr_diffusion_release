#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if (( $# == 0 )); then
    python -m pip install -r requirements.txt
elif (( $# != 1 )) || [[ $1 != --rebuild && $1 != --submodules-only ]]; then
    echo "Usage: bash install.sh [--rebuild]" >&2
    exit 2
fi

# Theseus compiles its sparse solver only when PyTorch can see a GPU.
python - <<'PY'
from pathlib import Path

import torch

if torch.cuda.is_available():
    from torch.utils.cpp_extension import CUDA_HOME
    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
        raise SystemExit(f"Install the CUDA {torch.version.cuda} toolkit and set CUDA_HOME to its location.")
    print("Building Theseus for", torch.cuda.get_device_name())
else:
    print("No GPU detected. Rerun bash install.sh --rebuild on a GPU host before GPU training.")
PY

# Build against the active PyTorch. CPU and CUDA builds share a version, so
# bypass cached wheels and reinstall only these two packages.
python -m pip install --no-build-isolation --no-cache-dir --force-reinstall --no-deps \
    "theseus-ai @ git+https://github.com/yuguang-li/theseus-ai.git@cc93d10610bb9afb8386a46eeabcfa8d4118d269" \
    "torchinterp1d @ git+https://github.com/aliutkus/torchinterp1d.git@4e7533dce96edf4aa4549bc75cf532d9e782befb"
python - <<'PY'
import inspect
import torch
import theseus
from torchinterp1d import interp1d

if "post_delta_fn" not in inspect.signature(theseus.LevenbergMarquardt).parameters:
    raise SystemExit(f"Expected yuguang-li/theseus-ai with post_delta_fn. Python loaded {theseus.__file__}")
if torch.cuda.is_available():
    from theseus.extlib import cusolver_lu_solver, mat_mult
PY
if (( $# == 0 )); then
    python -m pip check
fi
