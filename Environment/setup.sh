#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?Activate the target conda environment first}"
code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_HOME="$CONDA_PREFIX"
export CUDAToolkit_ROOT="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export CMAKE_BUILD_PARALLEL_LEVEL=2
unset CMAKE_ARGS

"$CONDA_PREFIX/bin/python" -m pip install -r "$code_dir/requirements.txt"

"$CONDA_PREFIX/bin/python" -m pip install --no-cache-dir --no-deps --no-binary=lightgbm --force-reinstall lightgbm==4.6.0 \
  --config-settings=cmake.define.USE_CUDA=ON \
  --config-settings=cmake.define.CUDAToolkit_ROOT="$CONDA_PREFIX"
