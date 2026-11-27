#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
analises="$(cd "$here/.." && pwd)"
export UV_PYTHON_INSTALL_DIR="$analises/.uv-python" UV_CACHE_DIR="$analises/.uv-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONHASHSEED=221119
cd "$here"
exec uv run --offline --no-project --python 3.12.16 --with-requirements requirements.lock python -B "$@"
