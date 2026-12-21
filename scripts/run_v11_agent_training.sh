#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source train.env >/dev/null
test -x "$Train_CONDA_PREFIX/bin/python"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PATH="$Train_CONDA_PREFIX/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=4
unset HOLOMOTION_XMIMIC_JAX
if [[ $# == 0 ]]; then set -- run; fi
exec "$Train_CONDA_PREFIX/bin/python" -u -m holomotion.src.agent.run "$@"
