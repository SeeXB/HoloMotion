#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
if [[ -f "$PROJECT_ROOT/deployment/r1/board.env" ]]; then
  source "$PROJECT_ROOT/deployment/r1/board.env"
fi
PYTHON="${R1_DEPLOY_PYTHON:-$PROJECT_ROOT/.venv-r1-standalone/bin/python}"
export HOLOMOTION_ORT_THREADS="${HOLOMOTION_ORT_THREADS:-1}"
export OMP_NUM_THREADS="$HOLOMOTION_ORT_THREADS"
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_ROOT"
exec "$PYTHON" -m holomotion.src.deployment.r1_launcher "$@"
