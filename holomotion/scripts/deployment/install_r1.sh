#!/usr/bin/env bash
# Install dependencies and build helpers only; never connect to robot DDS.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
BASE_PYTHON="${R1_BASE_PYTHON:-python3.10}"
DEPLOY_ENV="$PROJECT_ROOT/.venv-r1-standalone"
"$BASE_PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), "Python >= 3.10 required"'
"$BASE_PYTHON" -m venv "$DEPLOY_ENV"
"$DEPLOY_ENV/bin/python" -m pip install -r "$SCRIPT_DIR/requirements-r1-deploy.txt"
bash "$SCRIPT_DIR/build_r1_cpp.sh"
echo "Dependencies and C++ helpers installed. Run run_r1_003.sh --check next."
