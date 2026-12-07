#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
SDK_ROOT="${UNITREE_SDK_ROOT:-$HOME/unitree_sdk2}"
SDK_ARCH="$(uname -m)"
OUTPUT="${R1_CPP_OUTPUT:-$PROJECT_ROOT/not_for_commit/r1_deploy/bin}"
mkdir -p "$OUTPUT"
for name in r1_realtime_bridge r1_mode_rpc; do
  g++ -std=c++17 -O2 -pthread \
    "$PROJECT_ROOT/holomotion/src/deployment/cpp/$name.cpp" \
    -I"$SDK_ROOT/include" -I"$SDK_ROOT/thirdparty/include" \
    -I"$SDK_ROOT/thirdparty/include/ddscxx" \
    -L"$SDK_ROOT/lib/$SDK_ARCH" -L"$SDK_ROOT/thirdparty/lib/$SDK_ARCH" \
    -lunitree_sdk2 -lddscxx -lddsc -lpthread \
    -Wl,-rpath,"$SDK_ROOT/thirdparty/lib/$SDK_ARCH" -o "$OUTPUT/$name"
done
"$OUTPUT/r1_mode_rpc" --self-test
