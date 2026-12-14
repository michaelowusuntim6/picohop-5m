#!/usr/bin/env bash
# Configure and build all C++17 binaries into ./bin
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --parallel 4

echo "PicoHop-5M C++ binaries built in ${ROOT_DIR}/bin"
