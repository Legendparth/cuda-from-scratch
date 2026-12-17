#!/usr/bin/env bash
# Builds, runs the correctness tests, then the full benchmarks (CSV rows go to results/).
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
(cd build && ctest --output-on-failure)
./build/vector_add
./build/reduction
./build/transpose
./build/sgemm
./build/conv2d
