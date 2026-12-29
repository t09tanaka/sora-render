#!/usr/bin/env bash
# Linux: CUDA Toolkit >= 12, a C++20 host compiler, CMake >= 3.24, pkg-config,
# libpng-dev, libjpeg-dev and libjson-c-dev. Run on a GPU host to include device tests.
set -euo pipefail
cd "$(dirname "$0")/.."
build_dir=${BUILD_DIR:-build-cuda}
if ! command -v "${CUDACXX:-nvcc}" >/dev/null; then
    echo "CUDA Toolkit 12+ required. Add nvcc to PATH or set CUDACXX." >&2
    exit 1
fi
if ! command -v pkg-config >/dev/null || ! pkg-config --exists libpng libjpeg json-c; then
    echo "Install pkg-config, libpng-dev, libjpeg-dev and libjson-c-dev (Debian/Ubuntu)." >&2
    exit 1
fi
cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DSORA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDAARCHS:-80;86;89;90}" -DBUILD_TESTING=ON "$@"
cmake --build "$build_dir" --parallel "${JOBS:-2}"
ctest --test-dir "$build_dir" --output-on-failure
