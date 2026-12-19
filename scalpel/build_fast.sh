#!/usr/bin/env bash
# Build the optional fast C GRU backend on Linux / macOS.
# The Python engine falls back to pure NumPy automatically if scalpel_fast.so is absent.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=native -ffast-math -shared -fPIC -o scalpel_fast.so scalpel_fast.c -lm
echo "built $(pwd)/scalpel_fast.so"
