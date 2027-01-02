#!/usr/bin/env bash
set -euo pipefail
# Compile freestanding 78 KB C99 -> WASM SIMD (v128) inference engine using zig cc.
# Zero libc, zero ONNX Runtime, zero external dependencies.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$SCRIPT_DIR/liltts_v76.wasm}"

zig cc -target wasm32-freestanding -O3 -msimd128 -nostdlib \
  -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--gc-sections \
  -Wl,--initial-memory=16777216 -Wl,--max-memory=268435456 \
  -I"$SCRIPT_DIR" \
  -o "$OUT" "$SCRIPT_DIR/liltts_v76.c"

ls -lh "$OUT"
