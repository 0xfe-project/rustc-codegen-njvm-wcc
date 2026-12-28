#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CG_NJVM="$ROOT/target/release/librustc_codegen_njvm.so"
OUT="/tmp/cg_njvm_unwind_showcase"

for OPT in 0 1 2; do
  NJVM_OPT_LEVEL="$OPT" rustc +nightly     -Z codegen-backend="$CG_NJVM"     -C panic=unwind     "$ROOT/e2e/unwind-showcase/main.rs"     -o "$OUT"
  printf "[cg_njvm O%s] " "$OPT"
  "$OUT"
done
rm -f "$OUT"
