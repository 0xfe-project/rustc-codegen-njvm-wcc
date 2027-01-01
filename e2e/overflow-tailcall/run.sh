#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CG_NJVM="${CG_NJVM:-$ROOT/target/release/librustc_codegen_njvm.so}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

for LVL in 0 1 2; do
  if [ "$LVL" -eq 0 ]; then
    DBG_FLAG="-C debug-assertions=on"
  else
    DBG_FLAG="-C debug-assertions=off"
  fi
  NJVM_OPT_LEVEL="$LVL" rustc +nightly --edition=2024     -Z codegen-backend="$CG_NJVM"     --crate-type=bin -C panic=abort -C codegen-units=1     -C opt-level="$LVL" -C overflow-checks=on $DBG_FLAG     "$ROOT/e2e/overflow-tailcall/main.rs" -o "$WORK/test_O$LVL"
  OUT="$("$WORK/test_O$LVL")"
  echo "[O$LVL] $OUT"
done
echo "e2e/overflow-tailcall: ALL PASS"
