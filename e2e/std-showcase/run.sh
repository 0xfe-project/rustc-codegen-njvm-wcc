#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CG_NJVM="${CG_NJVM:-$ROOT/target/release/librustc_codegen_njvm.so}"
CG_WCC="${CG_WCC:-$ROOT/target/release/librustc_codegen_wcc.so}"
WCC="${WCC:-/home/lemonhx/WCC/wcc/wcc}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

t0=$(date +%s%3N)
NJVM_OPT_LEVEL=2 rustc +nightly -Z codegen-backend="$CG_NJVM" -C panic=abort -C codegen-units=1 "$ROOT/e2e/std-showcase/main.rs" -o "$WORK/std_njvm"
t1=$(date +%s%3N)
OUT_NJVM="$("$WORK/std_njvm")"

t2=$(date +%s%3N)
CC="$WCC" NJVM_OPT_LEVEL=2 rustc +nightly -Z codegen-backend="$CG_WCC" -C panic=abort -C codegen-units=1 "$ROOT/e2e/std-showcase/main.rs" -o "$WORK/std_wcc"
t3=$(date +%s%3N)
OUT_WCC="$("$WORK/std_wcc")"

echo "[cg_njvm] compile=$((t1 - t0))ms size=$(stat -c%s "$WORK/std_njvm")B -> $OUT_NJVM"
echo "[cg_wcc]  compile=$((t3 - t2))ms size=$(stat -c%s "$WORK/std_wcc")B -> $OUT_WCC"
test "$OUT_NJVM" = "$OUT_WCC"
