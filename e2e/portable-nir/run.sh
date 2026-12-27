#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CG_NJVM="${CG_NJVM:-$ROOT/target/release/librustc_codegen_njvm.so}"
NJVM_LINUX="${NJVM_LINUX:-/home/lemonhx/NJVM/target/debug/njvm-jit}"
NJVM_WIN="${NJVM_WIN:-/home/lemonhx/NJVM/target/x86_64-pc-windows-gnu/debug/njvm-jit.exe}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

CG_NJVM_PORTABLE=1 CG_NJVM_EMIT_NIR="$WORK/demo.nir" NJVM_OPT_LEVEL="${NJVM_OPT_LEVEL:-2}" \
  rustc +nightly -Z codegen-backend="$CG_NJVM" --crate-type=bin -C panic=abort -C debug-assertions=off -C codegen-units=1 -C link-arg=-lc \
  "$ROOT/e2e/portable-nir/demo.rs" -o "$WORK/demo"

NIR_SIZE="$(wc -c < "$WORK/demo.nir")"
NIR_MAGIC="$(od -An -tx4 -N4 "$WORK/demo.nir" | tr -d ' \n')"
echo "[0/3] Emitted .nir v1: ${NIR_SIZE} bytes (magic=0x${NIR_MAGIC})"
echo "[1/3] Native Linux ELF (in-process cg_njvm -> .o):"
"$WORK/demo"
echo "[2/3] Linux njvm-jit (Portable64 .nir):"
NJVM_OPT_LEVEL="${NJVM_OPT_LEVEL:-2}" "$NJVM_LINUX" "$WORK/demo.nir"
if [ -x "$NJVM_WIN" ] && command -v wslpath >/dev/null 2>&1; then
  echo "[3/3] Windows njvm-jit.exe (exact same Portable64 .nir via WSL2):"
  WSLENV=NJVM_OPT_LEVEL NJVM_OPT_LEVEL="${NJVM_OPT_LEVEL:-2}" "$NJVM_WIN" "$(wslpath -w "$WORK/demo.nir")"
fi
