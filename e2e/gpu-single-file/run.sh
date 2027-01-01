#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CG_NJVM="${CG_NJVM:-$ROOT/target/release/librustc_codegen_njvm.so}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "[1/3] Building njvm-gpu-macros + njvm-gpu (std)..."
rustc +nightly --edition=2024 --crate-name njvm_gpu_macros --crate-type=proc-macro --extern proc_macro -O   "$ROOT/crates/njvm-gpu-macros/src/lib.rs" -o "$WORK/libnjvm_gpu_macros.so"
rustc +nightly --edition=2024 --crate-name njvm_gpu --crate-type=lib --cfg 'feature="std"' -O   --extern njvm_gpu_macros="$WORK/libnjvm_gpu_macros.so"   "$ROOT/crates/njvm-gpu/src/lib.rs" -o "$WORK/libnjvm_gpu.rlib"

echo "[2/3] Compiling & running single-file CPU+GPU E2E test..."
rustc +nightly --edition=2024 -Z codegen-backend="$CG_NJVM"   --crate-type=bin -C panic=abort -C codegen-units=1 -O   --extern njvm_gpu="$WORK/libnjvm_gpu.rlib" -L dependency="$WORK"   "$ROOT/e2e/gpu-single-file/main.rs" -o "$WORK/gpu_single_file"

"$WORK/gpu_single_file"

echo "[3/3] Verifying pure-CPU binary dead-stripping (zero GPU symbols, zero size delta)..."
cat > "$WORK/cpu_only.rs" <<'EOF'
fn main() {
    let s: u64 = (1..=100).map(|x| x * x).sum();
    println!("CPU_ONLY_OK sum={}", s);
}
EOF

rustc +nightly --edition=2024 -Z codegen-backend="$CG_NJVM"   --crate-type=bin -C panic=abort -C codegen-units=1 -O   "$WORK/cpu_only.rs" -o "$WORK/cpu_default"

CG_NJVM_NO_GPU_RT=1 rustc +nightly --edition=2024 -Z codegen-backend="$CG_NJVM"   --crate-type=bin -C panic=abort -C codegen-units=1 -O   "$WORK/cpu_only.rs" -o "$WORK/cpu_no_gpu"

SIZE_DEFAULT=$(stat -c%s "$WORK/cpu_default")
SIZE_NO_GPU=$(stat -c%s "$WORK/cpu_no_gpu")
GPU_SYMS=$(nm "$WORK/cpu_default" 2>/dev/null | grep -c 'njvm_gpu' || true)

echo "  cpu_default=$SIZE_DEFAULT B, cpu_no_gpu=$SIZE_NO_GPU B, njvm_gpu_syms=$GPU_SYMS"
test "$SIZE_DEFAULT" -eq "$SIZE_NO_GPU"
test "$GPU_SYMS" -eq 0
"$WORK/cpu_default"
