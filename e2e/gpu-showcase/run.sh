#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CG_NJVM="${CG_NJVM:-$ROOT/target/release/librustc_codegen_njvm.so}"
DIR="$ROOT/e2e/gpu-showcase"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

SPIRV_VAL="$(command -v spirv-val || echo /usr/sbin/spirv-val)"
if [ ! -x "$SPIRV_VAL" ]; then
  echo "error: spirv-val not found" >&2
  exit 1
fi

echo "[1/3] Building njvm-gpu-macros + njvm-gpu..."
rustc +nightly --edition=2024 --crate-name njvm_gpu_macros --crate-type=proc-macro --extern proc_macro -O   "$ROOT/crates/njvm-gpu-macros/src/lib.rs" -o "$WORK/libnjvm_gpu_macros.so"
rustc +nightly --edition=2024 --crate-name njvm_gpu --crate-type=lib -O   --extern njvm_gpu_macros="$WORK/libnjvm_gpu_macros.so"   "$ROOT/crates/njvm-gpu/src/lib.rs" -o "$WORK/libnjvm_gpu.rlib"

echo "[2/3] Compiling 4 zero-unsafe Rust GPU kernels -> .nir -> .spv + .metal and validating with spirv-val..."
for K in saxpy reduce_sum fib fnptr_dispatch; do
  CG_NJVM_EMIT_NIR="$WORK/$K.nir"   CG_NJVM_EMIT_SPIRV="$WORK/$K.spv"   CG_NJVM_EMIT_METAL="$WORK/$K.metal"   rustc +nightly --edition=2024 -Z codegen-backend="$CG_NJVM"     --crate-type=cdylib --emit=obj -C panic=abort -C debug-assertions=off -C codegen-units=1 -O     --extern njvm_gpu="$WORK/libnjvm_gpu.rlib" -L dependency="$WORK"     "$DIR/$K.rs" -o "$WORK/$K.o"
  "$SPIRV_VAL" --target-env vulkan1.2 "$WORK/$K.spv"
  test -s "$WORK/$K.metal"
  echo "  [spirv-val] $K.spv ($(wc -c < "$WORK/$K.spv") B) + $K.metal ($(wc -c < "$WORK/$K.metal") B): PASS"
done

# Locate or build njvm-vk-run.exe for RTX 3080 execution on WSL2
VK_RUN="${NJVM_VK_RUN:-}"
if [ -z "$VK_RUN" ] && command -v wslpath >/dev/null 2>&1; then
  VK_SRC="${NJVM_VK_RUN_SRC:-}"
  if [ -z "$VK_SRC" ]; then
    for cand in       "$ROOT/../NJVM/tools/njvm-vk-run/njvm-vk-run.c"       "$ROOT/../NJVM-gpu-67/tools/njvm-vk-run/njvm-vk-run.c"       "$ROOT/../NJVM-gpu-66/tools/njvm-vk-run/njvm-vk-run.c"; do
      if [ -f "$cand" ]; then VK_SRC="$cand"; break; fi
    done
  fi
  WIN_CLANG="/mnt/c/Program Files/LLVM/bin/clang.exe"
  if [ -n "$VK_SRC" ] && [ -x "$WIN_CLANG" ]; then
    "$WIN_CLANG" -O2 -o "$(wslpath -w "$WORK/njvm-vk-run.exe")" "$(wslpath -w "$VK_SRC")"
    chmod +x "$WORK/njvm-vk-run.exe"
    VK_RUN="$WORK/njvm-vk-run.exe"
  fi
fi

if [ -z "$VK_RUN" ] || [ ! -x "$VK_RUN" ]; then
  echo "[3/3] Skipping GPU execution (njvm-vk-run.exe not available)"
  exit 0
fi

echo "[3/3] Running all 4 kernels on GPU via njvm-vk-run.exe..."
"$VK_RUN" --info

python3 - "$WORK" "$VK_RUN" <<'PY'
import struct, sys, os, subprocess

work, vk = sys.argv[1], sys.argv[2]
def wpath(p):
    return subprocess.check_output(["wslpath", "-w", p], text=True).strip()

# 1. Generic SAXPY (n=256, a=2.5, x[i]=i, y[i]=100-i)
n = 256
a = 2.5
x_path = os.path.join(work, "saxpy_x.bin")
y_path = os.path.join(work, "saxpy_y.bin")
out_path = os.path.join(work, "saxpy_out.bin")
open(x_path, "wb").write(b"".join(struct.pack("<f", float(i)) for i in range(n)))
open(y_path, "wb").write(b"".join(struct.pack("<f", float(100 - i)) for i in range(n)))
r = subprocess.run([
    vk, wpath(os.path.join(work, "saxpy.spv")), "--entry", "saxpy_f32", "--grid", "4", "1", "1",
    "--buf", f"x:{n*4}:in={wpath(x_path)}",
    "--buf", f"y:{n*4}:in={wpath(y_path)}",
    "--buf", f"out:{n*4}:out={wpath(out_path)}",
    "--arg", f"f32:{a}",
    "--arg", "ptr:x", "--arg", f"u32:{n}",
    "--arg", "ptr:y", "--arg", f"u32:{n}",
    "--arg", "ptr:out", "--arg", f"u32:{n}",
], capture_output=True, text=True)
assert r.returncode == 0, f"saxpy failed: {r.stdout} {r.stderr}"
got = struct.unpack(f"<{n}f", open(out_path, "rb").read())
mism = [(i, got[i], a*i + (100-i)) for i in range(n) if abs(got[i] - (a*i + (100-i))) > 1e-4]
print(f"  [1/4 saxpy_f32]      mismatch={len(mism)}/{n} sample=[{got[0]}, {got[1]}, {got[255]}]")
assert not mism, mism[:5]

# 2. Shared-memory workgroup reduction (n=256, 4x64, inp[i]=i+1)
inp_path = os.path.join(work, "red_in.bin")
red_out = os.path.join(work, "red_out.bin")
open(inp_path, "wb").write(b"".join(struct.pack("<i", i + 1) for i in range(n)))
r = subprocess.run([
    vk, wpath(os.path.join(work, "reduce_sum.spv")), "--entry", "reduce_sum", "--grid", "4", "1", "1",
    "--buf", f"inp:{n*4}:in={wpath(inp_path)}",
    "--buf", f"out:{4*4}:out={wpath(red_out)}",
    "--arg", "ptr:inp", "--arg", f"u32:{n}",
    "--arg", "ptr:out", "--arg", "u32:4",
], capture_output=True, text=True)
assert r.returncode == 0, f"reduce_sum failed: {r.stdout} {r.stderr}"
got = list(struct.unpack("<4i", open(red_out, "rb").read()))
exp = [sum(range(g*64+1, (g+1)*64+1)) for g in range(4)]
print(f"  [2/4 reduce_sum]     got={got} exp={exp}")
assert got == exp, (got, exp)

# 3. Device-side recursion (n=16, fib)
fib_n = 16
fib_out = os.path.join(work, "fib_out.bin")
r = subprocess.run([
    vk, wpath(os.path.join(work, "fib.spv")), "--entry", "fib_kernel", "--grid", "1", "1", "1",
    "--buf", f"out:{fib_n*4}:out={wpath(fib_out)}",
    "--arg", "ptr:out", "--arg", f"u32:{fib_n}",
], capture_output=True, text=True)
assert r.returncode == 0, f"fib failed: {r.stdout} {r.stderr}"
got = list(struct.unpack(f"<{fib_n}i", open(fib_out, "rb").read()))
exp = [0, 1]
for _ in range(fib_n - 2): exp.append(exp[-1] + exp[-2])
print(f"  [3/4 fib_kernel]     got={got}")
assert got == exp, (got, exp)

# 4. Function pointer indirect dispatch + alternating 2-entry state-machine loop (n=32)
fn_n = 32
fn_in = os.path.join(work, "fn_in.bin")
fn_out = os.path.join(work, "fn_out.bin")
open(fn_in, "wb").write(b"".join(struct.pack("<i", i) for i in range(fn_n)))
r = subprocess.run([
    vk, wpath(os.path.join(work, "fnptr_dispatch.spv")), "--entry", "fnptr_dispatch", "--grid", "1", "1", "1",
    "--buf", f"inp:{fn_n*4}:in={wpath(fn_in)}",
    "--buf", f"out:{fn_n*4}:out={wpath(fn_out)}",
    "--arg", "ptr:inp", "--arg", f"u32:{fn_n}",
    "--arg", "ptr:out", "--arg", f"u32:{fn_n}",
], capture_output=True, text=True)
assert r.returncode == 0, f"fnptr_dispatch failed: {r.stdout} {r.stderr}"
got = list(struct.unpack(f"<{fn_n}i", open(fn_out, "rb").read()))
def ref_fn(i):
    acc = i
    phase = 1 if (i & 1) == 0 else 2
    for _ in range(3):
        fval = (acc + 11) if (i & 1) == 0 else (acc * 2 + 5)
        if phase == 1:
            acc = fval
            phase = 2
        else:
            acc = fval + 1
            phase = 1
    return acc
exp = [ref_fn(i) for i in range(fn_n)]
mism = [(i, got[i], exp[i]) for i in range(fn_n) if got[i] != exp[i]]
print(f"  [4/4 fnptr_dispatch] mismatch={len(mism)}/{fn_n} sample=[{got[0]}, {got[1]}, {got[30]}, {got[31]}]")
assert not mism, mism[:5]
print("e2e/gpu-showcase: ALL 4 KERNELS PASS")
PY
