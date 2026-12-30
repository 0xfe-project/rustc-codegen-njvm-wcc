#!/usr/bin/env bash
set -euo pipefail

# Reproducible NJVM GPU benchmark suite:
#   1. Matrix: 1024x1024 f32 naive GEMM + 16x16 Shared tiled GEMM
#   2. Attention: Flash-style tiled Scaled Dot-Product Attention (H=16, S=512, D=32)
#   3. Dynamic Fluid Simulation: 1024x1024 2D fluid with obstacle/inflow/turbulent dynamic branching
#
# Usage:
#   ./e2e/gpu-bench/run.sh
# Optional env vars:
#   VK_RUNNER=/tmp/njvm-vk-run.exe          # Vulkan runner (Windows/WSL2 or Linux)
#   METAL_RUNNER=/tmp/njvm-metal-run        # Metal runner (local macOS or remote path on METAL_SSH)
#   METAL_SSH=yoli@192.168.1.21             # Remote Apple Silicon host
#   WARMUP=2 ITERS=5

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORK="${WORK_DIR:-/tmp/njvm_gpu_bench_run}"
WARMUP="${WARMUP:-2}"
ITERS="${ITERS:-5}"
VK_RUNNER="${VK_RUNNER:-/tmp/njvm-vk-run.exe}"
METAL_RUNNER="${METAL_RUNNER:-/tmp/njvm-metal-run}"
METAL_SSH="${METAL_SSH:-}"

mkdir -p "$WORK"

CG_SO="$REPO_ROOT/target/release/librustc_codegen_njvm.so"
if [[ ! -f "$CG_SO" ]]; then
  echo "Building rustc_codegen_njvm (release)..."
  (cd "$REPO_ROOT" && cargo +nightly build --release -p rustc_codegen_njvm)
fi

echo "Building njvm_gpu_macros and njvm_gpu..."
MACROS_SO="$WORK/libnjvm_gpu_macros.so"
GPU_RLIB="$WORK/libnjvm_gpu.rlib"
rustc +nightly --edition=2024 --crate-name njvm_gpu_macros --crate-type=proc-macro -O   "$REPO_ROOT/crates/njvm-gpu-macros/src/lib.rs" -o "$MACROS_SO"
rustc +nightly --edition=2024 --crate-name njvm_gpu --crate-type=lib -O   --extern "njvm_gpu_macros=$MACROS_SO"   "$REPO_ROOT/crates/njvm-gpu/src/lib.rs" -o "$GPU_RLIB"

SPIRV_AS="$(command -v spirv-as || echo /usr/sbin/spirv-as)"
SPIRV_VAL="$(command -v spirv-val || echo /usr/sbin/spirv-val)"

for k in gemm_naive gemm_tiled attention_tiled fluid_sim; do
  echo "Compiling $k.rs -> SPIR-V + MSL..."
  CG_NJVM_EMIT_SPIRV="$WORK/$k.spv" CG_NJVM_EMIT_METAL="$WORK/$k.metal"     rustc +nightly --edition=2024 -Z "codegen-backend=$CG_SO"     --crate-type=cdylib --emit=obj -C panic=abort -C debug-assertions=off -C codegen-units=1 -O     --extern "njvm_gpu=$GPU_RLIB" -L "dependency=$WORK"     "$SCRIPT_DIR/$k.rs" -o "$WORK/$k.o"
  if [[ -x "$SPIRV_AS" ]]; then
    "$SPIRV_AS" --target-env spv1.5 "$SCRIPT_DIR/native_$k.spvasm" -o "$WORK/native_$k.spv"
  fi
  if [[ -x "$SPIRV_VAL" ]]; then
    "$SPIRV_VAL" --target-env vulkan1.2 "$WORK/$k.spv"
    "$SPIRV_VAL" --target-env vulkan1.2 "$WORK/native_$k.spv"
  fi
done

echo "Generating deterministic input datasets & CPU reference samples..."
python3 - "$WORK" <<'PY'
import sys, struct, math, json, random
work = sys.argv[1]

# 1. GEMM 1024x1024
N = 1024
rng = random.Random(12345)
A = [rng.uniform(-1.0, 1.0) for _ in range(N * N)]
B = [rng.uniform(-1.0, 1.0) for _ in range(N * N)]
open(f'{work}/A.bin', 'wb').write(struct.pack(f'<{N*N}f', *A))
open(f'{work}/B.bin', 'wb').write(struct.pack(f'<{N*N}f', *B))
gemm_ref = []
for r, c in [(0,0),(0,1023),(512,512),(1023,0),(1023,1023),(17,99),(333,777),(888,222)]:
    s = sum(A[r*N + k] * B[k*N + c] for k in range(N))
    gemm_ref.append([r, c, s])
open(f'{work}/gemm_ref.json', 'w').write(json.dumps(gemm_ref))

# 2. Attention H=16, S=512, D=32
H, S, D = 16, 512, 32
AN = H * S * D
rng2 = random.Random(42)
Q = [rng2.uniform(-0.5, 0.5) for _ in range(AN)]
K = [rng2.uniform(-0.5, 0.5) for _ in range(AN)]
V = [rng2.uniform(-0.5, 0.5) for _ in range(AN)]
for name, arr in [('Q', Q), ('K', K), ('V', V)]:
    open(f'{work}/{name}.bin', 'wb').write(struct.pack(f'<{AN}f', *arr))
scale = 1.0 / math.sqrt(D)
attn_ref = []
for h in [0, 3, 7, 15]:
    for r in [0, 1, 7, 8, 127, 255, 511]:
        base = h * S * D
        qrow = Q[base + r*D : base + (r+1)*D]
        scores = [sum(qrow[d] * K[base + c*D + d] for d in range(D)) * scale for c in range(S)]
        mx = max(scores)
        exps = [math.exp(s - mx) for s in scores]
        denom = sum(exps)
        for d in [0, 15, 31]:
            val = sum(exps[c] * V[base + c*D + d] for c in range(S)) / denom
            attn_ref.append([base + r*D + d, val])
open(f'{work}/attn_ref.json', 'w').write(json.dumps(attn_ref))

# 3. Fluid 1024x1024
FW, FH = 1024, 1024
FN = FW * FH
u_in = [0.0] * FN
v_in = [0.0] * FN
flags = [0] * FN
for y in range(FH):
    for x in range(FW):
        i = y * FW + x
        dx, dy = x - 256, y - 512
        if dx*dx + dy*dy <= 64*64:
            flags[i] = 1
        elif x == 1 and 256 <= y < 768:
            flags[i] = 2
        else:
            u_in[i] = 0.9 * math.sin(x * 0.017 + y * 0.011) + 0.35
            v_in[i] = 0.7 * math.cos(x * 0.013 - y * 0.019)
open(f'{work}/U_in.bin', 'wb').write(struct.pack(f'<{FN}f', *u_in))
open(f'{work}/V_in.bin', 'wb').write(struct.pack(f'<{FN}f', *v_in))
open(f'{work}/FLAGS.bin', 'wb').write(struct.pack(f'<{FN}I', *flags))
coords = [(0,0),(1023,1023),(256,512),(1,400),(191,512),(321,512),(50,50),(400,400),(512,512),(700,700),(800,200),(900,800)]
fluid_ref = []
for x, y in coords:
    idx = y * FW + x
    f = flags[idx]
    if f == 1:
        uo, vo = 0.0, 0.0
    elif f == 2:
        uo, vo = 1.25, 0.0
    elif x > 0 and x + 1 < FW and y > 0 and y + 1 < FH:
        u0, v0 = u_in[idx], v_in[idx]
        ul = -u0 if flags[idx-1] == 1 else u_in[idx-1]
        ur = -u0 if flags[idx+1] == 1 else u_in[idx+1]
        uu = -u0 if flags[idx-FW] == 1 else u_in[idx-FW]
        ud = -u0 if flags[idx+FW] == 1 else u_in[idx+FW]
        vl = -v0 if flags[idx-1] == 1 else v_in[idx-1]
        vr = -v0 if flags[idx+1] == 1 else v_in[idx+1]
        vu = -v0 if flags[idx-FW] == 1 else v_in[idx-FW]
        vd = -v0 if flags[idx+FW] == 1 else v_in[idx+FW]
        lap_u = ul + ur + uu + ud - 4.0 * u0
        lap_v = vl + vr + vu + vd - 4.0 * v0
        div = 0.5 * ((ur - ul) + (vd - vu))
        curl = 0.5 * ((vr - vl) - (ud - uu))
        speed2 = u0*u0 + v0*v0
        uc, vc = u0, v0
        if speed2 > 0.16:
            substeps = 16 if speed2 > 0.64 else 8
            dt = 0.015
            for _ in range(substeps):
                du_dx = (uc - ul) if uc >= 0.0 else (ur - uc)
                du_dy = (uc - uu) if vc >= 0.0 else (ud - uc)
                dv_dx = (vc - vl) if uc >= 0.0 else (vr - vc)
                dv_dy = (vc - vu) if vc >= 0.0 else (vd - vc)
                eddy = 0.02 + 0.04 * (curl * curl) / (1.0 + speed2)
                uc += dt * (-(uc * du_dx + vc * du_dy) + eddy * lap_u - 0.25 * div)
                vc += dt * (-(uc * dv_dx + vc * dv_dy) + eddy * lap_v - 0.25 * div)
        else:
            dt = 0.04
            du_dx = 0.5 * (ur - ul)
            du_dy = 0.5 * (ud - uu)
            dv_dx = 0.5 * (vr - vl)
            dv_dy = 0.5 * (vd - vu)
            uc = u0 + dt * (-(u0 * du_dx + v0 * du_dy) + 0.02 * lap_u - 0.2 * div)
            vc = v0 + dt * (-(u0 * dv_dx + v0 * dv_dy) + 0.02 * lap_v - 0.2 * div)
        uo, vo = uc, vc
    else:
        uo, vo = u_in[idx] * 0.95, v_in[idx] * 0.95
    fluid_ref.append([idx, uo, vo])
open(f'{work}/fluid_ref.json', 'w').write(json.dumps(fluid_ref))
PY

win_path() {
  if [[ "$VK_RUNNER" == *.exe ]] && command -v wslpath >/dev/null 2>&1; then
    wslpath -w "$1"
  else
    echo "$1"
  fi
}

verify_gemm() {
  python3 -c "import struct,json,sys; ref=json.load(open('$WORK/gemm_ref.json')); d=open(sys.argv[1],'rb').read(); e=max(abs(struct.unpack_from('<f',d,(r*1024+c)*4)[0]-v) for r,c,v in ref); print(f'max_err={e:.6f}'); assert e < 1e-3" "$1"
}
verify_attn() {
  python3 -c "import struct,json,sys; ref=json.load(open('$WORK/attn_ref.json')); d=open(sys.argv[1],'rb').read(); e=max(abs(struct.unpack_from('<f',d,i*4)[0]-v) for i,v in ref); print(f'max_err={e:.6f}'); assert e < 1e-3" "$1"
}
verify_fluid() {
  python3 -c "import struct,json,sys; ref=json.load(open('$WORK/fluid_ref.json')); du=open(sys.argv[1],'rb').read(); dv=open(sys.argv[2],'rb').read(); eu=max(abs(struct.unpack_from('<f',du,i*4)[0]-u) for i,u,v in ref); ev=max(abs(struct.unpack_from('<f',dv,i*4)[0]-v) for i,u,v in ref); print(f'max_err_u={eu:.6f} max_err_v={ev:.6f}'); assert eu < 1e-4 and ev < 1e-4" "$1" "$2"
}

if [[ -x "$VK_RUNNER" ]]; then
  echo ""
  echo "================ VULKAN BENCHMARKS ================"
  A_W="$(win_path "$WORK/A.bin")"
  B_W="$(win_path "$WORK/B.bin")"
  Q_W="$(win_path "$WORK/Q.bin")"
  K_W="$(win_path "$WORK/K.bin")"
  V_W="$(win_path "$WORK/V.bin")"
  U_W="$(win_path "$WORK/U_in.bin")"
  VI_W="$(win_path "$WORK/V_in.bin")"
  F_W="$(win_path "$WORK/FLAGS.bin")"

  for pair in "njvm_gemm_naive:$WORK/gemm_naive.spv:gemm_naive" "native_gemm_naive:$WORK/native_gemm_naive.spv:gemm_naive"               "njvm_gemm_tiled:$WORK/gemm_tiled.spv:gemm_tiled" "native_gemm_tiled:$WORK/native_gemm_tiled.spv:gemm_tiled"; do
    IFS=: read -r label spv entry <<< "$pair"
    out="$WORK/vk_C_$label.bin"
    echo "--- $label ---"
    "$VK_RUNNER" "$(win_path "$spv")" --entry "$entry" --grid 64 64 1 --warmup "$WARMUP" --iters "$ITERS"       --buf "a:4194304:in=$A_W" --buf "b:4194304:in=$B_W" --buf "c:4194304:out=$(win_path "$out")"       --arg ptr:a --arg u32:1048576 --arg ptr:b --arg u32:1048576 --arg ptr:c --arg u32:1048576 --arg u32:1024
    verify_gemm "$out"
  done

  for pair in "njvm_attention:$WORK/attention_tiled.spv" "native_attention:$WORK/native_attention_tiled.spv"; do
    IFS=: read -r label spv <<< "$pair"
    out="$WORK/vk_O_$label.bin"
    echo "--- $label ---"
    "$VK_RUNNER" "$(win_path "$spv")" --entry attention_tiled --grid 64 16 1 --warmup "$WARMUP" --iters "$ITERS"       --buf "q:1048576:in=$Q_W" --buf "k:1048576:in=$K_W" --buf "v:1048576:in=$V_W" --buf "o:1048576:out=$(win_path "$out")"       --arg ptr:q --arg u32:262144 --arg ptr:k --arg u32:262144 --arg ptr:v --arg u32:262144 --arg ptr:o --arg u32:262144 --arg u32:512 --arg u32:16
    verify_attn "$out"
  done

  for pair in "njvm_fluid:$WORK/fluid_sim.spv" "native_fluid:$WORK/native_fluid_sim.spv"; do
    IFS=: read -r label spv <<< "$pair"
    outu="$WORK/vk_Uo_$label.bin"
    outv="$WORK/vk_Vo_$label.bin"
    echo "--- $label ---"
    "$VK_RUNNER" "$(win_path "$spv")" --entry fluid_sim --grid 64 64 1 --warmup "$WARMUP" --iters "$ITERS"       --buf "uin:4194304:in=$U_W" --buf "vin:4194304:in=$VI_W" --buf "flg:4194304:in=$F_W"       --buf "uout:4194304:out=$(win_path "$outu")" --buf "vout:4194304:out=$(win_path "$outv")"       --arg ptr:uin --arg u32:1048576 --arg ptr:vin --arg u32:1048576 --arg ptr:flg --arg u32:1048576       --arg ptr:uout --arg u32:1048576 --arg ptr:vout --arg u32:1048576 --arg u32:1024 --arg u32:1024
    verify_fluid "$outu" "$outv"
  done
fi

if [[ -n "$METAL_SSH" ]]; then
  echo ""
  echo "================ METAL BENCHMARKS ($METAL_SSH) ================"
  RWORK="/tmp/njvm_gpu_bench_run"
  ssh -o ConnectTimeout=5 "$METAL_SSH" "mkdir -p $RWORK"
  scp -q -o ConnectTimeout=5     "$WORK/A.bin" "$WORK/B.bin" "$WORK/Q.bin" "$WORK/K.bin" "$WORK/V.bin" "$WORK/U_in.bin" "$WORK/V_in.bin" "$WORK/FLAGS.bin"     "$WORK/gemm_naive.metal" "$WORK/gemm_tiled.metal" "$WORK/attention_tiled.metal" "$WORK/fluid_sim.metal"     "$SCRIPT_DIR/native_gemm_naive.metal" "$SCRIPT_DIR/native_gemm_tiled.metal" "$SCRIPT_DIR/native_attention_tiled.metal" "$SCRIPT_DIR/native_fluid_sim.metal"     "$METAL_SSH:$RWORK/"
  ssh -o ConnectTimeout=5 "$METAL_SSH" bash -s "$METAL_RUNNER" "$RWORK" "$WARMUP" "$ITERS" <<'REMOTE'
set -euo pipefail
MR="$1"; RW="$2"; WU="$3"; IT="$4"
for pair in "njvm_gemm_naive:gemm_naive.metal:gemm_naive" "native_gemm_naive:native_gemm_naive.metal:gemm_naive"             "njvm_gemm_tiled:gemm_tiled.metal:gemm_tiled" "native_gemm_tiled:native_gemm_tiled.metal:gemm_tiled"; do
  IFS=: read -r label file entry <<< "$pair"
  echo "--- $label ---"
  "$MR" "$RW/$file" --entry "$entry" --grid 64 64 1 --warmup "$WU" --iters "$IT"     --buf "a:4194304:in=$RW/A.bin" --buf "b:4194304:in=$RW/B.bin" --buf "c:4194304:out=$RW/m_C_$label.bin"     --arg ptr:a --arg u32:1048576 --arg ptr:b --arg u32:1048576 --arg ptr:c --arg u32:1048576 --arg u32:1024
done
for pair in "njvm_attention:attention_tiled.metal" "native_attention:native_attention_tiled.metal"; do
  IFS=: read -r label file <<< "$pair"
  echo "--- $label ---"
  "$MR" "$RW/$file" --entry attention_tiled --grid 64 16 1 --warmup "$WU" --iters "$IT"     --buf "q:1048576:in=$RW/Q.bin" --buf "k:1048576:in=$RW/K.bin" --buf "v:1048576:in=$RW/V.bin" --buf "o:1048576:out=$RW/m_O_$label.bin"     --arg ptr:q --arg u32:262144 --arg ptr:k --arg u32:262144 --arg ptr:v --arg u32:262144 --arg ptr:o --arg u32:262144 --arg u32:512 --arg u32:16
done
for pair in "njvm_fluid:fluid_sim.metal" "native_fluid:native_fluid_sim.metal"; do
  IFS=: read -r label file <<< "$pair"
  echo "--- $label ---"
  "$MR" "$RW/$file" --entry fluid_sim --grid 64 64 1 --warmup "$WU" --iters "$IT"     --buf "uin:4194304:in=$RW/U_in.bin" --buf "vin:4194304:in=$RW/V_in.bin" --buf "flg:4194304:in=$RW/FLAGS.bin"     --buf "uout:4194304:out=$RW/m_Uo_$label.bin" --buf "vout:4194304:out=$RW/m_Vo_$label.bin"     --arg ptr:uin --arg u32:1048576 --arg ptr:vin --arg u32:1048576 --arg ptr:flg --arg u32:1048576     --arg ptr:uout --arg u32:1048576 --arg ptr:vout --arg u32:1048576 --arg u32:1024 --arg u32:1024
done
REMOTE
  scp -q -o ConnectTimeout=5     "$METAL_SSH:$RWORK/m_C_njvm_gemm_naive.bin" "$METAL_SSH:$RWORK/m_C_njvm_gemm_tiled.bin"     "$METAL_SSH:$RWORK/m_O_njvm_attention.bin" "$METAL_SSH:$RWORK/m_Uo_njvm_fluid.bin" "$METAL_SSH:$RWORK/m_Vo_njvm_fluid.bin"     "$WORK/"
  echo "--- Metal numerical verification ---"
  verify_gemm "$WORK/m_C_njvm_gemm_naive.bin"
  verify_gemm "$WORK/m_C_njvm_gemm_tiled.bin"
  verify_attn "$WORK/m_O_njvm_attention.bin"
  verify_fluid "$WORK/m_Uo_njvm_fluid.bin" "$WORK/m_Vo_njvm_fluid.bin"
fi
