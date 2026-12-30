# rustc-codegen-njvm-wcc

Unified Rust codegen backend workspace targeting **WCC** (C bridge) and **NJVM** (direct MIR -> NJVM-IR -> native `.o`, cross-OS portable `.nir` v1, **Vulkan SPIR-V 1.5**, and **native macOS Metal MSL 3.x**).

## Workspace Crates
- `crates/cg_common`: Shared target-feature config, `NJVM_OPT_LEVEL`, and `.nir` / `.spv` / `.metal` emission settings.
- `crates/cg_wcc` (`librustc_codegen_wcc.so`): Rust MIR -> C11 -> WCC -> NJVM -> ELF backend.
- `crates/cg_njvm` (`librustc_codegen_njvm.so`): Direct Rust MIR -> NJVM-IR backend (zero C compiler), emitting in-process native `.o` objects, cross-OS `TargetLayout::portable64()` `.nir` v1 modules, and GPU compute shaders.
  - Full `rustc_codegen_ssa` `BuilderMethods` (aggregates, fat pointers/slices, vtables, statics & relocations, 128-bit ints, atomics, native SIMD128 comparisons/bitmask).
  - **`panic=unwind` (Plan A)**: pure NJVM-IR `setjmp`/`longjmp` + TLS unwind chain (`catch_unwind`, LIFO `Drop`, nested rethrow, multi-threaded isolation, zero native `asm!`, zero `libgcc_s` / `dlsym`).
  - **Strictly cross-platform `.nir`**: raw native `asm!` and OS-specific syscalls are rejected at compile time; only portable barriers/fences/traps are lowered.
  - **Native GPU Compute (`CG_NJVM_EMIT_SPIRV` / `CG_NJVM_EMIT_METAL`)**: intercepts `njvm-gpu` intrinsics, `.njvm.gpu.kernel.XxYxZ` entry metadata, and `.njvm.gpu.shared` workgroup memory, lowering directly via `njvm-gpu-lower` (full Shady-style Restructurizer) to **Vulkan 1.2+ SPIR-V 1.5** (`PhysicalStorageBuffer64`) and **native Apple Metal MSL 3.x** (zero MoltenVK).
- `crates/njvm-gpu` + `crates/njvm-gpu-macros`: `#![no_std]`, zero-dependency proc-macro crate (`#[gpu_kernel]`, `#[gpu_shared]`) and idiomatic, **zero-`unsafe`** Rust GPU/SIMT library (`Buffer<T>`, `BufferMut<T>`, `Shared<T, N>`, `AtomicU32`, `gpu::global_id()`, `sync::workgroup()`).

---

## Pure-Rust GPU Programming (Zero `unsafe`, No `rustc` Fork)

Write normal, safe Rust with full `rustc` frontend support — **generics, traits, const generics, borrow checking, function pointers, recursion, and arbitrary CFG** — and compile the exact same kernel to both **Vulkan SPIR-V** (Windows/Linux) and **native Metal MSL 3.x** (macOS Apple Silicon):

```rust
#![no_std]
use njvm_gpu::prelude::*;

gpu_panic_handler!();

#[gpu_shared]
static SDATA: Shared<i32, 64> = Shared::new();

#[gpu_kernel(workgroup = [64, 1, 1])]
pub fn reduce_sum(inp: Buffer<i32>, mut out: BufferMut<i32>) {
    let gid = gpu::global_id().x as usize;
    let lid = gpu::local_id().x as usize;
    let wid = gpu::workgroup_id().x as usize;

    SDATA.store(lid, inp.get(gid).unwrap_or(0));
    sync::workgroup();

    let mut stride: usize = 32;
    while stride > 0 {
        if lid < stride {
            let sum = SDATA.load(lid) + SDATA.load(lid + stride);
            SDATA.store(lid, sum);
        }
        sync::workgroup();
        stride >>= 1;
    }

    if lid == 0 {
        out.set(wid, SDATA.load(0));
    }
}
```

### What the NJVM GPU Pipeline Handles Automatically
- **Zero user `unsafe`**: `#[gpu_kernel]` expands `Buffer<T>` / `BufferMut<T>` into the `(ptr: u64, len: u32)` C-ABI and isolates pointer construction inside the generated entry shim; all reads/writes are bounds-checked.
- **Full Shady-style Restructurizer (`njvm-gpu-lower`)**: eliminates irreducible loops, lowers device-side recursion onto a private call stack, converts function pointers into switch-table dispatch, and reconverges divergent barriers — while rejecting unsupported host ops (`Setjmp`/`Longjmp`/`GotoIndirect`/`CallC`) at compile time.
- **Dual Native Backends**: `CG_NJVM_EMIT_SPIRV=out.spv` emits validated SPIR-V 1.5; `CG_NJVM_EMIT_METAL=out.metal` emits native MSL 3.x with zero MoltenVK.

### GPU Benchmarks (Zero-`unsafe` Rust vs Native Hand-Written Shaders & CPU)

With reducible-CFG structured codegen (`njvm-gpu-lower`), local-slot optimization, and checked buffer views, zero-`unsafe` Rust kernels match hand-written native Vulkan SPIR-V (**0.81×–1.04×**) on **NVIDIA RTX 3080** (Vulkan 1.4.303, `./e2e/gpu-bench/run.sh`, warmup=2, iters=5, median):

| Workload | NJVM (Zero-`unsafe` Rust) | Native Hand-Written SPIR-V | NJVM / Native | Max Error vs CPU Ref |
| :--- | ---: | ---: | ---: | :--- |
| **`gemm_naive`** (1024 × 1024 `f32`, 2.15G FLOPs) | **5.44 ms** (min 5.40 ms) | 5.22 ms (min 5.18 ms) | **1.04×** | `0.000006` |
| **`gemm_tiled`** (1024 × 1024, 16×16 `Shared`) | **4.84 ms** (min 4.73 ms) | 5.08 ms (min 5.01 ms) | **0.95×** | `0.000006` |
| **`attention_tiled`** (Flash-style, H=16, S=512, D=32) | **0.89 ms** (min 0.89 ms) | 0.88 ms (min 0.86 ms) | **1.02×** | `0.000031` |
| **`fluid_sim`** (1024 × 1024 2D dynamic branching) | **2.80 ms** (min 2.79 ms) | 3.43 ms (min 3.40 ms) | **0.81×** | `0.000000` |

CPU vs GPU speedup on **1024 × 1024 `f32` GEMM** (2.15G FLOPs, `clang -O3` 1T baseline: Intel i5-12600KF **3,662.20 ms**, Apple M4 CPU **806.31 ms**):
- **RTX 3080 `gemm_naive`**: **5.44 ms** (**673×** vs i5-12600KF, **148×** vs M4 CPU; up **2.72×** from pre-structurizer 14.80 ms).
- **RTX 3080 `gemm_tiled`** (16×16 `Shared`): **4.84 ms** (**757×** vs i5-12600KF, **167×** vs M4 CPU).

### Toolchain Footprint & Setup Comparison

| Toolchain | Install Size | Setup Friction | GPU Targets | Language / CFG Capabilities |
| :--- | :--- | :--- | :--- | :--- |
| **`cg_njvm` + `njvm-gpu`** | **~7.1 MB** (`librustc_codegen_njvm.so` 6.67 MB stripped + `njvm-gpu-macros` 0.38 MB + `njvm-gpu` 44 KB; runners 52–179 KB) | **Zero GPU SDK install** — uses OS `vulkan-1.dll` / `Metal.framework` directly | Vulkan 1.2+ (Win/Linux) + Native Metal 3.x (macOS, no MoltenVK) | Full safe Rust (`rustc` frontend): generics, traits, recursion, fn-pointers, irreducible CFG |
| **CUDA Toolkit** | ~3 – 5 GB | Heavy installer, driver/toolkit version lock | NVIDIA only (no macOS) | CUDA C++ (proprietary) |
| **ROCm / HIP** | ~10 – 20 GB | Linux kernel driver + large ROCm stack | AMD (HIP shim for NVIDIA, no macOS) | HIP C++ |
| **OpenCL** | ~100 MB – 1 GB (vendor SDK + ICD) | Vendor ICD setup; deprecated on macOS | Cross-vendor (legacy) | C99 subset (no recursion, no generics, no fn-pointers) |
| **CubeCL** | ~50 – 200+ Cargo crates + runtime SDKs | Depends on `wgpu` / `cudarc` / ROCm backends | Vulkan / Metal (via wgpu) / CUDA / HIP | Rust proc-macro DSL (restricted CFG/recursion) |

---

## Quick Start
```bash
cargo +nightly build --release

# 1. Cross-OS Portable64 .nir v1 (Linux ELF + Linux njvm-jit + Windows njvm-jit.exe)
NJVM_OPT_LEVEL=2 ./e2e/portable-nir/run.sh

# 2. Rust std showcase (Vec, HashMap, struct/enum, dyn Trait, atomics, u128)
./e2e/std-showcase/run.sh

# 3. panic=unwind showcase (O0/O1/O2: catch_unwind, Drop LIFO, nested rethrow, multi-thread TLS)
./e2e/unwind-showcase/run.sh

# 4. Pure-Rust GPU showcase (4 zero-unsafe kernels -> .nir -> .spv + .metal -> spirv-val -> RTX 3080)
./e2e/gpu-showcase/run.sh

# 5. Multi-workload GPU benchmark suite (GEMM naive/tiled, Flash Attention, 2D Fluid vs native SPIR-V/MSL)
./e2e/gpu-bench/run.sh

# 5. Full 172-crate async HTTP server+client (default panic=unwind, portable libc backend for rustix)
cd e2e/http-trillium
NJVM_OPT_LEVEL=2 CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-Z codegen-backend=$PWD/../../target/release/librustc_codegen_njvm.so --cfg rustix_use_libc"   cargo +nightly run --target x86_64-unknown-linux-gnu
```
