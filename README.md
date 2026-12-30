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

### CPU vs GPU Benchmark (`f32` GEMM, Zero-`unsafe` Rust Kernel)

Measured on the same naive `O(N^3)` `f32` matrix multiplication kernel (`gemm_f32`, compiled from zero-`unsafe` Rust to `.nir` + `.spv` + `.metal` in **26.8 ms**; 0 mismatch vs `clang -O3` reference):

| Matrix Size | Intel i5-12600KF (`clang -O3`, 1T) | Apple M4 CPU (`clang -O3`, 1T) | Apple M4 GPU (Native Metal, pure kernel) | NVIDIA RTX 3080 (Vulkan SPIR-V, pure kernel) | Speedup (RTX 3080 vs i5 / M4 CPU) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **512 × 512** (268M FLOPs) | 149.25 ms | 90.25 ms | **27.80 ms** (3.25× vs M4 CPU) | **2.12 ms** | **70.5×** / **42.6×** |
| **1024 × 1024** (2.15G FLOPs) | 3,662.20 ms | 806.31 ms | **219.22 ms** (3.68× vs M4 CPU) | **14.80 ms** | **247.4×** / **54.5×** |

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

# 5. Full 172-crate async HTTP server+client (default panic=unwind, portable libc backend for rustix)
cd e2e/http-trillium
NJVM_OPT_LEVEL=2 CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-Z codegen-backend=$PWD/../../target/release/librustc_codegen_njvm.so --cfg rustix_use_libc"   cargo +nightly run --target x86_64-unknown-linux-gnu
```
