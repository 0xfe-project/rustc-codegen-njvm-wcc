# rustc-codegen-njvm-wcc

Unified Rust codegen backend workspace targeting **WCC** (C bridge) and **NJVM** (direct MIR -> NJVM-IR -> native `.o` / portable `.nir` v1).

## Workspace Crates
- `crates/cg_common`: Shared target-feature config, `NJVM_OPT_LEVEL`, and portable `.nir` emission settings.
- `crates/cg_wcc` (`librustc_codegen_wcc.so`): Rust MIR -> C11 -> WCC -> NJVM -> ELF backend.
- `crates/cg_njvm` (`librustc_codegen_njvm.so`): Direct Rust MIR -> NJVM-IR backend (zero C compiler), emitting both in-process native `.o` objects and cross-OS `TargetLayout::portable64()` `.nir` v1 modules executable on Linux & Windows `njvm-jit`.
  - Full `rustc_codegen_ssa` `BuilderMethods` (aggregates, fat pointers/slices, vtables, statics & relocations, 128-bit ints, atomics, native SIMD128 comparisons/bitmask).
  - **`panic=unwind` (Plan A)**: pure NJVM-IR `setjmp`/`longjmp` + TLS unwind chain (`catch_unwind`, LIFO `Drop`, nested rethrow, multi-threaded isolation, zero native `asm!`, zero `libgcc_s` / `dlsym`).
  - **Strictly cross-platform `.nir`**: raw native `asm!` and OS-specific syscalls are rejected at compile time; only portable barriers/fences/traps are lowered.

## Quick Start
```bash
cargo +nightly build --release

# 1. Cross-OS Portable64 .nir v1 (Linux ELF + Linux njvm-jit + Windows njvm-jit.exe)
NJVM_OPT_LEVEL=2 ./e2e/portable-nir/run.sh

# 2. Rust std showcase (Vec, HashMap, struct/enum, dyn Trait, atomics, u128)
./e2e/std-showcase/run.sh

# 3. panic=unwind showcase (O0/O1/O2: catch_unwind, Drop LIFO, nested rethrow, multi-thread TLS)
./e2e/unwind-showcase/run.sh

# 4. Full 172-crate async HTTP server+client (default panic=unwind, portable libc backend for rustix)
cd e2e/http-trillium
NJVM_OPT_LEVEL=2 CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-Z codegen-backend=$PWD/../../target/release/librustc_codegen_njvm.so --cfg rustix_use_libc" \
  cargo +nightly run --target x86_64-unknown-linux-gnu
```
