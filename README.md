# rustc-codegen-njvm-wcc

Unified Rust codegen backend workspace targeting **WCC** (C bridge) and **NJVM** (direct MIR -> NJVM-IR -> native `.o` / portable `.nir` v1).

## Workspace Crates
- `crates/cg_common`: Shared target-feature config, `NJVM_OPT_LEVEL`, and portable `.nir` emission settings.
- `crates/cg_wcc` (`librustc_codegen_wcc.so`): Rust MIR -> C11 -> WCC -> NJVM -> ELF backend (supports full multi-CGU Cargo crates including `e2e/http-trillium`).
- `crates/cg_njvm` (`librustc_codegen_njvm.so`): Direct Rust MIR -> NJVM-IR backend (zero C compiler) emitting both in-process native `.o` objects and cross-OS `TargetLayout::portable64()` `.nir` v1 modules executable on Linux & Windows `njvm-jit`.

## Quick Start
```bash
cargo +nightly build --release
./e2e/portable-nir/run.sh
```
