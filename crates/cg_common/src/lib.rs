#![feature(rustc_private)]
#![allow(dead_code)]

extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;

use rustc_codegen_ssa::TargetConfig;
use rustc_session::EarlySession;

/// NJVM optimization level selected via `NJVM_OPT_LEVEL` (defaults to O1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NjvmOptLevel {
    O0,
    O1,
    O2,
    O3,
}

impl NjvmOptLevel {
    pub fn from_env() -> Self {
        match std::env::var("NJVM_OPT_LEVEL").unwrap_or_default().trim() {
            "0" => Self::O0,
            "2" => Self::O2,
            "3" => Self::O3,
            _ => Self::O1,
        }
    }
}

/// Optional path to dump emitted NJVM `.nir` v1 module (for cross-OS JIT execution).
pub fn emit_nir_path() -> Option<std::path::PathBuf> {
    std::env::var_os("CG_NJVM_EMIT_NIR")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

/// Optional output path (single `.spv` file or directory for multi-kernel output)
/// to run `.nir -> njvm-gpu-lower -> njvm-spirv -> .spv`.
pub fn emit_spirv_path() -> Option<std::path::PathBuf> {
    std::env::var_os("CG_NJVM_EMIT_SPIRV")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

/// Optional output path (single `.metal` file or directory for multi-kernel output)
/// to run `.nir -> njvm-gpu-lower -> njvm-metal -> .metal`.
pub fn emit_metal_path() -> Option<std::path::PathBuf> {
    std::env::var_os("CG_NJVM_EMIT_METAL")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

/// Optional kernel name filter when emitting a single `.spv` via `CG_NJVM_EMIT_SPIRV`.
pub fn gpu_kernel_filter() -> Option<String> {
    std::env::var("CG_NJVM_GPU_KERNEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Whether to stamp emitted `.nir` with `TargetLayout::portable64()` so the same
/// `.nir` runs unmodified on Linux, Windows, and macOS `njvm-jit`.
pub fn emit_portable_nir() -> bool {
    std::env::var("CG_NJVM_PORTABLE")
        .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Shared conservative target feature configuration (filters SIMD features the
/// backend does not yet emit, while re-adding ABI-required features like SSE2 on x86_64).
#[allow(rustc::potential_query_instability)]
pub fn default_target_config(sess: &EarlySession) -> TargetConfig {
    const SIMD_FEATURES: &[&str] = &[
        "neon", "sve", "sve2", "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "avx", "avx2",
        "avx512f", "simd128",
    ];
    let mut base_features = rustc_data_structures::fx::FxHashSet::default();
    let features_map = sess.target.rust_target_features_map();

    let abi = sess.target.abi_required_features();
    for &feat in abi.required {
        base_features.extend(sess.target.implied_target_features(feat, &features_map));
    }
    for source in [&*sess.target.features, &*sess.opts.cg.target_feature] {
        for feat in source.split(',') {
            let feat = feat.trim();
            if let Some(name) = feat.strip_prefix('+') {
                base_features.extend(sess.target.implied_target_features(name, &features_map));
            }
        }
    }
    for &simd in SIMD_FEATURES {
        base_features.remove(simd);
    }

    let mut internal_target_features =
        rustc_codegen_ssa::target_features::internal_target_features::<1>(
            sess,
            |_feature| rustc_data_structures::smallvec::SmallVec::new(),
            |feature| base_features.contains(feature),
        );

    let abi_required = sess.target.abi_required_features();
    for &feat in abi_required.required {
        for implied in sess.target.implied_target_features(feat, &features_map) {
            internal_target_features.insert(rustc_span::Symbol::intern(implied));
        }
    }

    TargetConfig {
        internal_target_features,
        has_reliable_f16: false,
        has_reliable_f16_math: false,
        has_reliable_f16b: false,
        has_reliable_f128: false,
        has_reliable_f128_math: false,
    }
}
