#![feature(rustc_private)]
#![allow(dead_code, unused_imports)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_driver;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

mod allocator;
mod builder;
mod consts;
mod context;
mod emit;
mod intrinsic;
mod module;
mod types;
mod unwind;
mod values;

use std::any::Any;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use rustc_ast::expand::allocator::AllocatorMethod;
use rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder;
use rustc_codegen_ssa::back::link::link_binary;
use rustc_codegen_ssa::back::lto::{SerializedModule, ThinModule};
use rustc_codegen_ssa::back::write::{
    CodegenContext, FatLtoInput, ModuleConfig, SharedEmitter, TargetMachineFactoryFn, ThinLtoInput,
};
use rustc_codegen_ssa::base::maybe_create_entry_wrapper;
use rustc_codegen_ssa::mono_item::MonoItemExt;
use rustc_codegen_ssa::traits::{
    CodegenBackend, ExtraBackendMethods, ModuleBufferMethods, WriteBackendMethods,
};
use rustc_codegen_ssa::{
    CompiledModule, CompiledModules, CrateInfo, ModuleCodegen, ModuleKind, NativeLib, TargetConfig,
};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_errors::DiagCtxtHandle;
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::{self, WorkProduct, WorkProductId, WorkProductMap};
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OutputFilenames, PrintRequest};
use rustc_session::{BorrowedIncrCompSession, EarlySession, IncrCompSession, Session};
use rustc_span::Symbol;
use rustc_structures::{CrateType, NativeLibKind};

use crate::builder::Builder;
use crate::context::CodegenCx;
use crate::module::NjvmModule;

fn resolve_default_gpu_rt_archive(sess: &Session) -> Option<PathBuf> {
    if std::env::var("CG_NJVM_NO_GPU_RT")
        .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
        .unwrap_or(false)
    {
        return None;
    }

    if let Some(override_path) = std::env::var_os("NJVM_GPU_RT_LIB") {
        let p = PathBuf::from(override_path);
        if p.is_file() {
            return Some(p);
        }
    }

    let target_triple = sess.opts.target_triple.tuple();
    let host_target = env!("CG_NJVM_HOST_TARGET");
    if target_triple == host_target {
        let default_path = PathBuf::from(env!("CG_NJVM_DEFAULT_GPU_RT"));
        if default_path.is_file() {
            return Some(default_path);
        }
        return None;
    }

    // Cross-target linking: build and cache libnjvm_gpu_rt.a / njvm_gpu_rt.lib for target_triple.
    let src_path = Path::new(env!("CG_NJVM_GPU_RT_SRC"));
    if !src_path.is_file() {
        return None;
    }
    let lib_name = if sess.target.is_like_msvc {
        "njvm_gpu_rt.lib"
    } else {
        "libnjvm_gpu_rt.a"
    };
    let cache_dir = std::env::temp_dir()
        .join("cg_njvm_gpu_rt")
        .join(target_triple);
    let cached = cache_dir.join(lib_name);
    if cached.is_file() {
        return Some(cached);
    }
    if std::fs::create_dir_all(&cache_dir).is_err() {
        return None;
    }
    let rustc_exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("rustc"));
    let mut cmd = Command::new(&rustc_exe);
    cmd.args([
        "--edition=2021",
        "--crate-name",
        "njvm_gpu_rt",
        "--crate-type=staticlib",
        "-C",
        "opt-level=3",
        "-C",
        "panic=abort",
        "--target",
        target_triple,
    ])
    .arg(src_path)
    .arg("-o")
    .arg(&cached);
    if cmd.status().map(|s| s.success()).unwrap_or(false) && cached.is_file() {
        Some(cached)
    } else {
        None
    }
}

/// Inject default `libnjvm_gpu_rt.a` into native link steps (executables/cdylibs/dylibs).
///
/// Pure CPU programs never reference `njvm_gpu_*` symbols, so the archive is dead-stripped
/// completely by the linker with zero GPU symbol residue and zero binary size increase.
fn maybe_link_default_gpu_rt(sess: &Session, crate_info: &mut CrateInfo) {
    let needs_native_link = crate_info.crate_types.iter().any(|ct| {
        matches!(
            ct,
            CrateType::Executable | CrateType::Cdylib | CrateType::Dylib | CrateType::ProcMacro
        )
    });
    if !needs_native_link {
        return;
    }
    let Some(rt_archive) = resolve_default_gpu_rt_archive(sess) else {
        return;
    };
    let rt_lib = NativeLib {
        kind: NativeLibKind::LinkArg,
        name: Symbol::intern(&rt_archive.to_string_lossy()),
        cfg: None,
        verbatim: true,
        dll_imports: Vec::new(),
    };

    // Place libnjvm_gpu_rt.a right after libnjvm_gpu.rlib when njvm_gpu is a dependency so
    // GNU ld resolves symbols referenced from both user objects and libnjvm_gpu.rlib while
    // keeping libc/dl/pthread/Metal after libnjvm_gpu_rt.a.
    let njvm_gpu_sym = Symbol::intern("njvm_gpu");
    let njvm_gpu_cnum = crate_info
        .used_crates
        .iter()
        .copied()
        .find(|cnum| crate_info.crate_name.get(cnum) == Some(&njvm_gpu_sym));

    if let Some(cnum) = njvm_gpu_cnum {
        let libs = crate_info.native_libraries.entry(cnum).or_default();
        libs.push(rt_lib);
        if sess.target.is_like_darwin {
            for fw in ["Metal", "Foundation"] {
                libs.push(NativeLib {
                    kind: NativeLibKind::Framework { as_needed: Some(true) },
                    name: Symbol::intern(fw),
                    cfg: None,
                    verbatim: false,
                    dll_imports: Vec::new(),
                });
            }
            libs.push(NativeLib {
                kind: NativeLibKind::Dylib { as_needed: Some(true) },
                name: Symbol::intern("objc"),
                cfg: None,
                verbatim: false,
                dll_imports: Vec::new(),
            });
        }
    } else {
        crate_info.used_libraries.push(rt_lib);
    }
}

#[derive(Clone)]
pub struct NjvmCodegenBackend(());

impl NjvmCodegenBackend {
    pub fn new() -> Box<dyn CodegenBackend> {
        Box::new(NjvmCodegenBackend(()))
    }
}

#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    NjvmCodegenBackend::new()
}

impl CodegenBackend for NjvmCodegenBackend {
    fn name(&self) -> &'static str { "njvm" }
    fn target_cpu(&self, _sess: &Session) -> String { "generic".to_string() }
    fn target_config(&self, sess: &EarlySession) -> TargetConfig { cg_common::default_target_config(sess) }

    fn codegen_crate<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Box<dyn Any> {
        Box::new(rustc_codegen_ssa::base::codegen_crate(NjvmCodegenBackend(()), tcx))
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        _outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        ongoing_codegen
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<NjvmCodegenBackend>>()
            .expect("Expected NjvmCodegenBackend OngoingCodegen")
            .join(sess, incr_comp_session, crate_info)
    }

    fn link(
        &self,
        sess: &Session,
        compiled_modules: CompiledModules,
        mut crate_info: CrateInfo,
        metadata: EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        maybe_link_default_gpu_rt(sess, &mut crate_info);
        link_binary(
            sess,
            &ArArchiveBuilderBuilder,
            compiled_modules,
            crate_info,
            metadata,
            outputs,
            self.name(),
        );
    }

    fn print(&self, _req: &PrintRequest, _out: &mut String, _sess: &Session) {}
}

impl ExtraBackendMethods for NjvmCodegenBackend {
    type Module = NjvmModule;

    fn codegen_allocator<'tcx>(&self, tcx: TyCtxt<'tcx>, module_name: &str, methods: &[AllocatorMethod]) -> NjvmModule {
        let mut module = NjvmModule::new(module_name.to_string());
        allocator::codegen(tcx, &mut module, methods);
        module
    }

    fn compile_codegen_unit(&self, tcx: TyCtxt<'_>, cgu_name: Symbol, _bitcode_needed: bool) -> (ModuleCodegen<NjvmModule>, u64) {
        let start = Instant::now();
        let dep_node = tcx.codegen_unit(cgu_name).codegen_dep_node(tcx);
        let (module, _) = tcx.dep_graph.with_task(
            dep_node,
            tcx,
            || {
                let cgu = tcx.codegen_unit(cgu_name);
                let mut cx = CodegenCx::new(tcx, cgu, cgu_name.as_str());
                let mono_items = cgu.items_in_deterministic_order(tcx);
                for &(item, data) in &mono_items {
                    item.predefine::<Builder<'_, '_>>(&mut cx, cgu_name.as_str(), data.linkage, data.visibility);
                }
                for &(item, data) in &mono_items {
                    item.define::<Builder<'_, '_>>(&mut cx, cgu_name.as_str(), data);
                }
                maybe_create_entry_wrapper::<Builder<'_, '_>>(&cx, cgu);
                ModuleCodegen {
                    name: cgu_name.to_string(),
                    module_llvm: cx.module.into_inner(),
                    kind: ModuleKind::Regular,
                }
            },
            Some(dep_graph::hash_result),
        );
        (module, start.elapsed().as_nanos() as u64)
    }
}

pub struct NjvmModuleBuffer(pub Vec<u8>);
impl ModuleBufferMethods for NjvmModuleBuffer { fn data(&self) -> &[u8] { &self.0 } }

impl WriteBackendMethods for NjvmCodegenBackend {
    type Module = NjvmModule;
    type TargetMachine = ();
    type ModuleBuffer = NjvmModuleBuffer;
    type ThinData = ();

    fn target_machine_factory(&self, _sess: &Session) -> TargetMachineFactoryFn<Self> {
        std::sync::Arc::new(|_dcx, _config| ())
    }

    fn optimize_and_codegen_fat_lto(_sess: &Session, _cgcx: &CodegenContext, _shared_emitter: &SharedEmitter, _tm_factory: TargetMachineFactoryFn<Self>, _exported_symbols_for_lto: &[String], _each_linked_rlib_for_lto: &[PathBuf], _modules: Vec<FatLtoInput<Self>>) -> CompiledModule {
        unimplemented!("Fat LTO not implemented for cg_njvm")
    }

    fn run_thin_lto(_cgcx: &CodegenContext, _prof: &SelfProfilerRef, _incr_comp_session: Option<&BorrowedIncrCompSession>, _dcx: DiagCtxtHandle<'_>, _exported_symbols_for_lto: &[String], _each_linked_rlib_for_lto: &[PathBuf], _modules: Vec<ThinLtoInput<Self>>) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        (vec![], vec![])
    }

    fn optimize(_cgcx: &CodegenContext, _prof: &SelfProfilerRef, _shared_emitter: &SharedEmitter, _module: &mut ModuleCodegen<Self::Module>, _config: &ModuleConfig) {}

    fn optimize_and_codegen_thin(_cgcx: &CodegenContext, _prof: &SelfProfilerRef, _shared_emitter: &SharedEmitter, _tm_factory: TargetMachineFactoryFn<Self>, _thin: ThinModule<Self>) -> CompiledModule {
        unimplemented!("Thin LTO not implemented for cg_njvm")
    }

    fn codegen(cgcx: &CodegenContext, _prof: &SelfProfilerRef, _shared_emitter: &SharedEmitter, module: ModuleCodegen<Self::Module>, config: &ModuleConfig) -> CompiledModule {
        emit::codegen(cgcx, module, config)
    }

    fn serialize_module(module: Self::Module, _is_thin: bool) -> Self::ModuleBuffer {
        NjvmModuleBuffer(njvm_io::write_module(&module.ir))
    }
}
