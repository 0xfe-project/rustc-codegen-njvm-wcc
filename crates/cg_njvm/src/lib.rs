//! Direct Rust MIR -> NJVM-IR codegen backend (zero C intermediary).
#![allow(dead_code, unreachable_pub)]
#![feature(rustc_private)]

extern crate rustc_ast;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_driver;
extern crate rustc_errors;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;

use std::any::Any;
use std::path::PathBuf;
use std::time::Instant;

use rustc_ast::expand::allocator::AllocatorMethod;
use rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder;
use rustc_codegen_ssa::back::link::link_binary;
use rustc_codegen_ssa::back::lto::ThinModule;
use rustc_codegen_ssa::back::write::{
    CodegenContext, FatLtoInput, ModuleConfig, SharedEmitter, TargetMachineFactoryFn, ThinLtoInput,
};
use rustc_codegen_ssa::traits::*;
use rustc_codegen_ssa::{
    CompiledModule, CompiledModules, CrateInfo, ModuleCodegen, ModuleKind, TargetConfig,
};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_errors::DiagCtxtHandle;
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::{self, WorkProduct, WorkProductMap};
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OutputFilenames, PrintRequest};
use rustc_session::{BorrowedIncrCompSession, EarlySession, IncrCompSession, Session};
use rustc_span::Symbol;

mod emit;
mod mir_lower;
mod module;

use module::{NjvmModule, NjvmModuleBuffer};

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
    fn name(&self) -> &'static str {
        "njvm"
    }

    fn target_cpu(&self, _sess: &Session) -> String {
        "generic".to_string()
    }

    fn target_config(&self, sess: &EarlySession) -> TargetConfig {
        cg_common::default_target_config(sess)
    }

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
        crate_info: CrateInfo,
        metadata: EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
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

    fn codegen_allocator<'tcx>(
        &self,
        _tcx: TyCtxt<'tcx>,
        module_name: &str,
        _methods: &[AllocatorMethod],
    ) -> NjvmModule {
        NjvmModule::new(module_name.to_string(), cg_common::emit_portable_nir())
    }

    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<NjvmModule>, u64) {
        let start = Instant::now();
        let dep_node = tcx.codegen_unit(cgu_name).codegen_dep_node(tcx);
        let (module, _) = tcx.dep_graph.with_task(
            dep_node,
            tcx,
            || {
                let cgu = tcx.codegen_unit(cgu_name);
                let mut njvm_mod = NjvmModule::new(cgu_name.to_string(), cg_common::emit_portable_nir());
                let mono_items = cgu.items_in_deterministic_order(tcx);
                for &(item, _) in &mono_items {
                    if let MonoItem::Fn(instance) = item {
                        mir_lower::predefine_fn(tcx, &mut njvm_mod, instance);
                    }
                }
                for &(item, _) in &mono_items {
                    if let MonoItem::Fn(instance) = item {
                        mir_lower::lower_fn(tcx, &mut njvm_mod, instance);
                    }
                }
                ModuleCodegen {
                    name: cgu_name.to_string(),
                    module_llvm: njvm_mod,
                    kind: ModuleKind::Regular,
                }
            },
            Some(dep_graph::hash_result),
        );
        (module, start.elapsed().as_nanos() as u64)
    }
}

impl WriteBackendMethods for NjvmCodegenBackend {
    type Module = NjvmModule;
    type TargetMachine = ();
    type ModuleBuffer = NjvmModuleBuffer;
    type ThinData = ();

    fn target_machine_factory(&self, _sess: &Session) -> TargetMachineFactoryFn<Self> {
        std::sync::Arc::new(|_dcx, _config| ())
    }

    fn optimize_and_codegen_fat_lto(
        _sess: &Session,
        cgcx: &CodegenContext,
        _shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        mut modules: Vec<FatLtoInput<Self>>,
    ) -> CompiledModule {
        match modules.remove(0) {
            FatLtoInput::InMemory(m) => emit::codegen(cgcx, m, &cgcx.module_config),
            FatLtoInput::Serialized { name, .. } => {
                emit::codegen(cgcx, ModuleCodegen { name, module_llvm: NjvmModule::new("lto".into(), false), kind: ModuleKind::Regular }, &cgcx.module_config)
            }
        }
    }

    fn run_thin_lto(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _incr_comp_session: Option<&BorrowedIncrCompSession>,
        _dcx: DiagCtxtHandle<'_>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        let mut copy_jobs = Vec::new();
        let mut names = Vec::new();
        let mut serialized = Vec::new();
        for input in modules {
            match input {
                ThinLtoInput::Red { name, buffer } => {
                    names.push(std::ffi::CString::new(name.as_str()).unwrap());
                    serialized.push(buffer);
                }
                ThinLtoInput::Green { wp, .. } => copy_jobs.push(wp),
            }
        }
        let shared = std::sync::Arc::new(rustc_codegen_ssa::back::lto::ThinShared {
            data: (),
            modules: serialized,
            module_names: names,
        });
        let thin = (0..shared.module_names.len()).map(|idx| ThinModule { shared: shared.clone(), idx }).collect();
        (thin, copy_jobs)
    }

    fn optimize(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _module: &mut ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) {}

    fn optimize_and_codegen_thin(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        thin: ThinModule<Self>,
    ) -> CompiledModule {
        let name = thin.name().to_string();
        let m = ModuleCodegen { name: name.clone(), module_llvm: NjvmModule::new(name, false), kind: ModuleKind::Regular };
        emit::codegen(cgcx, m, &cgcx.module_config)
    }

    fn codegen(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        module: ModuleCodegen<Self::Module>,
        config: &ModuleConfig,
    ) -> CompiledModule {
        emit::codegen(cgcx, module, config)
    }

    fn serialize_module(module: Self::Module, _is_thin: bool) -> Self::ModuleBuffer {
        let bytes = njvm_io::write_module(&module.ir);
        NjvmModuleBuffer(bytes)
    }
}