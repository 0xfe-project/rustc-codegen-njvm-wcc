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
use std::path::PathBuf;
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
use rustc_codegen_ssa::{CompiledModule, CompiledModules, CrateInfo, ModuleCodegen, ModuleKind, TargetConfig};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_errors::DiagCtxtHandle;
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::{self, WorkProduct, WorkProductId, WorkProductMap};
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OutputFilenames, PrintRequest};
use rustc_session::{BorrowedIncrCompSession, EarlySession, IncrCompSession, Session};
use rustc_span::Symbol;

use crate::builder::Builder;
use crate::context::CodegenCx;
use crate::module::NjvmModule;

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

    fn codegen_allocator<'tcx>(&self, tcx: TyCtxt<'tcx>, module_name: &str, methods: &[AllocatorMethod]) -> NjvmModule {
        let mut module = NjvmModule::new(module_name.to_string(), cg_common::emit_portable_nir());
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
                let mut cx = CodegenCx::new(tcx, cgu, cgu_name.as_str(), cg_common::emit_portable_nir());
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
