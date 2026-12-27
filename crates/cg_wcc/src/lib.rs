//! Rust-to-C transpiler codegen backend.
//!
//! This backend generates C source code from Rust's MIR, then compiles
//! the C code with a system C compiler to produce object files.

#![allow(dead_code, unreachable_pub)]
#![feature(rustc_private)]

extern crate rustc_driver;
extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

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
use rustc_codegen_ssa::traits::*;
use rustc_codegen_ssa::{CompiledModule, CompiledModules, CrateInfo, ModuleCodegen, ModuleKind, TargetConfig};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_errors::DiagCtxtHandle;
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::{self, WorkProduct, WorkProductMap};
use rustc_middle::ty::TyCtxt;
use rustc_session::{BorrowedIncrCompSession, EarlySession, IncrCompSession, Session};
use rustc_session::config::{OutputFilenames, PrintRequest};
use rustc_span::Symbol;

mod allocator;
mod builder;
mod builtins;
mod c_ast;
mod consts;
mod context;
mod debuginfo;
mod intrinsic;
mod module;
mod native_stubs;
mod type_of;
mod types;
mod values;
mod write;

use builder::Builder;
use context::CodegenCx;
use module::{CModule, CModuleBuffer};

// =====================================================================
// The main codegen backend
// =====================================================================

#[derive(Clone)]
pub struct CCodegenBackend(());

impl CCodegenBackend {
    pub fn new() -> Box<dyn CodegenBackend> {
        Box::new(CCodegenBackend(()))
    }
}

/// Entry point for loading this backend from the sysroot as a dylib.
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    CCodegenBackend::new()
}

impl CodegenBackend for CCodegenBackend {
    fn name(&self) -> &'static str {
        "c"
    }

    fn target_cpu(&self, _sess: &Session) -> String {
        "generic".to_string()
    }

    fn target_config(&self, sess: &EarlySession) -> TargetConfig {
        cg_common::default_target_config(sess)
    }

    fn codegen_crate<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Box<dyn Any> {
        Box::new(rustc_codegen_ssa::base::codegen_crate(
            CCodegenBackend(()),
            tcx,
        ))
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
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<CCodegenBackend>>()
            .expect("Expected CCodegenBackend's OngoingCodegen, found Box<Any>")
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
        // Emit the final Makefile with complete dependency info.
        write::emit_final_makefile(&crate_info, outputs);

        // The C backend's setjmp/longjmp unwind mechanism requires that
        // __rustc_unwind_chain (TLS), _Unwind_RaiseException, and __rust_try
        // are shared between the binary and any dylibs (e.g. libstd.so).
        // By default, the version script's `local: *` makes them local.
        // Add them to the export list so they appear in the `global:` section.
        use rustc_codegen_ssa::SymbolExport;
        use rustc_middle::middle::exported_symbols::SymbolExportKind;
        for crate_type in crate_info.crate_types.clone() {
            if let Some(syms) = crate_info.exported_symbols.get_mut(&crate_type) {
                for name in [
                    "__rustc_unwind_chain",
                    "_Unwind_RaiseException",
                    "__rust_try",
                ] {
                    syms.push(SymbolExport {
                        name: name.to_string(),
                        kind: SymbolExportKind::Text,
                        link_name: None,
                    });
                }
            }
        }

        // Proceed with normal linking.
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

// =====================================================================
// ExtraBackendMethods
// =====================================================================

impl ExtraBackendMethods for CCodegenBackend {
    type Module = CModule;

    fn codegen_allocator<'tcx>(
        &self,
        _tcx: TyCtxt<'tcx>,
        module_name: &str,
        methods: &[AllocatorMethod],
    ) -> CModule {
        let mut module = CModule::new(module_name.to_string());
        allocator::codegen(_tcx, &mut module, module_name, methods);
        module
    }

    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<CModule>, u64) {
        compile_codegen_unit(tcx, cgu_name)
    }
}

/// Compile a single codegen unit to a CModule.
fn compile_codegen_unit(tcx: TyCtxt<'_>, cgu_name: Symbol) -> (ModuleCodegen<CModule>, u64) {
    let start_time = Instant::now();

    let dep_node = tcx.codegen_unit(cgu_name).codegen_dep_node(tcx);
    let (module, _) = tcx.dep_graph.with_task(
        dep_node,
        tcx,
        || module_codegen(tcx, cgu_name),
        Some(dep_graph::hash_result),
    );
    let cost = start_time.elapsed().as_nanos() as u64;

    fn module_codegen(tcx: TyCtxt<'_>, cgu_name: Symbol) -> ModuleCodegen<CModule> {
        let cgu = tcx.codegen_unit(cgu_name);

        let mut cx = CodegenCx::new(tcx, cgu, cgu_name.as_str());

        // Predefine all mono items (forward declarations)
        let mono_items = cx.codegen_unit.items_in_deterministic_order(cx.tcx);
        for &(mono_item, data) in &mono_items {
            mono_item.predefine::<Builder<'_, '_>>(
                &mut cx,
                cgu_name.as_str(),
                data.linkage,
                data.visibility,
            );
        }

        // Define all mono items (generate code)
        for &(mono_item, item_data) in &mono_items {
            mono_item.define::<Builder<'_, '_>>(&mut cx, cgu_name.as_str(), item_data);
        }

        // Create entry wrapper (main)
        maybe_create_entry_wrapper::<Builder<'_, '_>>(&cx, cx.codegen_unit);

        // Finalize any open functions
        let open_fn_names: Vec<_> = cx.module.borrow().open_functions.keys().cloned().collect();
        {
            let types = cx.types.borrow();
            for name in open_fn_names {
                cx.module.borrow_mut().finalize_function(&name, &types);
            }
        }

        let mut module = cx.module.into_inner();
        module.types = cx.types.into_inner();
        module.values = cx.values.into_inner();
        ModuleCodegen {
            name: cgu_name.to_string(),
            module_llvm: module,
            kind: ModuleKind::Regular,
        }
    }

    (module, cost)
}

// =====================================================================
// WriteBackendMethods
// =====================================================================

impl WriteBackendMethods for CCodegenBackend {
    type Module = CModule;
    type TargetMachine = ();
    type ModuleBuffer = CModuleBuffer;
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
        modules: Vec<FatLtoInput<Self>>,
    ) -> CompiledModule {
        let mut sources: Vec<String> = Vec::new();
        let mut base: Option<ModuleCodegen<CModule>> = None;
        for input in modules {
            match input {
                FatLtoInput::InMemory(m) => {
                    sources.push(m.module_llvm.to_c_source());
                    if base.is_none() {
                        base = Some(m);
                    }
                }
                FatLtoInput::Serialized { name: _, bitcode_path } => {
                    let src = std::fs::read_to_string(&bitcode_path)
                        .unwrap_or_else(|_| "/* unreadable serialized module */".to_string());
                    sources.push(src);
                }
            }
        }
        let mut base = base.expect("no modules for fat LTO");
        let combined = sources.join("\n/* --- fat LTO module boundary --- */\n");
        base.module_llvm.precompiled_source = Some(combined);
        write::codegen(cgcx, base, &cgcx.module_config)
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
        use std::ffi::CString;
        let mut names: Vec<CString> = Vec::new();
        let mut serialized: Vec<SerializedModule<Self::ModuleBuffer>> = Vec::new();
        let mut copy_jobs: Vec<WorkProduct> = Vec::new();
        for input in modules {
            match input {
                ThinLtoInput::Red { name, buffer } => {
                    names.push(CString::new(name.as_str()).unwrap());
                    serialized.push(buffer);
                }
                ThinLtoInput::Green { wp, .. } => {
                    copy_jobs.push(wp);
                }
            }
        }
        let shared = std::sync::Arc::new(rustc_codegen_ssa::back::lto::ThinShared {
            data: (),
            modules: serialized,
            module_names: names,
        });
        let thin_modules: Vec<_> = (0..shared.module_names.len())
            .map(|idx| ThinModule {
                shared: shared.clone(),
                idx,
            })
            .collect();
        (thin_modules, copy_jobs)
    }

    fn optimize(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _module: &mut ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) {
        // The C compiler handles optimization; nothing to do here.
    }

    fn optimize_and_codegen_thin(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        thin: ThinModule<Self>,
    ) -> CompiledModule {
        let name = thin.name().to_string();
        let mut module = CModule::new(name.clone());
        module.precompiled_source =
            Some(String::from_utf8(thin.data().to_vec()).unwrap_or_default());
        let mc = ModuleCodegen {
            name,
            module_llvm: module,
            kind: ModuleKind::Regular,
        };
        write::codegen(cgcx, mc, &cgcx.module_config)
    }

    fn codegen(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        module: ModuleCodegen<Self::Module>,
        config: &ModuleConfig,
    ) -> CompiledModule {
        write::codegen(cgcx, module, config)
    }

    fn serialize_module(module: Self::Module, _is_thin: bool) -> Self::ModuleBuffer {
        let source = module.to_c_source();
        CModuleBuffer::new(&source)
    }
}
