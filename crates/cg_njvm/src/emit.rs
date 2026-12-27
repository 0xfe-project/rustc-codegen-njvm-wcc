use std::fs;
use std::path::PathBuf;

use cg_common::{emit_nir_path, NjvmOptLevel};
use codegen_core::{SectionKind, StaticDataInput, TargetSpec};
use njvm::OptimizationLevel;
use njvm_ir::{ConstVal, Expr, ExternGlobal, Module, Type};
use rustc_codegen_ssa::back::write::{CodegenContext, ModuleConfig};
use rustc_codegen_ssa::{CompiledModule, ModuleCodegen, ModuleKind};

use crate::module::NjvmModule;

fn to_njvm_opt(lvl: NjvmOptLevel) -> OptimizationLevel {
    match lvl {
        NjvmOptLevel::O0 => OptimizationLevel::O0,
        NjvmOptLevel::O1 => OptimizationLevel::O1,
        NjvmOptLevel::O2 => OptimizationLevel::O2,
        NjvmOptLevel::O3 => OptimizationLevel::O3,
    }
}

fn prepare_for_aot(orig: &Module) -> (Module, Vec<u8>) {
    let mut m = orig.clone();
    let mut rodata = Vec::new();
    let mut rodata_base = 0u32;
    if let Some(seg) = m.data.first() {
        rodata = seg.bytes.clone();
        if let njvm_ir::SegmentMode::Active {
            offset: njvm_ir::InitExpr::Const(ConstVal::I32(off)),
            ..
        } = seg.mode
        {
            rodata_base = off as u32;
        }
    }
    m.data.clear();
    m.memories.clear();
    m.globals.clear();
    m.stack_pointer = None;

    if !rodata.is_empty() {
        let gidx = m.extern_globals.len() as u32;
        m.extern_globals.push(ExternGlobal {
            name: "__cg_njvm_rodata".to_string(),
            ty: Type::Ptr,
            mutable: false,
            size: rodata.len() as u32,
            align: 8,
        });
        let base_delta = rodata_base as i64;
        fn rewrite_expr(e: &mut Expr, gidx: u32, base_delta: i64) {
            match e {
                Expr::GlobalGet(1) => {
                    *e = Expr::Binary {
                        op: njvm_ir::BinaryOp::Sub,
                        lhs: Box::new(Expr::ExternGlobalAddr(gidx)),
                        rhs: Box::new(Expr::Const { ty: Type::Ptr, val: ConstVal::I64(base_delta) }),
                        ty: Type::Ptr,
                    };
                }
                _ => e.visit_operands_mut(&mut |child| rewrite_expr(child, gidx, base_delta)),
            }
        }
        for f in &mut m.functions {
            for op in &mut f.body {
                njvm_ir::computed_goto::for_each_expr_mut(op, &mut |x| rewrite_expr(x, gidx, base_delta));
            }
        }
    }
    (m, rodata)
}

pub(crate) fn codegen(
    cgcx: &CodegenContext,
    module: ModuleCodegen<NjvmModule>,
    _config: &ModuleConfig,
) -> CompiledModule {
    let mut njvm_mod = module.module_llvm;
    njvm_mod.finalize_image();

    // 1. Optional portable .nir v1 dump (executes directly on Linux and Windows njvm-jit)
    if let Some(nir_path) = emit_nir_path() {
        let nir_bytes = njvm_io::write_module(&njvm_mod.ir);
        fs::write(&nir_path, &nir_bytes)
            .unwrap_or_else(|e| panic!("cg_njvm: failed to write {}: {e}", nir_path.display()));
    }

    // 2. In-process native .o compilation via njvm + aot_core (zero C compiler)
    let (mut aot_mod, rodata) = prepare_for_aot(&njvm_mod.ir);
    aot_mod = njvm_ir::lower_module(&aot_mod)
        .unwrap_or_else(|e| panic!("cg_njvm: lower_module failed: {e:?}"));
    njvm_ir::verify_module(&aot_mod)
        .unwrap_or_else(|e| panic!("cg_njvm: verify_module failed: {e:?}"));

    let mut static_sections = Vec::new();
    if !rodata.is_empty() {
        static_sections.push(StaticDataInput {
            section_name: ".rodata.__cg_njvm_rodata".to_string(),
            kind: SectionKind::Rodata,
            align: 8,
            bytes: rodata,
            bss_size: 0,
            bind_extern_symbol: Some("__cg_njvm_rodata".to_string()),
            symbol_bindings: Vec::new(),
        });
    }

    let target = TargetSpec::linux_x86_64_native();
    let opt = to_njvm_opt(NjvmOptLevel::from_env());
    let artifact = njvm::compile_artifact_with_options(target, &aot_mod, opt, static_sections, true)
        .unwrap_or_else(|e| panic!("cg_njvm: compile_artifact failed: {e:?}"));

    let obj_bytes = aot_core::emit_object(&artifact.object)
        .unwrap_or_else(|e| panic!("cg_njvm: emit_object failed: {e}"));
    let obj_path: PathBuf = cgcx.output_filenames.temp_path_ext_for_cgu("o", &module.name);
    fs::write(&obj_path, &obj_bytes)
        .unwrap_or_else(|e| panic!("cg_njvm: failed to write {}: {e}", obj_path.display()));

    CompiledModule {
        name: module.name,
        kind: ModuleKind::Regular,
        object: Some(obj_path),
        dwarf_object: None,
        bytecode: None,
        assembly: None,
        llvm_ir: None,
        global_asm_object: None,
    }
}