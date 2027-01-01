use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use cg_common::NjvmOptLevel;
use codegen_core::{
    ExternSymbolKind, RelocTarget, SectionId, StaticDataInput, SymbolKind, SymbolLinkage,
    TargetSpec,
};
use njvm::OptimizationLevel;
use njvm_ir::TargetLayout;
use rustc_codegen_ssa::back::write::{CodegenContext, ModuleConfig};
use rustc_codegen_ssa::{CompiledModule, ModuleCodegen, ModuleKind};

use crate::module::{NjvmModule, StaticRelocTarget};

fn to_njvm_opt(lvl: NjvmOptLevel) -> OptimizationLevel {
    match lvl {
        NjvmOptLevel::O0 => OptimizationLevel::O0,
        NjvmOptLevel::O1 => OptimizationLevel::O1,
        NjvmOptLevel::O2 => OptimizationLevel::O2,
        NjvmOptLevel::O3 => OptimizationLevel::O3,
    }
}

fn target_spec_and_layout(cgcx: &CodegenContext) -> (TargetSpec, TargetLayout) {
    let is_arm64 = cgcx.target_arch == "aarch64";
    if cgcx.target_is_like_darwin {
        if is_arm64 {
            (TargetSpec::darwin_arm64_aot(), TargetLayout::darwin_arm64())
        } else {
            (TargetSpec::darwin_x86_64_aot(), TargetLayout::darwin_x86_64())
        }
    } else if cgcx.is_pe_coff {
        if is_arm64 {
            (TargetSpec::windows_arm64_aot(), TargetLayout::windows_arm64())
        } else {
            (TargetSpec::windows_x86_64_aot(), TargetLayout::windows_x86_64())
        }
    } else if is_arm64 {
        (TargetSpec::linux_arm64_native(), TargetLayout::linux_arm64())
    } else {
        (TargetSpec::linux_x86_64_native(), TargetLayout::linux_x86_64())
    }
}

pub(crate) fn codegen(
    cgcx: &CodegenContext,
    module: ModuleCodegen<NjvmModule>,
    _config: &ModuleConfig,
) -> CompiledModule {
    let mut njvm_mod = module.module_llvm;
    njvm_mod.finalize_all_functions();

    let (target, target_layout) = target_spec_and_layout(cgcx);
    let has_gpu_kernels = !njvm_mod.ir.gpu_kernels.is_empty();

    // Compile device kernels to the single target-native shader format
    // (Linux/Windows: SPIR-V 1.5; macOS: MSL 3.x) for Fat Object .rodata embedding.
    let embedded_gpu_kernels = if has_gpu_kernels {
        let gpu_nir = njvm_mod.build_gpu_nir_module();
        njvm_ir::verify_module(&gpu_nir).unwrap_or_else(|e| {
            panic!("cg_njvm: GPU IR verification failed for {}: {e:?}", module.name)
        });
        njvm::gpu_embed::compile_gpu_kernels_for_target(target, &gpu_nir).unwrap_or_else(|e| {
            panic!("cg_njvm: GPU kernel compilation failed for {}: {e:?}", module.name)
        })
    } else {
        Vec::new()
    };

    let mut sections: Vec<StaticDataInput> = Vec::new();
    let mut obj_sec_indices: Vec<usize> = Vec::new();
    let mut tls_data: Vec<u8> = Vec::new();
    let mut tls_bss_size: u64 = 0;
    let mut tls_obj_offsets: Vec<(usize, bool, u64)> = Vec::new();

    for (i, obj) in njvm_mod.static_objects.iter().enumerate() {
        let align = obj.align.max(1).next_power_of_two();
        if obj.is_tls {
            let a = align as u64;
            if obj.is_bss {
                tls_bss_size = (tls_bss_size + a - 1) & !(a - 1);
                tls_obj_offsets.push((i, true, tls_bss_size));
                tls_bss_size += obj.bytes.len().max(1) as u64;
            } else {
                let pad = ((a as usize) - (tls_data.len() % (a as usize))) % (a as usize);
                tls_data.resize(tls_data.len() + pad, 0);
                let off = tls_data.len() as u64;
                tls_data.extend_from_slice(&obj.bytes);
                tls_obj_offsets.push((i, false, off));
            }
            continue;
        }
        let bind_opt = if !obj.is_local && obj.is_weak {
            None
        } else {
            Some(obj.bind_name.clone())
        };
        let sec = if obj.is_bss {
            StaticDataInput::bss(
                format!(".bss.{}", obj.bind_name),
                align,
                obj.bytes.len().max(1) as u64,
                bind_opt,
            )
        } else if obj.is_readonly {
            StaticDataInput::rodata(
                format!(".rodata.{}", obj.bind_name),
                align,
                obj.bytes.clone(),
                bind_opt,
            )
        } else {
            StaticDataInput::data(
                format!(".data.{}", obj.bind_name),
                align,
                obj.bytes.clone(),
                bind_opt,
            )
        };
        obj_sec_indices.push(i);
        sections.push(sec);
    }

    let tdata_pos = if !tls_data.is_empty() {
        let p = sections.len();
        sections.push(StaticDataInput::tls_data(
            ".tdata".to_string(),
            16,
            tls_data,
            None,
        ));
        Some(p)
    } else {
        None
    };
    let tbss_pos = if tls_bss_size > 0 {
        let p = sections.len();
        sections.push(StaticDataInput::tls_bss(
            ".tbss".to_string(),
            16,
            tls_bss_size,
            None,
        ));
        Some(p)
    } else {
        None
    };

    let mut aot_mod = njvm_mod.slice_host_module(target_layout);
    let weak_exports = std::mem::take(&mut aot_mod.weak_exports);
    aot_mod = njvm_ir::lower_module(&aot_mod)
        .unwrap_or_else(|e| panic!("cg_njvm: lower_module failed for {}: {e:?}", module.name));
    njvm_ir::verify_module(&aot_mod)
        .unwrap_or_else(|e| panic!("cg_njvm: verify_module failed for {}: {e:?}", module.name));

    let num_attached = sections.len();
    let opt = to_njvm_opt(NjvmOptLevel::from_env());
    let mut artifact = njvm::compile_artifact_with_options(target, &aot_mod, opt, sections, true)
        .unwrap_or_else(|e| {
            panic!(
                "cg_njvm: compile_artifact failed for {}: {e:?}",
                module.name
            )
        });

    let attached_start = artifact.object.sections.len() - num_attached;
    let mut obj_to_sec: HashMap<usize, SectionId> = HashMap::new();
    let mut sym_to_sec: HashMap<String, SectionId> = HashMap::new();
    for (k, &obj_idx) in obj_sec_indices.iter().enumerate() {
        let sid = artifact.object.sections[attached_start + k].id;
        obj_to_sec.insert(obj_idx, sid);
        let obj = &njvm_mod.static_objects[obj_idx];
        sym_to_sec.insert(obj.bind_name.clone(), sid);
        sym_to_sec.insert(obj.name.clone(), sid);
    }
    let tdata_sec = tdata_pos.map(|p| artifact.object.sections[attached_start + p].id);
    let tbss_sec = tbss_pos.map(|p| artifact.object.sections[attached_start + p].id);

    for (obj_idx, obj) in njvm_mod.static_objects.iter().enumerate() {
        if obj.relocs.is_empty() || obj.is_tls {
            continue;
        }
        let Some(&owner_sec) = obj_to_sec.get(&obj_idx) else {
            continue;
        };
        for r in &obj.relocs {
            let target = match &r.target {
                StaticRelocTarget::LocalFunc(fname) => {
                    if let Some(&fidx) = njvm_mod.local_funcs.get(fname) {
                        let sym_id = artifact.metadata.functions[fidx as usize].symbol;
                        RelocTarget::LocalSymbol(sym_id)
                    } else {
                        let ext_id =
                            artifact.intern_extern_symbol(fname, ExternSymbolKind::Function);
                        RelocTarget::ExternSymbol(ext_id)
                    }
                }
                StaticRelocTarget::Symbol(sname) => {
                    if let Some(&tsec) = sym_to_sec.get(sname) {
                        RelocTarget::SectionOffset {
                            section: tsec,
                            offset: 0,
                        }
                    } else if let Some(&fidx) = njvm_mod.local_funcs.get(sname) {
                        let sym_id = artifact.metadata.functions[fidx as usize].symbol;
                        RelocTarget::LocalSymbol(sym_id)
                    } else {
                        let ext_id = artifact.intern_extern_symbol(sname, ExternSymbolKind::Data);
                        RelocTarget::ExternSymbol(ext_id)
                    }
                }
            };
            artifact.add_data_reloc(owner_sec, r.offset, target, r.addend);
        }
    }

    for (obj_idx, obj) in njvm_mod.static_objects.iter().enumerate() {
        if obj.is_local || obj.is_tls {
            continue;
        }
        let Some(&sid) = obj_to_sec.get(&obj_idx) else {
            continue;
        };
        let linkage = if obj.is_weak {
            SymbolLinkage::Weak
        } else {
            SymbolLinkage::Global
        };
        artifact.define_data_symbol(&obj.name, sid, 0, obj.bytes.len() as u64, linkage);
    }
    for (obj_idx, is_bss, off) in tls_obj_offsets {
        let obj = &njvm_mod.static_objects[obj_idx];
        if obj.is_local {
            continue;
        }
        let sid = if is_bss {
            tbss_sec.expect("tbss")
        } else {
            tdata_sec.expect("tdata")
        };
        let linkage = if obj.is_weak {
            SymbolLinkage::Weak
        } else {
            SymbolLinkage::Global
        };
        artifact.define_tls_symbol(&obj.name, sid, off, obj.bytes.len() as u64, linkage);
    }

    for w in &weak_exports {
        artifact.set_symbol_weak(w);
    }
    for sym in &mut artifact.object.symbols {
        if sym.linkage == SymbolLinkage::Local && sym.kind == SymbolKind::Function {
            sym.name = format!(".Lfunc{}", sym.id.0);
        }
    }

    // Attach embedded GPU descriptors/blobs after all host static relocations are registered
    // so both code and static-data references to __njvm_gpu_desc_<sym> / __njvm_gpu_blob_<sym>
    // are rewritten cleanly to local symbols without duplicate undefined extern symbols.
    if !embedded_gpu_kernels.is_empty() {
        njvm::gpu_embed::attach_gpu_kernels(&mut artifact, &embedded_gpu_kernels);
    }

    let obj_bytes = aot_core::emit_artifact_object(&artifact)
        .unwrap_or_else(|e| panic!("cg_njvm: emit_artifact_object failed: {e:?}"));
    let obj_path: PathBuf = cgcx
        .output_filenames
        .temp_path_ext_for_cgu("o", &module.name);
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
