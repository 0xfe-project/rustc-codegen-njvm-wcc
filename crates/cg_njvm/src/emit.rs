use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use cg_common::{NjvmOptLevel, emit_metal_path, emit_nir_path, emit_spirv_path, gpu_kernel_filter};
use codegen_core::{
    ExternSymbolKind, RelocTarget, SectionId, StaticDataInput, SymbolKind, SymbolLinkage,
    TargetSpec,
};
use njvm::OptimizationLevel;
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

pub(crate) fn codegen(
    cgcx: &CodegenContext,
    module: ModuleCodegen<NjvmModule>,
    _config: &ModuleConfig,
) -> CompiledModule {
    let mut njvm_mod = module.module_llvm;
    njvm_mod.finalize_all_functions();

    let has_gpu_kernels = !njvm_mod.ir.gpu_kernels.is_empty();

    if let Some(nir_path) = emit_nir_path() {
        let nir_mod = if has_gpu_kernels {
            njvm_mod.build_gpu_nir_module()
        } else {
            njvm_mod.build_portable_nir_module()
        };
        let nir_bytes = njvm_io::write_module(&nir_mod);
        fs::write(&nir_path, &nir_bytes)
            .unwrap_or_else(|e| panic!("cg_njvm: failed to write {}: {e}", nir_path.display()));
    }

    let spv_out = emit_spirv_path();
    let metal_out = emit_metal_path();
    if has_gpu_kernels && (spv_out.is_some() || metal_out.is_some()) {
        let gpu_nir = njvm_mod.build_gpu_nir_module();
        njvm_ir::verify_module(&gpu_nir).unwrap_or_else(|e| {
            panic!(
                "cg_njvm: GPU IR verification failed for {}: {e:?}",
                module.name
            )
        });
        let gpu_mod =
            njvm_gpu_lower::lower_module_to_gpu(&gpu_nir, &njvm_gpu_lower::LowerOptions::default())
                .unwrap_or_else(|e| {
                    panic!("cg_njvm: njvm-gpu-lower failed for {}: {e}", module.name)
                });
        njvm_gpu_lower::verify_gpu_module(&gpu_mod).unwrap_or_else(|e| {
            panic!("cg_njvm: verify_gpu_module failed for {}: {e}", module.name)
        });
        let filter = gpu_kernel_filter();

        if let Some(spv_path) = spv_out {
            let treat_as_dir = spv_path.is_dir()
                || (filter.is_none()
                    && spv_path.extension().and_then(|e| e.to_str()) != Some("spv"));
            if treat_as_dir {
                fs::create_dir_all(&spv_path).unwrap_or_else(|e| {
                    panic!("cg_njvm: failed to create {}: {e}", spv_path.display())
                });
                for (idx, k) in gpu_mod.kernels.iter().enumerate() {
                    let spv_bytes =
                        njvm_spirv::emit_kernel_spirv(&gpu_mod, idx).unwrap_or_else(|e| {
                            panic!("cg_njvm: njvm-spirv failed for kernel '{}': {e}", k.name)
                        });
                    let out_file = spv_path.join(format!("{}.spv", k.name));
                    fs::write(&out_file, &spv_bytes).unwrap_or_else(|e| {
                        panic!("cg_njvm: failed to write {}: {e}", out_file.display())
                    });
                }
            } else {
                let idx = match filter.as_deref() {
                    Some(name) => gpu_mod
                        .kernels
                        .iter()
                        .position(|k| k.name == name)
                        .unwrap_or_else(|| {
                            panic!("cg_njvm: GPU kernel '{name}' not found in {}", module.name)
                        }),
                    None => 0,
                };
                let spv_bytes = njvm_spirv::emit_kernel_spirv(&gpu_mod, idx).unwrap_or_else(|e| {
                    panic!("cg_njvm: njvm-spirv failed for {}: {e}", module.name)
                });
                if let Some(parent) = spv_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    let _ = fs::create_dir_all(parent);
                }
                fs::write(&spv_path, &spv_bytes).unwrap_or_else(|e| {
                    panic!("cg_njvm: failed to write {}: {e}", spv_path.display())
                });
            }
        }

        if let Some(metal_path) = metal_out {
            let treat_as_dir = metal_path.is_dir()
                || (filter.is_none()
                    && metal_path.extension().and_then(|e| e.to_str()) != Some("metal"));
            if treat_as_dir {
                fs::create_dir_all(&metal_path).unwrap_or_else(|e| {
                    panic!("cg_njvm: failed to create {}: {e}", metal_path.display())
                });
                for (idx, k) in gpu_mod.kernels.iter().enumerate() {
                    let msl = njvm_metal::emit_kernel_msl(&gpu_mod, idx).unwrap_or_else(|e| {
                        panic!("cg_njvm: njvm-metal failed for kernel '{}': {e}", k.name)
                    });
                    let out_file = metal_path.join(format!("{}.metal", k.name));
                    fs::write(&out_file, msl.as_bytes()).unwrap_or_else(|e| {
                        panic!("cg_njvm: failed to write {}: {e}", out_file.display())
                    });
                }
            } else {
                let idx = match filter.as_deref() {
                    Some(name) => gpu_mod
                        .kernels
                        .iter()
                        .position(|k| k.name == name)
                        .unwrap_or_else(|| {
                            panic!("cg_njvm: GPU kernel '{name}' not found in {}", module.name)
                        }),
                    None => 0,
                };
                let msl = njvm_metal::emit_kernel_msl(&gpu_mod, idx).unwrap_or_else(|e| {
                    panic!("cg_njvm: njvm-metal failed for {}: {e}", module.name)
                });
                if let Some(parent) = metal_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    let _ = fs::create_dir_all(parent);
                }
                fs::write(&metal_path, msl.as_bytes()).unwrap_or_else(|e| {
                    panic!("cg_njvm: failed to write {}: {e}", metal_path.display())
                });
            }
        }
    }

    if has_gpu_kernels {
        let obj_bytes = emit_empty_elf64_object();
        let obj_path: PathBuf = cgcx
            .output_filenames
            .temp_path_ext_for_cgu("o", &module.name);
        fs::write(&obj_path, &obj_bytes)
            .unwrap_or_else(|e| panic!("cg_njvm: failed to write {}: {e}", obj_path.display()));
        return CompiledModule {
            name: module.name,
            kind: ModuleKind::Regular,
            object: Some(obj_path),
            dwarf_object: None,
            bytecode: None,
            assembly: None,
            llvm_ir: None,
            global_asm_object: None,
        };
    }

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

    let mut aot_mod = njvm_mod.ir.clone();
    aot_mod.target_layout = njvm_ir::TargetLayout::linux_x86_64();
    let weak_exports = std::mem::take(&mut aot_mod.weak_exports);
    aot_mod = njvm_ir::lower_module(&aot_mod)
        .unwrap_or_else(|e| panic!("cg_njvm: lower_module failed for {}: {e:?}", module.name));
    njvm_ir::verify_module(&aot_mod)
        .unwrap_or_else(|e| panic!("cg_njvm: verify_module failed for {}: {e:?}", module.name));

    let num_attached = sections.len();
    let target = TargetSpec::linux_x86_64_native();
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

/// Minimal valid ELF64 relocatable object (`ET_REL`) emitted as a placeholder when a CGU
/// contains GPU kernels compiled to `.nir` / `.spv` rather than x86_64 native code.
fn emit_empty_elf64_object() -> Vec<u8> {
    let shstrtab: &[u8] = b" .note.GNU-stack .shstrtab ";
    let shstr_off: u64 = 64;
    let shstr_len: u64 = shstrtab.len() as u64;
    let shoff: u64 = (shstr_off + shstr_len + 7) & !7;
    let mut out = Vec::with_capacity((shoff as usize) + 3 * 64);
    out.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&1u16.to_le_bytes()); // ET_REL
    out.extend_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    out.extend_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    out.extend_from_slice(&0u64.to_le_bytes()); // e_entry
    out.extend_from_slice(&0u64.to_le_bytes()); // e_phoff
    out.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
    out.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    out.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
    out.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&3u16.to_le_bytes()); // e_shnum
    out.extend_from_slice(&2u16.to_le_bytes()); // e_shstrndx
    out.extend_from_slice(shstrtab);
    out.resize(shoff as usize, 0);
    // Section 0: SHT_NULL
    out.resize(out.len() + 64, 0);
    // Section 1: .note.GNU-stack (SHT_PROGBITS = 1)
    let mut push_shdr = |name: u32, ty: u32, off: u64, sz: u64, align: u64| {
        out.extend_from_slice(&name.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // flags
        out.extend_from_slice(&0u64.to_le_bytes()); // addr
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // link
        out.extend_from_slice(&0u32.to_le_bytes()); // info
        out.extend_from_slice(&align.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // entsize
    };
    push_shdr(1, 1, shstr_off, 0, 1);
    // Section 2: .shstrtab (SHT_STRTAB = 3)
    push_shdr(17, 3, shstr_off, shstr_len, 1);
    out
}
