use rustc_abi::Size;
use rustc_codegen_ssa::traits::*;
use rustc_hir::def_id::DefId;
use rustc_middle::mir::interpret;
use rustc_middle::ty::Instance;
use rustc_middle::ty::layout::HasTypingEnv;

use crate::context::CodegenCx;
use crate::module::{StaticObject, StaticReloc, StaticRelocTarget};
use crate::types::{NjTypeKind, TypeRef};
use crate::values::{ValKind, ValueRef};

impl<'tcx> CodegenCx<'tcx> {
    pub(crate) fn intern_const_alloc(
        &self,
        alloc: rustc_middle::mir::interpret::ConstAllocation<'_>,
        explicit_name: Option<(String, bool, bool, bool)>, // (name, is_tls, is_local, is_weak)
    ) -> ValueRef {
        let init = alloc.inner();
        let alloc_len = init.len();
        let align = (init.align.bytes() as u32).max(1);
        let bytes = init
            .inspect_with_uninit_and_ptr_outside_interpreter(0..alloc_len)
            .to_vec();

        let (name, bind_name, is_tls, is_local, is_weak) = match explicit_name {
            Some((n, tls, local, weak)) => (n.clone(), n, tls, local, weak),
            None => {
                let n = self.module.borrow_mut().next_anon_name("const");
                (n.clone(), n, false, true, false)
            }
        };

        let mut relocs = Vec::new();
        for &(reloc_offset, prov) in init.provenance().ptrs().iter() {
            let reloc_off = reloc_offset.bytes() as usize;
            let ptr_bytes = init.inspect_with_uninit_and_ptr_outside_interpreter(
                reloc_off..(reloc_off + 8).min(alloc_len),
            );
            let mut arr = [0u8; 8];
            arr[..ptr_bytes.len()].copy_from_slice(ptr_bytes);
            let addend = u64::from_le_bytes(arr) as i64;

            match self.tcx.global_alloc(prov.alloc_id()) {
                interpret::GlobalAlloc::Function { instance, .. } => {
                    let sym = self.tcx.symbol_name(instance).name.to_string();
                    let _ = self.get_fn(instance);
                    let is_loc_fn = self.module.borrow().local_funcs.contains_key(&sym);
                    let target = if is_loc_fn {
                        StaticRelocTarget::LocalFunc(sym)
                    } else {
                        StaticRelocTarget::Symbol(sym)
                    };
                    relocs.push(StaticReloc {
                        offset: reloc_off as u64,
                        target,
                        addend,
                    });
                }
                interpret::GlobalAlloc::Static(sid) => {
                    let sym = self.tcx.symbol_name(Instance::mono(self.tcx, sid)).name.to_string();
                    relocs.push(StaticReloc {
                        offset: reloc_off as u64,
                        target: StaticRelocTarget::Symbol(sym),
                        addend,
                    });
                }
                interpret::GlobalAlloc::Memory(inner_alloc) => {
                    let inner_val = self.intern_const_alloc(inner_alloc, None);
                    if let ValKind::SymbolAddr { name: inner_name, offset, .. } =
                        self.values.borrow().get(inner_val).kind.clone()
                    {
                        relocs.push(StaticReloc {
                            offset: reloc_off as u64,
                            target: StaticRelocTarget::Symbol(inner_name),
                            addend: addend.wrapping_add(offset),
                        });
                    }
                }
                interpret::GlobalAlloc::VTable(ty, dyn_ty) => {
                    let vtable_alloc = self
                        .tcx
                        .global_alloc(self.tcx.vtable_allocation((
                            ty,
                            dyn_ty.principal().map(|p| {
                                self.tcx.instantiate_bound_regions_with_erased(p)
                            }),
                        )))
                        .unwrap_memory();
                    let inner_val = self.intern_const_alloc(vtable_alloc, None);
                    if let ValKind::SymbolAddr { name: inner_name, offset, .. } =
                        self.values.borrow().get(inner_val).kind.clone()
                    {
                        relocs.push(StaticReloc {
                            offset: reloc_off as u64,
                            target: StaticRelocTarget::Symbol(inner_name),
                            addend: addend.wrapping_add(offset),
                        });
                    }
                }
                interpret::GlobalAlloc::TypeId { .. } => {
                    // Raw hash already resides in bytes; no relocation needed.
                }
            }
        }

        let is_readonly = relocs.is_empty() && !is_tls && is_local;
        let is_bss = relocs.is_empty() && !bytes.is_empty() && bytes.iter().all(|&b| b == 0) && !is_readonly;
        let mut final_bytes = bytes;
        // Zero out pointer slot bytes where ELF RELA addend carries the full addend
        for r in &relocs {
            let off = r.offset as usize;
            if off + 8 <= final_bytes.len() {
                final_bytes[off..off + 8].fill(0);
            }
        }

        self.module.borrow_mut().add_static_object(StaticObject {
            name: name.clone(),
            bind_name: bind_name.clone(),
            bytes: final_bytes,
            align,
            is_readonly,
            is_bss,
            is_tls,
            is_local,
            is_weak,
            relocs,
        });

        self.alloc_val(
            ValKind::SymbolAddr {
                name: bind_name,
                offset: 0,
                is_tls,
            },
            self.type_ptr(),
        )
    }

    pub(crate) fn intern_bytes(&self, data: &[u8], align: u32) -> ValueRef {
        let name = self.module.borrow_mut().next_anon_name("str");
        self.module.borrow_mut().add_static_object(StaticObject {
            name: name.clone(),
            bind_name: name.clone(),
            bytes: data.to_vec(),
            align: align.max(1),
            is_readonly: true,
            is_bss: false,
            is_tls: false,
            is_local: true,
            is_weak: false,
            relocs: Vec::new(),
        });
        self.alloc_val(
            ValKind::SymbolAddr {
                name,
                offset: 0,
                is_tls: false,
            },
            self.type_ptr(),
        )
    }
}

impl<'tcx> ConstCodegenMethods for CodegenCx<'tcx> {
    fn const_null(&self, t: TypeRef) -> ValueRef {
        self.alloc_val(ValKind::Zero, t)
    }
    fn const_undef(&self, t: TypeRef) -> ValueRef {
        self.alloc_val(ValKind::Zero, t)
    }
    fn const_poison(&self, t: TypeRef) -> ValueRef {
        self.alloc_val(ValKind::Zero, t)
    }
    fn const_bool(&self, val: bool) -> ValueRef {
        let ty = self.intern_type(NjTypeKind::Bool);
        self.alloc_val(ValKind::IntConst(if val { 1 } else { 0 }), ty)
    }
    fn const_i8(&self, i: i8) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u8 as u128), self.type_i8())
    }
    fn const_i16(&self, i: i16) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u16 as u128), self.type_i16())
    }
    fn const_i32(&self, i: i32) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u32 as u128), self.type_i32())
    }
    fn const_i64(&self, i: i64) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u64 as u128), self.type_i64())
    }
    fn const_int(&self, t: TypeRef, i: i64) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as i128 as u128), t)
    }
    fn const_u8(&self, i: u8) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u128), self.type_i8())
    }
    fn const_u32(&self, i: u32) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u128), self.type_i32())
    }
    fn const_u64(&self, i: u64) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u128), self.type_i64())
    }
    fn const_u128(&self, i: u128) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i), self.type_i128())
    }
    fn const_usize(&self, i: u64) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u128), self.type_isize())
    }
    fn const_uint(&self, t: TypeRef, i: u64) -> ValueRef {
        self.alloc_val(ValKind::IntConst(i as u128), t)
    }
    fn const_uint_big(&self, t: TypeRef, u: u128) -> ValueRef {
        self.alloc_val(ValKind::IntConst(u), t)
    }
    fn const_real(&self, t: TypeRef, val: f64) -> ValueRef {
        self.alloc_val(ValKind::FloatConst(val), t)
    }
    fn const_str(&self, s: &str) -> (ValueRef, ValueRef) {
        let ptr = self.intern_bytes(s.as_bytes(), 1);
        let len = self.const_usize(s.len() as u64);
        (ptr, len)
    }
    fn const_struct(&self, elts: &[ValueRef], packed: bool) -> ValueRef {
        let fields: Vec<TypeRef> = elts.iter().map(|&v| self.val_ty(v)).collect();
        let (size, align) = self.types.borrow().compute_struct_layout(&fields, packed);
        let ty = self.intern_type(NjTypeKind::Struct { fields, packed, size, align });
        self.alloc_val(ValKind::ConstAggregate(elts.to_vec()), ty)
    }
    fn const_vector(&self, elts: &[ValueRef]) -> ValueRef {
        let elem = elts.first().map(|&v| self.val_ty(v)).unwrap_or_else(|| self.type_i8());
        let ty = self.intern_type(NjTypeKind::Vector { elem, len: elts.len() as u64 });
        self.alloc_val(ValKind::ConstAggregate(elts.to_vec()), ty)
    }
    fn const_to_opt_uint(&self, v: ValueRef) -> Option<u64> {
        self.values.borrow().as_u64(v)
    }
    fn const_to_opt_u128(&self, v: ValueRef, sign_ext: bool) -> Option<u128> {
        self.values.borrow().as_u128(v, sign_ext)
    }
    fn scalar_to_backend_with_pac(
        &self,
        cv: interpret::Scalar,
        layout: rustc_abi::Scalar,
        llty: TypeRef,
        _schema: Option<&rustc_session::PointerAuthSchema>,
    ) -> ValueRef {
        match cv {
            interpret::Scalar::Int(int) => {
                let bits = int.to_bits(layout.size(self));
                match layout.primitive() {
                    rustc_abi::Primitive::Float(f) if f.size().bits() == 32 => {
                        self.alloc_val(ValKind::FloatConst(f32::from_bits(bits as u32) as f64), llty)
                    }
                    rustc_abi::Primitive::Float(f) if f.size().bits() == 64 => {
                        self.alloc_val(ValKind::FloatConst(f64::from_bits(bits as u64)), llty)
                    }
                    _ => self.alloc_val(ValKind::IntConst(bits), llty),
                }
            }
            interpret::Scalar::Ptr(ptr, _size) => {
                let (prov, offset) = ptr.into_raw_parts();
                let off_bytes = offset.bytes() as i64;
                match self.tcx.global_alloc(prov.alloc_id()) {
                    interpret::GlobalAlloc::Function { instance, .. } => self.get_fn(instance),
                    interpret::GlobalAlloc::Static(def_id) => {
                        let sym = self.tcx.symbol_name(Instance::mono(self.tcx, def_id)).name.to_string();
                        let is_tls = self.tcx.is_thread_local_static(def_id);
                        self.alloc_val(
                            ValKind::SymbolAddr { name: sym, offset: off_bytes, is_tls },
                            llty,
                        )
                    }
                    interpret::GlobalAlloc::Memory(alloc) => {
                        let base = self.intern_const_alloc(alloc, None);
                        if off_bytes == 0 && self.val_ty(base) == llty {
                            base
                        } else if let ValKind::SymbolAddr { name, offset, is_tls } =
                            self.values.borrow().get(base).kind.clone()
                        {
                            self.alloc_val(
                                ValKind::SymbolAddr { name, offset: offset + off_bytes, is_tls },
                                llty,
                            )
                        } else {
                            base
                        }
                    }
                    interpret::GlobalAlloc::VTable(ty, dyn_ty) => {
                        let vtable_alloc = self
                            .tcx
                            .global_alloc(self.tcx.vtable_allocation((
                                ty,
                                dyn_ty.principal().map(|p| {
                                    self.tcx.instantiate_bound_regions_with_erased(p)
                                }),
                            )))
                            .unwrap_memory();
                        let base = self.intern_const_alloc(vtable_alloc, None);
                        if off_bytes == 0 && self.val_ty(base) == llty {
                            base
                        } else if let ValKind::SymbolAddr { name, offset, is_tls } =
                            self.values.borrow().get(base).kind.clone()
                        {
                            self.alloc_val(
                                ValKind::SymbolAddr { name, offset: offset + off_bytes, is_tls },
                                llty,
                            )
                        } else {
                            base
                        }
                    }
                    interpret::GlobalAlloc::TypeId { .. } => {
                        self.alloc_val(ValKind::IntConst(offset.bytes() as u128), llty)
                    }
                }
            }
        }
    }
    fn const_ptr_byte_offset(&self, val: ValueRef, offset: Size) -> ValueRef {
        if offset.bytes() == 0 {
            return val;
        }
        let info = self.values.borrow().get(val).clone();
        match info.kind {
            ValKind::SymbolAddr { name, offset: base_off, is_tls } => self.alloc_val(
                ValKind::SymbolAddr {
                    name,
                    offset: base_off + offset.bytes() as i64,
                    is_tls,
                },
                info.ty,
            ),
            ValKind::IntConst(v) => self.alloc_val(
                ValKind::IntConst(v.wrapping_add(offset.bytes() as u128)),
                info.ty,
            ),
            ValKind::Zero => self.alloc_val(ValKind::IntConst(offset.bytes() as u128), info.ty),
            _ => val,
        }
    }
}

impl<'tcx> StaticCodegenMethods for CodegenCx<'tcx> {
    fn static_addr_of(
        &self,
        alloc: interpret::ConstAllocation<'_>,
        _kind: Option<&str>,
    ) -> ValueRef {
        self.intern_const_alloc(alloc, None)
    }

    fn codegen_static(&mut self, def_id: DefId) {
        let instance = Instance::mono(self.tcx, def_id);
        let sym = self.tcx.symbol_name(instance).name.to_string();
        if self.maybe_register_gpu_shared_static(def_id, &sym) {
            let val = self.alloc_val(ValKind::SymbolAddr { name: sym, offset: 0, is_tls: false }, self.type_ptr());
            self.statics_cache.borrow_mut().insert(def_id, val);
            return;
        }
        let is_tls = self.tcx.is_thread_local_static(def_id);
        let linkage = self.tcx.codegen_fn_attrs(def_id).linkage;
        let is_weak = matches!(
            linkage,
            Some(rustc_attr_ir::Linkage::WeakAny | rustc_attr_ir::Linkage::WeakODR | rustc_attr_ir::Linkage::LinkOnceAny | rustc_attr_ir::Linkage::LinkOnceODR)
        );
        if let Ok(alloc) = self.tcx.eval_static_initializer(def_id) {
            let val = self.intern_const_alloc(alloc, Some((sym, is_tls, false, is_weak)));
            self.statics_cache.borrow_mut().insert(def_id, val);
        } else {
            let ty = self.tcx.normalize_erasing_regions(self.typing_env(), self.tcx.type_of(def_id).instantiate_identity());
            let layout = self.tcx.layout_of(self.typing_env().as_query_input(ty)).ok();
            let sz = layout.map_or(8, |l| l.size.bytes() as usize).max(1);
            let align = layout.map_or(8, |l| l.align.bytes() as u32).max(1);
            self.module.borrow_mut().add_static_object(StaticObject {
                name: sym.clone(),
                bind_name: sym.clone(),
                bytes: vec![0u8; sz],
                align,
                is_readonly: false,
                is_bss: true,
                is_tls,
                is_local: false,
                is_weak,
                relocs: Vec::new(),
            });
            let val = self.alloc_val(ValKind::SymbolAddr { name: sym, offset: 0, is_tls }, self.type_ptr());
            self.statics_cache.borrow_mut().insert(def_id, val);
        }
    }
}
