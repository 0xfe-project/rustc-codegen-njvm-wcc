use std::collections::HashMap;
use njvm_ir::{AbiField, AbiStructId, AbiStructLayout, AbiType, Type as NjTy};
use rustc_abi::{AddressSpace, BackendRepr, Float, Primitive, Reg, RegKind, Size};
use rustc_codegen_ssa::traits::*;
use rustc_middle::ty::layout::TyAndLayout;
use rustc_target::callconv::{ArgAbi, CastTarget, FnAbi, IndirectMode, PassMode};

use crate::context::CodegenCx;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TypeRef(pub u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NjTypeKind {
    Void,
    Bool,
    Int { bits: u32, signed: bool },
    Float { bits: u32 },
    Ptr,
    Array { elem: TypeRef, len: u64 },
    Struct { fields: Vec<TypeRef>, packed: bool, size: u64, align: u64 },
    Vector { elem: TypeRef, len: u64 },
    Func { ret: TypeRef, args: Vec<TypeRef>, variadic: bool },
}

#[derive(Debug, Default)]
pub struct TypeStore {
    types: Vec<NjTypeKind>,
    index: HashMap<NjTypeKind, TypeRef>,
}

impl TypeStore {
    pub fn new() -> Self {
        let mut s = Self::default();
        s.intern(NjTypeKind::Void);
        s
    }

    pub fn intern(&mut self, kind: NjTypeKind) -> TypeRef {
        if let Some(&id) = self.index.get(&kind) {
            return id;
        }
        let id = TypeRef(self.types.len() as u32);
        self.types.push(kind.clone());
        self.index.insert(kind, id);
        id
    }

    pub fn get(&self, id: TypeRef) -> &NjTypeKind {
        &self.types[id.0 as usize]
    }

    pub fn size_bytes(&self, id: TypeRef) -> u64 {
        match self.get(id) {
            NjTypeKind::Void => 0,
            NjTypeKind::Bool => 1,
            NjTypeKind::Int { bits, .. } => (*bits as u64).div_ceil(8),
            NjTypeKind::Float { bits } => (*bits as u64).div_ceil(8),
            NjTypeKind::Ptr => 8,
            NjTypeKind::Array { elem, len } => self.size_bytes(*elem).saturating_mul(*len),
            NjTypeKind::Struct { size, .. } => *size,
            NjTypeKind::Vector { elem, len } => self.size_bytes(*elem).saturating_mul(*len),
            NjTypeKind::Func { .. } => 8,
        }
    }

    pub fn align_bytes(&self, id: TypeRef) -> u64 {
        match self.get(id) {
            NjTypeKind::Void => 1,
            NjTypeKind::Bool => 1,
            NjTypeKind::Int { bits, .. } => ((*bits as u64).div_ceil(8)).min(16).max(1),
            NjTypeKind::Float { bits } => ((*bits as u64).div_ceil(8)).min(16).max(1),
            NjTypeKind::Ptr => 8,
            NjTypeKind::Array { elem, .. } => self.align_bytes(*elem),
            NjTypeKind::Struct { align, .. } => (*align).max(1),
            NjTypeKind::Vector { elem, len } => {
                (self.size_bytes(*elem).saturating_mul(*len)).next_power_of_two().min(16).max(1)
            }
            NjTypeKind::Func { .. } => 8,
        }
    }

    /// Map a scalar-representable TypeRef directly to an NJVM IR scalar Type.
    /// Returns None for Void, ZST, i128, or non-scalar aggregates/arrays.
    pub fn to_njvm_scalar(&self, id: TypeRef) -> Option<NjTy> {
        match self.get(id) {
            NjTypeKind::Void => None,
            NjTypeKind::Bool => Some(NjTy::U8),
            NjTypeKind::Int { bits, signed } => match (*bits, *signed) {
                (1..=8, true) => Some(NjTy::I8),
                (1..=8, false) => Some(NjTy::U8),
                (9..=16, true) => Some(NjTy::I16),
                (9..=16, false) => Some(NjTy::U16),
                (17..=32, true) => Some(NjTy::I32),
                (17..=32, false) => Some(NjTy::U32),
                (33..=64, true) => Some(NjTy::I64),
                (33..=64, false) => Some(NjTy::U64),
                _ => None,
            },
            NjTypeKind::Float { bits: 32 } => Some(NjTy::F32),
            NjTypeKind::Float { bits: 64 } => Some(NjTy::F64),
            NjTypeKind::Ptr | NjTypeKind::Func { .. } => Some(NjTy::Ptr),
            NjTypeKind::Vector { .. } if self.size_bytes(id) == 16 => Some(NjTy::V128),
            _ => None,
        }
    }

    pub fn is_aggregate(&self, id: TypeRef) -> bool {
        self.to_njvm_scalar(id).is_none() && self.size_bytes(id) > 0
    }

    pub fn struct_field_offset(&self, struct_ty: TypeRef, field_idx: usize) -> (u64, TypeRef) {
        match self.get(struct_ty) {
            NjTypeKind::Struct { fields, packed, .. } => {
                let mut off = 0u64;
                for (i, &fty) in fields.iter().enumerate() {
                    let fa = if *packed { 1 } else { self.align_bytes(fty) };
                    off = (off + fa - 1) & !(fa - 1);
                    if i == field_idx {
                        return (off, fty);
                    }
                    off += self.size_bytes(fty);
                }
                (off, fields.last().copied().unwrap_or(TypeRef(0)))
            }
            NjTypeKind::Array { elem, .. } | NjTypeKind::Vector { elem, .. } => {
                let sz = self.size_bytes(*elem);
                (sz * field_idx as u64, *elem)
            }
            _ => (0, struct_ty),
        }
    }

    pub fn compute_struct_layout(&self, fields: &[TypeRef], packed: bool) -> (u64, u64) {
        let mut off = 0u64;
        let mut max_align = 1u64;
        for &fty in fields {
            let fa = if packed { 1 } else { self.align_bytes(fty) };
            max_align = max_align.max(fa);
            off = (off + fa - 1) & !(fa - 1);
            off += self.size_bytes(fty);
        }
        let size = (off + max_align - 1) & !(max_align - 1);
        (size, max_align)
    }

    pub fn to_abi_type(&self, id: TypeRef, abi_structs: &mut Vec<AbiStructLayout>) -> AbiType {
        if let Some(s) = self.to_njvm_scalar(id) {
            return match s {
                NjTy::I8 => AbiType::I8,
                NjTy::U8 => AbiType::U8,
                NjTy::I16 => AbiType::I16,
                NjTy::U16 => AbiType::U16,
                NjTy::I32 => AbiType::I32,
                NjTy::U32 => AbiType::U32,
                NjTy::I64 => AbiType::I64,
                NjTy::U64 => AbiType::U64,
                NjTy::F32 => AbiType::F32,
                NjTy::F64 => AbiType::F64,
                NjTy::Ptr => AbiType::Ptr,
                NjTy::V128 => AbiType::V128,
            };
        }
        let sz = self.size_bytes(id);
        if sz == 0 {
            return AbiType::Void;
        }
        let align = self.align_bytes(id).clamp(1, 16) as u32;
        let mut fields = Vec::new();
        match self.get(id) {
            NjTypeKind::Int { bits: 128, .. } => {
                fields.push(AbiField { offset: 0, ty: AbiType::U64 });
                fields.push(AbiField { offset: 8, ty: AbiType::U64 });
            }
            NjTypeKind::Struct { fields: fs, packed, .. } => {
                let mut off = 0u32;
                for &fty in fs {
                    let fa = if *packed { 1 } else { self.align_bytes(fty) as u32 };
                    off = (off + fa - 1) & !(fa - 1);
                    let fsz = self.size_bytes(fty) as u32;
                    if fsz > 0 {
                        let at = self.to_abi_type(fty, abi_structs);
                        if at != AbiType::Void {
                            fields.push(AbiField { offset: off, ty: at });
                        }
                    }
                    off += fsz;
                }
            }
            _ => {
                let mut off = 0u32;
                let total = sz as u32;
                while off + 8 <= total {
                    fields.push(AbiField { offset: off, ty: AbiType::U64 });
                    off += 8;
                }
                while off < total {
                    fields.push(AbiField { offset: off, ty: AbiType::U8 });
                    off += 1;
                }
            }
        }
        if fields.is_empty() {
            fields.push(AbiField { offset: 0, ty: AbiType::U8 });
        }
        let layout = AbiStructLayout { size: sz as u32, align, fields };
        if let Some(pos) = abi_structs.iter().position(|x| x == &layout) {
            return AbiType::Struct(AbiStructId(pos as u32));
        }
        let sid = AbiStructId(abi_structs.len() as u32);
        abi_structs.push(layout);
        AbiType::Struct(sid)
    }
}

pub fn njvm_ty_to_mem(ty: NjTy) -> njvm_ir::MemType {
    match ty {
        NjTy::I8 => njvm_ir::MemType::I8,
        NjTy::U8 => njvm_ir::MemType::U8,
        NjTy::I16 => njvm_ir::MemType::I16,
        NjTy::U16 => njvm_ir::MemType::U16,
        NjTy::I32 | NjTy::U32 => njvm_ir::MemType::I32,
        NjTy::I64 | NjTy::U64 => njvm_ir::MemType::I64,
        NjTy::F32 => njvm_ir::MemType::F32,
        NjTy::F64 => njvm_ir::MemType::F64,
        NjTy::Ptr => njvm_ir::MemType::Ptr,
        NjTy::V128 => njvm_ir::MemType::V128,
    }
}

pub fn scalar_to_type(cx: &CodegenCx<'_>, scalar: rustc_abi::Scalar) -> TypeRef {
    match scalar.primitive() {
        Primitive::Int(i, signed) => cx.intern_type(NjTypeKind::Int {
            bits: i.size().bits() as u32,
            signed,
        }),
        Primitive::Float(f) => cx.intern_type(NjTypeKind::Float {
            bits: f.size().bits() as u32,
        }),
        Primitive::Pointer(_) => cx.type_ptr(),
    }
}

pub fn cast_target_to_type(cx: &CodegenCx<'_>, target: &CastTarget) -> TypeRef {
    if target.prefix.is_empty() {
        let size = target.size(cx).bytes();
        if size == 0 {
            return cx.intern_type(NjTypeKind::Void);
        }
        let bits = match (size * 8) as u32 {
            0..=8 => 8,
            9..=16 => 16,
            17..=32 => 32,
            33..=64 => 64,
            _ => 128,
        };
        return cx.intern_type(NjTypeKind::Int { bits, signed: false });
    }
    let rest_unit_ty = cx.intern_type(NjTypeKind::Int {
        bits: (target.rest.unit.size.bytes() * 8) as u32,
        signed: false,
    });
    let rest_count = if target.rest.total == Size::ZERO {
        0
    } else {
        target.rest.total.bytes().div_ceil(target.rest.unit.size.bytes())
    };
    let mut fields = Vec::new();
    for reg in target.prefix.iter() {
        let fty = match reg.kind {
            RegKind::Float => cx.intern_type(NjTypeKind::Float { bits: (reg.size.bytes() * 8) as u32 }),
            _ => cx.intern_type(NjTypeKind::Int { bits: (reg.size.bytes() * 8) as u32, signed: false }),
        };
        fields.push(fty);
    }
    for _ in 0..rest_count {
        fields.push(rest_unit_ty);
    }
    let (size, align) = cx.types.borrow().compute_struct_layout(&fields, false);
    cx.intern_type(NjTypeKind::Struct { fields, packed: false, size, align })
}

pub fn layout_to_type<'tcx>(cx: &CodegenCx<'tcx>, layout: TyAndLayout<'tcx>) -> TypeRef {
    if layout.is_zst() {
        return cx.intern_type(NjTypeKind::Struct { fields: vec![], packed: false, size: 0, align: 1 });
    }
    match layout.backend_repr {
        BackendRepr::Scalar(scalar) => {
            if layout.ty.is_bool() {
                cx.intern_type(NjTypeKind::Bool)
            } else {
                scalar_to_type(cx, scalar)
            }
        }
        BackendRepr::ScalarPair { a, b, .. } => {
            let a_ty = scalar_to_type(cx, a);
            let b_ty = scalar_to_type(cx, b);
            let fields = vec![a_ty, b_ty];
            let (size, align) = cx.types.borrow().compute_struct_layout(&fields, false);
            cx.intern_type(NjTypeKind::Struct {
                fields,
                packed: false,
                size: size.max(layout.size.bytes()),
                align: align.max(layout.align.bytes()),
            })
        }
        BackendRepr::SimdVector { element, count } => {
            let elem = scalar_to_type(cx, element);
            cx.intern_type(NjTypeKind::Vector { elem, len: count.as_u64() })
        }
        _ => {
            let u8_ty = cx.intern_type(NjTypeKind::Int { bits: 8, signed: false });
            let arr = cx.intern_type(NjTypeKind::Array { elem: u8_ty, len: layout.size.bytes() });
            cx.intern_type(NjTypeKind::Struct {
                fields: vec![arr],
                packed: false,
                size: layout.size.bytes(),
                align: layout.align.bytes(),
            })
        }
    }
}

pub fn fn_abi_ret_type<'tcx>(cx: &CodegenCx<'tcx>, fn_abi: &FnAbi<'tcx, rustc_middle::ty::Ty<'tcx>>) -> TypeRef {
    match fn_abi.ret.mode {
        PassMode::Ignore => cx.intern_type(NjTypeKind::Void),
        PassMode::Direct(_) | PassMode::Pair(_, _) => layout_to_type(cx, fn_abi.ret.layout),
        PassMode::Cast { ref cast, .. } => cast_target_to_type(cx, cast),
        PassMode::Indirect { .. } | PassMode::IndirectUnsized { .. } => cx.intern_type(NjTypeKind::Void),
    }
}

pub fn fn_abi_arg_types<'tcx>(cx: &CodegenCx<'tcx>, arg: &ArgAbi<'tcx, rustc_middle::ty::Ty<'tcx>>, out: &mut Vec<TypeRef>) {
    match arg.mode {
        PassMode::Ignore => {}
        PassMode::Direct(_) => out.push(layout_to_type(cx, arg.layout)),
        PassMode::Pair(_, _) => {
            if let BackendRepr::ScalarPair { a, b, .. } = arg.layout.backend_repr {
                out.push(scalar_to_type(cx, a));
                out.push(scalar_to_type(cx, b));
            } else {
                out.push(layout_to_type(cx, arg.layout));
            }
        }
        PassMode::Cast { ref cast, .. } => out.push(cast_target_to_type(cx, cast)),
        PassMode::Indirect { mode: IndirectMode::OnStack, .. } => out.push(layout_to_type(cx, arg.layout)),
        PassMode::Indirect { .. } => out.push(cx.type_ptr()),
        PassMode::IndirectUnsized { .. } => {
            out.push(cx.type_ptr());
            out.push(cx.type_ptr());
        }
    }
}

pub fn fn_abi_to_type<'tcx>(cx: &CodegenCx<'tcx>, fn_abi: &FnAbi<'tcx, rustc_middle::ty::Ty<'tcx>>) -> TypeRef {
    let ret = fn_abi_ret_type(cx, fn_abi);
    let mut args = Vec::new();
    if fn_abi.ret.is_indirect() {
        args.push(cx.type_ptr());
    }
    for arg in fn_abi.args.iter() {
        fn_abi_arg_types(cx, arg, &mut args);
    }
    cx.intern_type(NjTypeKind::Func { ret, args, variadic: fn_abi.c_variadic })
}

impl<'tcx> BaseTypeCodegenMethods for CodegenCx<'tcx> {
    fn type_i8(&self) -> TypeRef { self.intern_type(NjTypeKind::Int { bits: 8, signed: false }) }
    fn type_i16(&self) -> TypeRef { self.intern_type(NjTypeKind::Int { bits: 16, signed: false }) }
    fn type_i32(&self) -> TypeRef { self.intern_type(NjTypeKind::Int { bits: 32, signed: false }) }
    fn type_i64(&self) -> TypeRef { self.intern_type(NjTypeKind::Int { bits: 64, signed: false }) }
    fn type_i128(&self) -> TypeRef { self.intern_type(NjTypeKind::Int { bits: 128, signed: false }) }
    fn type_isize(&self) -> TypeRef { self.intern_type(NjTypeKind::Int { bits: 64, signed: false }) }
    fn type_f16(&self) -> TypeRef { self.intern_type(NjTypeKind::Float { bits: 16 }) }
    fn type_f16b(&self) -> TypeRef { self.intern_type(NjTypeKind::Float { bits: 16 }) }
    fn type_f32(&self) -> TypeRef { self.intern_type(NjTypeKind::Float { bits: 32 }) }
    fn type_f64(&self) -> TypeRef { self.intern_type(NjTypeKind::Float { bits: 64 }) }
    fn type_f128(&self) -> TypeRef { self.intern_type(NjTypeKind::Float { bits: 128 }) }
    fn type_ppcf128(&self) -> TypeRef { self.intern_type(NjTypeKind::Float { bits: 128 }) }
    fn type_x87_f80(&self) -> TypeRef { self.intern_type(NjTypeKind::Float { bits: 64 }) }
    fn type_func(&self, args: &[TypeRef], ret: TypeRef) -> TypeRef {
        self.intern_type(NjTypeKind::Func { ret, args: args.to_vec(), variadic: false })
    }
    fn type_ptr(&self) -> TypeRef { self.intern_type(NjTypeKind::Ptr) }
    fn type_ptr_ext(&self, _address_space: AddressSpace) -> TypeRef { self.type_ptr() }
    fn vector_element_type_and_length(&self, ty: TypeRef) -> Option<(TypeRef, u64)> {
        match *self.types.borrow().get(ty) {
            NjTypeKind::Vector { elem, len } => Some((elem, len)),
            _ => None,
        }
    }
    fn float_type(&self, ty: TypeRef) -> Option<Float> {
        match *self.types.borrow().get(ty) {
            NjTypeKind::Float { bits: 16 } => Some(Float::F16),
            NjTypeKind::Float { bits: 32 } => Some(Float::F32),
            NjTypeKind::Float { bits: 64 } => Some(Float::F64),
            NjTypeKind::Float { bits: 128 } => Some(Float::F128),
            _ => None,
        }
    }
    fn int_width(&self, ty: TypeRef) -> Option<u64> {
        match *self.types.borrow().get(ty) {
            NjTypeKind::Bool => Some(1),
            NjTypeKind::Int { bits, .. } => Some(bits as u64),
            _ => None,
        }
    }
    fn val_ty(&self, v: crate::values::ValueRef) -> TypeRef {
        self.values.borrow().ty(v)
    }
}

impl<'tcx> LayoutTypeCodegenMethods<'tcx> for CodegenCx<'tcx> {
    fn backend_type(&self, layout: TyAndLayout<'tcx>) -> TypeRef {
        layout_to_type(self, layout)
    }
    fn cast_backend_type(&self, ty: &CastTarget) -> TypeRef {
        cast_target_to_type(self, ty)
    }
    fn fn_decl_backend_type(&self, fn_abi: &FnAbi<'tcx, rustc_middle::ty::Ty<'tcx>>) -> TypeRef {
        fn_abi_to_type(self, fn_abi)
    }
    fn fn_ptr_backend_type(&self, fn_abi: &FnAbi<'tcx, rustc_middle::ty::Ty<'tcx>>) -> TypeRef {
        fn_abi_to_type(self, fn_abi)
    }
    fn reg_backend_type(&self, ty: &Reg) -> TypeRef {
        let bits = (ty.size.bytes() * 8) as u32;
        match ty.kind {
            RegKind::Integer => self.intern_type(NjTypeKind::Int { bits, signed: false }),
            RegKind::Float | RegKind::PpcF128 => self.intern_type(NjTypeKind::Float { bits }),
            RegKind::Vector { .. } => {
                let u8_ty = self.type_i8();
                self.intern_type(NjTypeKind::Vector { elem: u8_ty, len: ty.size.bytes() })
            }
        }
    }
    fn immediate_backend_type(&self, layout: TyAndLayout<'tcx>) -> TypeRef {
        match layout.backend_repr {
            BackendRepr::Scalar(scalar) => {
                if layout.ty.is_bool() {
                    self.intern_type(NjTypeKind::Bool)
                } else {
                    scalar_to_type(self, scalar)
                }
            }
            _ => layout_to_type(self, layout),
        }
    }
    fn scalar_pair_element_backend_type(&self, layout: TyAndLayout<'tcx>, index: usize, immediate: bool) -> TypeRef {
        if let BackendRepr::ScalarPair { a, b, .. } = layout.backend_repr {
            let scalar = if index == 0 { a } else { b };
            if immediate && scalar.is_bool() {
                return self.intern_type(NjTypeKind::Bool);
            }
            return scalar_to_type(self, scalar);
        }
        layout_to_type(self, layout)
    }
}

impl<'tcx> TypeMembershipCodegenMethods<'tcx> for CodegenCx<'tcx> {}
