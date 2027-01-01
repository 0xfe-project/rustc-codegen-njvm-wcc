use std::cmp;
use std::ops::Deref;

use njvm_ir::{
    AbiType, AtomicOp, BinaryOp, CallCSig, ConstVal, Expr, GpuBarrierKind, GpuBuiltin, GpuScope,
    MemType, Op, Type as NjTy, UnaryOp,
};
use rustc_abi::{Align, BackendRepr, Scalar, Size, WrappingRange};
use rustc_ast::expand::typetree::FncTree;
use rustc_codegen_ssa::MemFlags;
use rustc_codegen_ssa::common::{
    AtomicRmwBinOp, IntPredicate, RealPredicate, SynchronizationScope,
};
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::mir::place::{PlaceRef, PlaceValue};
use rustc_codegen_ssa::traits::*;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrs;
use rustc_middle::ty::layout::{
    FnAbiError, FnAbiOfHelpers, FnAbiRequest, HasTypingEnv, LayoutError, LayoutOfHelpers,
    TyAndLayout,
};
use rustc_middle::ty::{self, AtomicOrdering, Instance, Ty, TyCtxt};
use rustc_span::Span;
use rustc_target::callconv::{ArgAbi, FnAbi, PassMode};

use crate::context::{CodegenCx, DebugLoc, DebugScope, DebugVar, NjFunclet};
use crate::module::zero_const_expr;
use crate::types::{NjTypeKind, TypeRef, njvm_ty_to_mem};
use crate::values::{BasicBlockId, ValKind, ValueRef};

pub(crate) struct Builder<'a, 'tcx> {
    pub(crate) cx: &'a CodegenCx<'tcx>,
    pub(crate) current_bb: BasicBlockId,
    pub(crate) current_fn: String,
}

impl<'a, 'tcx> Deref for Builder<'a, 'tcx> {
    type Target = CodegenCx<'tcx>;
    fn deref(&self) -> &Self::Target {
        self.cx
    }
}

impl<'a, 'tcx> Builder<'a, 'tcx> {
    pub(crate) fn emit(&self, op: Op) {
        let mut m = self.cx.module.borrow_mut();
        if let Some(f) = m.open_functions.get_mut(&self.current_fn) {
            f.emit(self.current_bb, op);
        }
    }

    pub(crate) fn terminate(&self, op: Op) {
        let mut m = self.cx.module.borrow_mut();
        if let Some(f) = m.open_functions.get_mut(&self.current_fn) {
            f.terminate(self.current_bb, op);
        }
    }

    pub(crate) fn alloc_local(&self, ty: NjTy) -> u32 {
        let mut m = self.cx.module.borrow_mut();
        m.open_functions
            .get_mut(&self.current_fn)
            .expect("open function")
            .alloc_local(ty)
    }

    pub(crate) fn alloc_frame_slot(&self, size: u32, align: u32) -> (u32, u32) {
        let mut m = self.cx.module.borrow_mut();
        m.open_functions
            .get_mut(&self.current_fn)
            .expect("open function")
            .alloc_frame(size, align)
    }

    pub(crate) fn frame_ptr_expr(&self, frame_offset: u32) -> Expr {
        let fl = {
            let mut m = self.cx.module.borrow_mut();
            m.open_functions
                .get_mut(&self.current_fn)
                .expect("open function")
                .ensure_frame_local()
        };
        if frame_offset == 0 {
            Expr::LocalGet(fl)
        } else {
            Expr::Binary {
                op: BinaryOp::Add,
                lhs: Box::new(Expr::LocalGet(fl)),
                rhs: Box::new(Expr::Const {
                    ty: NjTy::Ptr,
                    val: ConstVal::I64(frame_offset as i64),
                }),
                ty: NjTy::Ptr,
            }
        }
    }

    fn try_emit_tail_call(
        &mut self,
        llty: TypeRef,
        fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
        llfn: ValueRef,
        return_slot: ReturnSlot<ValueRef>,
        args: &[ValueRef],
        funclet: Option<&NjFunclet>,
    ) -> bool {
        if funclet.is_some() || !matches!(return_slot, ReturnSlot::Direct) || fn_abi.ret.is_indirect() {
            return false;
        }

        let (caller_ir_params, caller_ir_results) = {
            let m = self.cx.module.borrow();
            let Some(f) = m.open_functions.get(&self.current_fn) else {
                return false;
            };
            if f.has_agg_ret
                || f.frame_local.is_some()
                || f.frame_bytes > 0
                || !f.agg_param_indices.is_empty()
                || f.is_variadic
                || m.ir.gpu_kernels.iter().any(|k| k.func_idx == f.func_idx)
            {
                return false;
            }
            (f.ir_params.clone(), f.ir_results.clone())
        };

        let (ret_ty, sig_arg_tys, is_variadic) = match self.cx.types.borrow().get(llty).clone() {
            NjTypeKind::Func { ret, args, variadic } => (ret, args, variadic),
            _ => return false,
        };
        if is_variadic || fn_abi.c_variadic {
            return false;
        }

        let fn_info = self.cx.values.borrow().get(llfn).kind.clone();
        if let ValKind::FuncRef { ref name, .. } = fn_info {
            if name.starts_with("__njvm_gpu_") {
                return false;
            }
        }

        let mut abi_params: Vec<AbiType> = Vec::with_capacity(args.len());
        let mut non_void_args: Vec<ValueRef> = Vec::with_capacity(args.len());
        for (i, &arg_v) in args.iter().enumerate() {
            let arg_ty = sig_arg_tys.get(i).copied().unwrap_or_else(|| self.cx.val_ty(arg_v));
            let at = {
                let ts = self.cx.types.borrow();
                let mut m = self.cx.module.borrow_mut();
                ts.to_abi_type(arg_ty, &mut m.ir.abi_structs)
            };
            if at == AbiType::Void {
                continue;
            }
            if matches!(at, AbiType::Struct(_) | AbiType::V128) {
                return false;
            }
            abi_params.push(at);
            non_void_args.push(arg_v);
        }

        let abi_ret = {
            let ts = self.cx.types.borrow();
            let mut m = self.cx.module.borrow_mut();
            ts.to_abi_type(ret_ty, &mut m.ir.abi_structs)
        };
        if matches!(abi_ret, AbiType::Struct(_)) {
            return false;
        }
        let callee_ir_results: Vec<NjTy> = abi_ret.to_ir_type().into_iter().collect();
        if callee_ir_results != caller_ir_results {
            return false;
        }

        // Ensure callee outgoing stack argument area <= caller's across SysV, Win64, and AAPCS64.
        let callee_ir_params: Vec<NjTy> = abi_params
            .iter()
            .map(|a| a.to_ir_type().unwrap_or(NjTy::Ptr))
            .collect();
        if abi_params.len() > 4 && callee_ir_params != caller_ir_params {
            return false;
        }

        let call_args: Vec<Expr> = non_void_args
            .into_iter()
            .zip(abi_params.iter())
            .map(|(arg_v, &at)| self.val_to_expr_as(arg_v, at.to_ir_type().unwrap()))
            .collect();
        let call_sig = CallCSig {
            params: abi_params,
            ret: abi_ret,
            fixed_args: None,
        };

        match fn_info {
            ValKind::FuncRef { name, .. } => {
                let local_idx = self.cx.module.borrow().local_funcs.get(&name).copied();
                if let Some(fidx) = local_idx {
                    let (callee_params, callee_results, callee_has_c_abi) = {
                        let m = self.cx.module.borrow();
                        let cf = &m.ir.functions[fidx as usize];
                        let has_c_abi = m.ir.func_c_abi_sigs.iter().any(|&(idx, _)| idx == fidx);
                        (cf.params.clone(), cf.results.clone(), has_c_abi)
                    };
                    if !callee_has_c_abi
                        && callee_params.len() == call_args.len()
                        && callee_results == caller_ir_results
                    {
                        let coerced_args: Vec<Expr> = call_args
                            .into_iter()
                            .zip(callee_params.iter())
                            .zip(call_sig.params.iter())
                            .map(|((e, &to_t), &ab)| {
                                let from_t = ab.to_ir_type().unwrap_or(NjTy::Ptr);
                                coerce_njvm_expr(e, from_t, to_t)
                            })
                            .collect();
                        self.terminate(Op::ReturnCall {
                            func_idx: fidx,
                            args: coerced_args,
                        });
                        return true;
                    }
                    return false;
                }
                let ext_idx = {
                    let mut m = self.cx.module.borrow_mut();
                    if let Some(&idx) = m.extern_func_map.get(&name) {
                        let sig_idx = m.ir.extern_funcs[idx as usize].sig as usize;
                        if m.ir.call_c_sigs.get(sig_idx) != Some(&call_sig) {
                            return false;
                        }
                        idx
                    } else {
                        m.intern_extern_func(&name, call_sig)
                    }
                };
                if fn_abi.ret.layout.is_uninhabited() {
                    self.cx.module.borrow_mut().set_extern_func_noreturn(ext_idx);
                }
                self.terminate(Op::ReturnCallC {
                    func_idx: ext_idx,
                    args: call_args,
                });
                true
            }
            _ => {
                let callee_e = self.val_to_expr_as(llfn, NjTy::Ptr);
                let sig_idx = self.cx.module.borrow_mut().intern_call_c_sig(call_sig);
                self.terminate(Op::ReturnCallCIndirect {
                    sig_idx,
                    callee: callee_e,
                    args: call_args,
                });
                true
            }
        }
    }

    fn try_codegen_gpu_intrinsic(
        &mut self,
        name: &str,
        ret_ty: TypeRef,
        args: &[ValueRef],
    ) -> Option<ValueRef> {
        let builtin = match name {
            "__njvm_gpu_global_id_x" => Some(GpuBuiltin::GlobalInvocationIdX),
            "__njvm_gpu_global_id_y" => Some(GpuBuiltin::GlobalInvocationIdY),
            "__njvm_gpu_global_id_z" => Some(GpuBuiltin::GlobalInvocationIdZ),
            "__njvm_gpu_local_id_x" => Some(GpuBuiltin::LocalInvocationIdX),
            "__njvm_gpu_local_id_y" => Some(GpuBuiltin::LocalInvocationIdY),
            "__njvm_gpu_local_id_z" => Some(GpuBuiltin::LocalInvocationIdZ),
            "__njvm_gpu_workgroup_id_x" => Some(GpuBuiltin::WorkgroupIdX),
            "__njvm_gpu_workgroup_id_y" => Some(GpuBuiltin::WorkgroupIdY),
            "__njvm_gpu_workgroup_id_z" => Some(GpuBuiltin::WorkgroupIdZ),
            "__njvm_gpu_workgroup_size_x" => Some(GpuBuiltin::WorkgroupSizeX),
            "__njvm_gpu_workgroup_size_y" => Some(GpuBuiltin::WorkgroupSizeY),
            "__njvm_gpu_workgroup_size_z" => Some(GpuBuiltin::WorkgroupSizeZ),
            "__njvm_gpu_num_workgroups_x" => Some(GpuBuiltin::NumWorkgroupsX),
            "__njvm_gpu_num_workgroups_y" => Some(GpuBuiltin::NumWorkgroupsY),
            "__njvm_gpu_num_workgroups_z" => Some(GpuBuiltin::NumWorkgroupsZ),
            "__njvm_gpu_subgroup_id" => Some(GpuBuiltin::SubgroupId),
            "__njvm_gpu_subgroup_local_id" => Some(GpuBuiltin::SubgroupLocalInvocationId),
            "__njvm_gpu_subgroup_size" => Some(GpuBuiltin::SubgroupSize),
            _ => None,
        };
        if let Some(b) = builtin {
            let sc = self.cx.types.borrow().to_njvm_scalar(ret_ty).unwrap_or(NjTy::U32);
            let e = coerce_njvm_expr(Expr::GpuBuiltin(b), NjTy::U32, sc);
            return Some(self.new_scalar_val(ret_ty, sc, e));
        }

        let barrier = match name {
            "__njvm_gpu_workgroup_barrier" => Some((GpuBarrierKind::Control, GpuScope::Workgroup)),
            "__njvm_gpu_workgroup_memory_barrier" => Some((GpuBarrierKind::Memory, GpuScope::Workgroup)),
            "__njvm_gpu_subgroup_barrier" => Some((GpuBarrierKind::Control, GpuScope::Subgroup)),
            "__njvm_gpu_device_memory_barrier" => Some((GpuBarrierKind::Memory, GpuScope::Device)),
            _ => None,
        };
        if let Some((kind, scope)) = barrier {
            self.emit(Op::GpuBarrier { kind, scope });
            return Some(self.cx.alloc_val(ValKind::Zero, ret_ty));
        }

        if name == "__njvm_gpu_kernel_workgroup_size" {
            let vals = self.cx.values.borrow();
            let x = args.first().and_then(|&v| vals.as_u64(v)).unwrap_or(1).max(1) as u32;
            let y = args.get(1).and_then(|&v| vals.as_u64(v)).unwrap_or(1).max(1) as u32;
            let z = args.get(2).and_then(|&v| vals.as_u64(v)).unwrap_or(1).max(1) as u32;
            drop(vals);
            let fn_name = self.current_fn.clone();
            let mut m = self.cx.module.borrow_mut();
            if let Some(&fidx) = m.local_funcs.get(&fn_name) {
                m.register_gpu_kernel(fidx, &fn_name, [x, y, z]);
            }
            return Some(self.cx.alloc_val(ValKind::Zero, ret_ty));
        }

        None
    }

    pub(crate) fn new_scalar_val(&self, ty: TypeRef, nj_ty: NjTy, expr: Expr) -> ValueRef {
        let idx = self.alloc_local(nj_ty);
        self.emit(Op::LocalSet { idx, val: expr });
        self.cx.alloc_val(ValKind::Local { local_idx: idx, nj_ty }, ty)
    }

    pub(crate) fn val_to_expr(&self, v: ValueRef) -> (Expr, NjTy) {
        let info = self.cx.values.borrow().get(v).clone();
        let default_nj = self
            .cx
            .types
            .borrow()
            .to_njvm_scalar(info.ty)
            .unwrap_or(NjTy::Ptr);
        match info.kind {
            ValKind::Local { local_idx, nj_ty } => (Expr::LocalGet(local_idx), nj_ty),
            ValKind::FramePtr { frame_offset } => (self.frame_ptr_expr(frame_offset), NjTy::Ptr),
            ValKind::FrameAgg { frame_offset, .. } => {
                if default_nj == NjTy::V128 {
                    (Expr::Load { ty: MemType::V128, ptr: Box::new(self.frame_ptr_expr(frame_offset)), offset: 0, align: 0 }, NjTy::V128)
                } else {
                    (self.frame_ptr_expr(frame_offset), NjTy::Ptr)
                }
            },
            ValKind::Zero => (zero_const_expr(default_nj), default_nj),
            ValKind::IntConst(bits) => (int_bits_const(default_nj, bits), default_nj),
            ValKind::FloatConst(f) => match default_nj {
                NjTy::F32 => (Expr::Const { ty: NjTy::F32, val: ConstVal::f32(f as f32) }, NjTy::F32),
                _ => (Expr::Const { ty: NjTy::F64, val: ConstVal::f64(f) }, NjTy::F64),
            },
            ValKind::SymbolAddr { name, offset, is_tls } => {
                let base = if let Some(&sidx) = self.cx.module.borrow().gpu_shared_map.get(&name) {
                    Expr::GpuSharedAddr(sidx)
                } else {
                    let gid = self.cx.module.borrow_mut().intern_extern_global(&name, is_tls, 8);
                    Expr::ExternGlobalAddr(gid)
                };
                let e = if offset == 0 {
                    base
                } else {
                    Expr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(base),
                        rhs: Box::new(Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(offset) }),
                        ty: NjTy::Ptr,
                    }
                };
                (e, NjTy::Ptr)
            }
            ValKind::FuncRef { name, sig: _, is_local: _ } => {
                let local_idx = self.cx.module.borrow().local_funcs.get(&name).copied();
                if let Some(fidx) = local_idx {
                    (Expr::FuncAddr(fidx), NjTy::Ptr)
                } else {
                    let gid = self.cx.module.borrow_mut().intern_extern_global(&name, false, 8);
                    (Expr::ExternGlobalAddr(gid), NjTy::Ptr)
                }
            }
            ValKind::ConstBytes(bytes) => {
                let ptr_v = self.cx.intern_bytes(&bytes, 8);
                self.val_to_expr(ptr_v)
            }
            ValKind::ConstAggregate(ref elts) => {
                if default_nj == NjTy::V128 {
                    let mut bytes = [0u8; 16];
                    let mut pos = 0usize;
                    for &ev in elts {
                        let einfo = self.cx.values.borrow().get(ev).clone();
                        let esz = self.cx.types.borrow().size_bytes(einfo.ty) as usize;
                        let bits = match einfo.kind {
                            ValKind::IntConst(b) => b,
                            ValKind::FloatConst(f) => if esz == 4 { (f as f32).to_bits() as u128 } else { f.to_bits() as u128 },
                            _ => 0,
                        };
                        let le = bits.to_le_bytes();
                        let n = esz.min(16usize.saturating_sub(pos));
                        bytes[pos..pos + n].copy_from_slice(&le[..n]);
                        pos += n;
                    }
                    (Expr::Const { ty: NjTy::V128, val: ConstVal::V128(bytes) }, NjTy::V128)
                } else {
                    let ptr = self.materialize_to_ptr(v);
                    (ptr, NjTy::Ptr)
                }
            }
        }
    }

    pub(crate) fn val_to_expr_as(&self, v: ValueRef, target: NjTy) -> Expr {
        if target == NjTy::V128 {
            let info = self.cx.values.borrow().get(v).clone();
            match info.kind {
                ValKind::Local { local_idx, nj_ty: NjTy::V128 } => return Expr::LocalGet(local_idx),
                ValKind::Zero => return Expr::Const { ty: NjTy::V128, val: ConstVal::V128([0; 16]) },
                ValKind::IntConst(bits) => return Expr::Const { ty: NjTy::V128, val: ConstVal::V128(bits.to_le_bytes()) },
                ValKind::FrameAgg { frame_offset, .. } => {
                    return Expr::Load { ty: MemType::V128, ptr: Box::new(self.frame_ptr_expr(frame_offset)), offset: 0, align: 0 };
                }
                ValKind::ConstAggregate(ref elts) => {
                    let mut bytes = [0u8; 16];
                    let mut pos = 0usize;
                    for &ev in elts {
                        let einfo = self.cx.values.borrow().get(ev).clone();
                        let esz = self.cx.types.borrow().size_bytes(einfo.ty) as usize;
                        let bits = match einfo.kind {
                            ValKind::IntConst(b) => b,
                            ValKind::FloatConst(f) => if esz == 4 { (f as f32).to_bits() as u128 } else { f.to_bits() as u128 },
                            _ => 0,
                        };
                        let le = bits.to_le_bytes();
                        let n = esz.min(16usize.saturating_sub(pos));
                        bytes[pos..pos + n].copy_from_slice(&le[..n]);
                        pos += n;
                    }
                    return Expr::Const { ty: NjTy::V128, val: ConstVal::V128(bytes) };
                }
                _ => {
                    let ptr = self.materialize_to_ptr(v);
                    return Expr::Load { ty: MemType::V128, ptr: Box::new(ptr), offset: 0, align: 0 };
                }
            }
        }
        let (e, from) = self.val_to_expr(v);
        coerce_njvm_expr(e, from, target)
    }

    pub(crate) fn materialize_to_ptr(&self, v: ValueRef) -> Expr {
        let info = self.cx.values.borrow().get(v).clone();
        match info.kind {
            ValKind::FrameAgg { frame_offset, .. } => self.frame_ptr_expr(frame_offset),
            ValKind::Local { local_idx, nj_ty: NjTy::V128 } => {
                let (_, off) = self.alloc_frame_slot(16, 16);
                let ptr_expr = self.frame_ptr_expr(off);
                self.emit(Op::Store { ty: MemType::V128, ptr: ptr_expr.clone(), val: Expr::LocalGet(local_idx), offset: 0, align: 16 });
                ptr_expr
            }
            _ => {
                let (sz, align) = {
                    let ts = self.cx.types.borrow();
                    (ts.size_bytes(info.ty).max(1) as u32, ts.align_bytes(info.ty).max(1) as u32)
                };
                let (_, off) = self.alloc_frame_slot(sz, align);
                let ptr_expr = self.frame_ptr_expr(off);
                let ptr_val = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, ptr_expr);
                self.store_value_to_ptr(v, ptr_val);
                self.val_to_expr_as(ptr_val, NjTy::Ptr)
            }
        }
    }

    pub(crate) fn emit_copy_bytes(&self, dst: Expr, src: Expr, size: u64) {
        if size == 0 { return; }
        if size <= 1024 {
            self.emit(Op::MemoryCopy {
                dest: dst,
                src,
                len: Expr::Const { ty: NjTy::I32, val: ConstVal::I32(size as i32) },
            });
        } else {
            let fidx = self.cx.module.borrow_mut().intern_extern_func(
                "memcpy",
                CallCSig { params: vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64], ret: AbiType::Ptr, fixed_args: None },
            );
            self.emit(Op::CallC {
                func_idx: fidx,
                sig_override: None,
                args: vec![dst, src, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(size as i64) }],
                sret_dst: None,
                ret_local: None,
            });
        }
    }

    pub(crate) fn emit_zero_bytes(&self, dst: Expr, size: u64) {
        if size == 0 { return; }
        if size <= 128 {
            let mut off = 0u32;
            let total = size as u32;
            while off + 8 <= total {
                self.emit(Op::Store {
                    ty: MemType::I64,
                    ptr: dst.clone(),
                    val: Expr::Const { ty: NjTy::I64, val: ConstVal::I64(0) },
                    offset: off,
                    align: 1,
                });
                off += 8;
            }
            while off < total {
                self.emit(Op::Store {
                    ty: MemType::U8,
                    ptr: dst.clone(),
                    val: Expr::Const { ty: NjTy::U8, val: ConstVal::I32(0) },
                    offset: off,
                    align: 1,
                });
                off += 1;
            }
        } else {
            let fidx = self.cx.module.borrow_mut().intern_extern_func(
                "memset",
                CallCSig { params: vec![AbiType::Ptr, AbiType::I32, AbiType::U64], ret: AbiType::Ptr, fixed_args: None },
            );
            self.emit(Op::CallC {
                func_idx: fidx,
                sig_override: None,
                args: vec![dst, Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) }, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(size as i64) }],
                sret_dst: None,
                ret_local: None,
            });
        }
    }

    pub(crate) fn store_value_to_ptr(&self, val: ValueRef, ptr: ValueRef) {
        let info = self.cx.values.borrow().get(val).clone();
        let (sz, sc_opt) = {
            let ts = self.cx.types.borrow();
            (ts.size_bytes(info.ty), ts.to_njvm_scalar(info.ty))
        };
        if sz == 0 { return; }
        let dst_expr = self.val_to_expr_as(ptr, NjTy::Ptr);
        if let Some(sc) = sc_opt {
            let v_expr = self.val_to_expr_as(val, sc);
            self.emit(Op::Store { ty: njvm_ty_to_mem(sc), ptr: dst_expr, val: v_expr, offset: 0, align: 0 });
            return;
        }
        match info.kind {
            ValKind::Zero => self.emit_zero_bytes(dst_expr, sz),
            ValKind::IntConst(bits) => {
                let lo = bits as u64;
                let hi = (bits >> 64) as u64;
                self.emit(Op::Store { ty: MemType::I64, ptr: dst_expr.clone(), val: Expr::Const { ty: NjTy::U64, val: ConstVal::I64(lo as i64) }, offset: 0, align: 0 });
                if sz >= 16 {
                    self.emit(Op::Store { ty: MemType::I64, ptr: dst_expr, val: Expr::Const { ty: NjTy::U64, val: ConstVal::I64(hi as i64) }, offset: 8, align: 0 });
                }
            }
            ValKind::FrameAgg { frame_offset, size } => {
                let src_expr = self.frame_ptr_expr(frame_offset);
                self.emit_copy_bytes(dst_expr, src_expr, (size as u64).min(sz));
            }
            ValKind::ConstAggregate(elts) => {
                for (i, &elt) in elts.iter().enumerate() {
                    let (foff, _) = self.cx.types.borrow().struct_field_offset(info.ty, i);
                    let fptr_expr = if foff == 0 {
                        dst_expr.clone()
                    } else {
                        Expr::Binary {
                            op: BinaryOp::Add,
                            lhs: Box::new(dst_expr.clone()),
                            rhs: Box::new(Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(foff as i64) }),
                            ty: NjTy::Ptr,
                        }
                    };
                    let fptr = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, fptr_expr);
                    self.store_value_to_ptr(elt, fptr);
                }
            }
            ValKind::ConstBytes(bytes) => {
                let src_v = self.cx.intern_bytes(&bytes, 8);
                let src_e = self.val_to_expr_as(src_v, NjTy::Ptr);
                self.emit_copy_bytes(dst_expr, src_e, (bytes.len() as u64).min(sz));
            }
            _ => {
                let src_e = self.val_to_expr_as(val, NjTy::Ptr);
                self.emit_copy_bytes(dst_expr, src_e, sz);
            }
        }
    }

    pub(crate) fn load_value_from_ptr(&self, ty: TypeRef, ptr: ValueRef) -> ValueRef {
        let (sz, align, sc_opt) = {
            let ts = self.cx.types.borrow();
            (ts.size_bytes(ty), ts.align_bytes(ty), ts.to_njvm_scalar(ty))
        };
        if sz == 0 { return self.cx.alloc_val(ValKind::Zero, ty); }
        let ptr_expr = self.val_to_expr_as(ptr, NjTy::Ptr);
        if let Some(sc) = sc_opt {
            let load_expr = Expr::Load { ty: njvm_ty_to_mem(sc), ptr: Box::new(ptr_expr), offset: 0, align: 0 };
            let res_ty = match sc { NjTy::U32 => NjTy::I32, NjTy::U64 => NjTy::I64, other => other };
            let coerced = coerce_njvm_expr(load_expr, res_ty, sc);
            return self.new_scalar_val(ty, sc, coerced);
        }
        let (_, off) = self.alloc_frame_slot(sz as u32, align as u32);
        let dst = self.frame_ptr_expr(off);
        self.emit_copy_bytes(dst, ptr_expr, sz);
        self.cx.alloc_val(ValKind::FrameAgg { frame_offset: off, size: sz as u32 }, ty)
    }

    fn int_binop_typed(&mut self, op: BinaryOp, lhs: ValueRef, rhs: ValueRef, force_signed: Option<bool>) -> ValueRef {
        let ty = self.cx.val_ty(lhs);
        if self.cx.int_width(ty) == Some(128) {
            return self.i128_binop(op, lhs, rhs, force_signed.unwrap_or(false));
        }
        let base_sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::U64);
        let op_ty = match force_signed {
            Some(true) => to_signed_njvm(base_sc),
            Some(false) => to_unsigned_njvm(base_sc),
            None => base_sc,
        };
        let l = self.val_to_expr_as(lhs, op_ty);
        let r = self.val_to_expr_as(rhs, op_ty);
        let res_expr = Expr::Binary { op, lhs: Box::new(l), rhs: Box::new(r), ty: op_ty };
        let coerced = coerce_njvm_expr(res_expr, op_ty, base_sc);
        self.new_scalar_val(ty, base_sc, coerced)
    }

    fn i128_parts(&self, v: ValueRef) -> (Expr, Expr) {
        let info = self.cx.values.borrow().get(v).clone();
        match info.kind {
            ValKind::IntConst(bits) => (
                Expr::Const { ty: NjTy::U64, val: ConstVal::I64((bits as u64) as i64) },
                Expr::Const { ty: NjTy::U64, val: ConstVal::I64(((bits >> 64) as u64) as i64) },
            ),
            ValKind::Zero => (
                Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0) },
                Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0) },
            ),
            _ => {
                let p = self.materialize_to_ptr(v);
                let lo = Expr::Convert { from: NjTy::I64, to: NjTy::U64, val: Box::new(Expr::Load { ty: MemType::I64, ptr: Box::new(p.clone()), offset: 0, align: 0 }) };
                let hi = Expr::Convert { from: NjTy::I64, to: NjTy::U64, val: Box::new(Expr::Load { ty: MemType::I64, ptr: Box::new(p), offset: 8, align: 0 }) };
                (lo, hi)
            }
        }
    }

    fn make_i128(&self, ty: TypeRef, lo: Expr, hi: Expr) -> ValueRef {
        let (_, off) = self.alloc_frame_slot(16, 16);
        let p = self.frame_ptr_expr(off);
        self.emit(Op::Store { ty: MemType::I64, ptr: p.clone(), val: lo, offset: 0, align: 8 });
        self.emit(Op::Store { ty: MemType::I64, ptr: p, val: hi, offset: 8, align: 8 });
        self.cx.alloc_val(ValKind::FrameAgg { frame_offset: off, size: 16 }, ty)
    }

    fn i128_binop(&mut self, op: BinaryOp, lhs: ValueRef, rhs: ValueRef, signed: bool) -> ValueRef {
        let ty = self.cx.val_ty(lhs);
        let (llo, lhi) = self.i128_parts(lhs);
        let (rlo, rhi) = self.i128_parts(rhs);
        let llo_l = self.alloc_local(NjTy::U64);
        let lhi_l = self.alloc_local(NjTy::U64);
        let rlo_l = self.alloc_local(NjTy::U64);
        let rhi_l = self.alloc_local(NjTy::U64);
        self.emit(Op::LocalSet { idx: llo_l, val: llo });
        self.emit(Op::LocalSet { idx: lhi_l, val: lhi });
        self.emit(Op::LocalSet { idx: rlo_l, val: rlo });
        self.emit(Op::LocalSet { idx: rhi_l, val: rhi });
        let ll = Expr::LocalGet(llo_l);
        let lh = Expr::LocalGet(lhi_l);
        let rl = Expr::LocalGet(rlo_l);
        let rh = Expr::LocalGet(rhi_l);
        match op {
            BinaryOp::Add => {
                let sum_lo = self.alloc_local(NjTy::U64);
                self.emit(Op::LocalSet { idx: sum_lo, val: Expr::binary(BinaryOp::Add, ll.clone(), rl, NjTy::U64) });
                let carry = Expr::Convert { from: NjTy::I32, to: NjTy::U64, val: Box::new(Expr::binary(BinaryOp::Lt, Expr::LocalGet(sum_lo), ll, NjTy::U64)) };
                let sum_hi = Expr::binary(BinaryOp::Add, Expr::binary(BinaryOp::Add, lh, rh, NjTy::U64), carry, NjTy::U64);
                self.make_i128(ty, Expr::LocalGet(sum_lo), sum_hi)
            }
            BinaryOp::Sub => {
                let diff_lo = self.alloc_local(NjTy::U64);
                self.emit(Op::LocalSet { idx: diff_lo, val: Expr::binary(BinaryOp::Sub, ll.clone(), rl.clone(), NjTy::U64) });
                let borrow = Expr::Convert { from: NjTy::I32, to: NjTy::U64, val: Box::new(Expr::binary(BinaryOp::Lt, ll, rl, NjTy::U64)) };
                let diff_hi = Expr::binary(BinaryOp::Sub, Expr::binary(BinaryOp::Sub, lh, rh, NjTy::U64), borrow, NjTy::U64);
                self.make_i128(ty, Expr::LocalGet(diff_lo), diff_hi)
            }
            BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                self.make_i128(ty, Expr::binary(op, ll, rl, NjTy::U64), Expr::binary(op, lh, rh, NjTy::U64))
            }
            BinaryOp::Mul => {
                let mask32 = Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0xffff_ffff) };
                let c32 = Expr::Const { ty: NjTy::U64, val: ConstVal::I64(32) };
                let a0 = Expr::binary(BinaryOp::And, ll.clone(), mask32.clone(), NjTy::U64);
                let a1 = Expr::binary(BinaryOp::Shr, ll.clone(), c32.clone(), NjTy::U64);
                let b0 = Expr::binary(BinaryOp::And, rl.clone(), mask32.clone(), NjTy::U64);
                let b1 = Expr::binary(BinaryOp::Shr, rl.clone(), c32.clone(), NjTy::U64);
                let p00 = Expr::binary(BinaryOp::Mul, a0.clone(), b0.clone(), NjTy::U64);
                let p01 = Expr::binary(BinaryOp::Mul, a0, b1.clone(), NjTy::U64);
                let p10 = Expr::binary(BinaryOp::Mul, a1.clone(), b0, NjTy::U64);
                let p11 = Expr::binary(BinaryOp::Mul, a1, b1, NjTy::U64);
                let mid = Expr::binary(BinaryOp::Add, Expr::binary(BinaryOp::Shr, p00, c32.clone(), NjTy::U64), Expr::binary(BinaryOp::Add, Expr::binary(BinaryOp::And, p01.clone(), mask32.clone(), NjTy::U64), Expr::binary(BinaryOp::And, p10.clone(), mask32, NjTy::U64), NjTy::U64), NjTy::U64);
                let hi_carry = Expr::binary(BinaryOp::Add, p11, Expr::binary(BinaryOp::Add, Expr::binary(BinaryOp::Shr, p01, c32.clone(), NjTy::U64), Expr::binary(BinaryOp::Add, Expr::binary(BinaryOp::Shr, p10, c32.clone(), NjTy::U64), Expr::binary(BinaryOp::Shr, mid, c32, NjTy::U64), NjTy::U64), NjTy::U64), NjTy::U64);
                let lo = Expr::binary(BinaryOp::Mul, ll.clone(), rl.clone(), NjTy::U64);
                let hi = Expr::binary(BinaryOp::Add, hi_carry, Expr::binary(BinaryOp::Add, Expr::binary(BinaryOp::Mul, lh, rl, NjTy::U64), Expr::binary(BinaryOp::Mul, ll, rh, NjTy::U64), NjTy::U64), NjTy::U64);
                self.make_i128(ty, lo, hi)
            }
            BinaryOp::Shl => {
                let sh = Expr::binary(BinaryOp::And, rl, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(127) }, NjTy::U64);
                let sh_l = self.alloc_local(NjTy::U64);
                self.emit(Op::LocalSet { idx: sh_l, val: sh });
                let s = Expr::LocalGet(sh_l);
                let ge64 = Expr::binary(BinaryOp::Ge, s.clone(), Expr::Const { ty: NjTy::U64, val: ConstVal::I64(64) }, NjTy::U64);
                let eq0 = Expr::binary(BinaryOp::Eq, s.clone(), Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0) }, NjTy::U64);
                let lo = Expr::Select { cond: Box::new(ge64.clone()), then_val: Box::new(Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0) }), else_val: Box::new(Expr::binary(BinaryOp::Shl, ll.clone(), s.clone(), NjTy::U64)) };
                let hi_lt64 = Expr::Select { cond: Box::new(eq0), then_val: Box::new(lh.clone()), else_val: Box::new(Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Shl, lh, s.clone(), NjTy::U64), Expr::binary(BinaryOp::Shr, ll.clone(), Expr::binary(BinaryOp::Sub, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(64) }, s.clone(), NjTy::U64), NjTy::U64), NjTy::U64)) };
                let hi = Expr::Select { cond: Box::new(ge64), then_val: Box::new(Expr::binary(BinaryOp::Shl, ll, Expr::binary(BinaryOp::Sub, s, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(64) }, NjTy::U64), NjTy::U64)), else_val: Box::new(hi_lt64) };
                self.make_i128(ty, lo, hi)
            }
            BinaryOp::Shr => {
                let sh = Expr::binary(BinaryOp::And, rl, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(127) }, NjTy::U64);
                let sh_l = self.alloc_local(NjTy::U64);
                self.emit(Op::LocalSet { idx: sh_l, val: sh });
                let s = Expr::LocalGet(sh_l);
                let ge64 = Expr::binary(BinaryOp::Ge, s.clone(), Expr::Const { ty: NjTy::U64, val: ConstVal::I64(64) }, NjTy::U64);
                let eq0 = Expr::binary(BinaryOp::Eq, s.clone(), Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0) }, NjTy::U64);
                let hi_ty = if signed { NjTy::I64 } else { NjTy::U64 };
                let lh_t = coerce_njvm_expr(lh.clone(), NjTy::U64, hi_ty);
                let s_t = coerce_njvm_expr(s.clone(), NjTy::U64, hi_ty);
                let hi_small = coerce_njvm_expr(Expr::binary(BinaryOp::Shr, lh_t.clone(), s_t, hi_ty), hi_ty, NjTy::U64);
                let hi_big = if signed { coerce_njvm_expr(Expr::binary(BinaryOp::Shr, lh_t.clone(), Expr::Const { ty: NjTy::I64, val: ConstVal::I64(63) }, NjTy::I64), NjTy::I64, NjTy::U64) } else { Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0) } };
                let hi = Expr::Select { cond: Box::new(ge64.clone()), then_val: Box::new(hi_big), else_val: Box::new(hi_small) };
                let lo_small = Expr::Select { cond: Box::new(eq0), then_val: Box::new(ll.clone()), else_val: Box::new(Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Shr, ll, s.clone(), NjTy::U64), Expr::binary(BinaryOp::Shl, lh, Expr::binary(BinaryOp::Sub, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(64) }, s.clone(), NjTy::U64), NjTy::U64), NjTy::U64)) };
                let lo_big = coerce_njvm_expr(Expr::binary(BinaryOp::Shr, lh_t, coerce_njvm_expr(Expr::binary(BinaryOp::Sub, s, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(64) }, NjTy::U64), NjTy::U64, hi_ty), hi_ty), hi_ty, NjTy::U64);
                let lo = Expr::Select { cond: Box::new(ge64), then_val: Box::new(lo_big), else_val: Box::new(lo_small) };
                self.make_i128(ty, lo, hi)
            }
            BinaryOp::Div | BinaryOp::Rem => {
                let sym = match (op, signed) {
                    (BinaryOp::Div, true) => "__divti3",
                    (BinaryOp::Div, false) => "__udivti3",
                    (BinaryOp::Rem, true) => "__modti3",
                    (BinaryOp::Rem, false) => "__umodti3",
                    _ => unreachable!(),
                };
                let i128_abi = { let ts = self.cx.types.borrow(); let mut m = self.cx.module.borrow_mut(); ts.to_abi_type(ty, &mut m.ir.abi_structs) };
                let fidx = self.cx.module.borrow_mut().intern_extern_func(sym, CallCSig { params: vec![i128_abi, i128_abi], ret: i128_abi, fixed_args: None });
                let lp = self.materialize_to_ptr(lhs);
                let rp = self.materialize_to_ptr(rhs);
                let (_, off) = self.alloc_frame_slot(16, 16);
                let out_p = self.frame_ptr_expr(off);
                self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![lp, rp], sret_dst: Some(out_p), ret_local: None });
                self.cx.alloc_val(ValKind::FrameAgg { frame_offset: off, size: 16 }, ty)
            }
            _ => self.cx.alloc_val(ValKind::Zero, ty),
        }
    }
}

pub fn int_bits_const(ty: NjTy, bits: u128) -> Expr {
    let val = match ty {
        NjTy::I8 => ConstVal::I32((bits as i8) as i32),
        NjTy::U8 => ConstVal::I32((bits as u8) as i32),
        NjTy::I16 => ConstVal::I32((bits as i16) as i32),
        NjTy::U16 => ConstVal::I32((bits as u16) as i32),
        NjTy::I32 | NjTy::U32 => ConstVal::I32(bits as i32),
        NjTy::I64 | NjTy::U64 | NjTy::Ptr => ConstVal::I64(bits as i64),
        NjTy::F32 => ConstVal::F32(bits as u32),
        NjTy::F64 => ConstVal::F64(bits as u64),
        NjTy::V128 => ConstVal::V128(bits.to_le_bytes()),
    };
    Expr::Const { ty, val }
}

pub fn coerce_njvm_expr(e: Expr, from: NjTy, to: NjTy) -> Expr {
    if from == to { return e; }
    match (from, to) {
        (NjTy::F32, NjTy::I32 | NjTy::U32) | (NjTy::I32 | NjTy::U32, NjTy::F32)
        | (NjTy::F64, NjTy::I64 | NjTy::U64) | (NjTy::I64 | NjTy::U64, NjTy::F64) => {
            Expr::Bitcast { from, to, val: Box::new(e) }
        }
        (NjTy::Ptr, NjTy::I64 | NjTy::U64) | (NjTy::I64 | NjTy::U64, NjTy::Ptr) => {
            Expr::Convert { from, to, val: Box::new(e) }
        }
        (NjTy::Ptr, other) => Expr::Convert {
            from: NjTy::U64,
            to: other,
            val: Box::new(Expr::Convert { from: NjTy::Ptr, to: NjTy::U64, val: Box::new(e) }),
        },
        (other, NjTy::Ptr) => Expr::Convert {
            from: NjTy::U64,
            to: NjTy::Ptr,
            val: Box::new(Expr::Convert { from: other, to: NjTy::U64, val: Box::new(e) }),
        },
        (NjTy::V128, _) => {
            let lo64 = Expr::SimdExtractLane {
                shape: njvm_ir::SimdLaneShape::I64x2,
                signed: false,
                lane: 0,
                vec: Box::new(e),
            };
            coerce_njvm_expr(lo64, NjTy::I64, to)
        }
        (_, NjTy::V128) => {
            let v64 = coerce_njvm_expr(e, from, NjTy::I64);
            Expr::SimdSplat {
                shape: njvm_ir::SimdLaneShape::I64x2,
                val: Box::new(v64),
            }
        }
        _ => Expr::Convert { from, to, val: Box::new(e) },
    }
}

pub fn to_signed_njvm(ty: NjTy) -> NjTy {
    match ty {
        NjTy::U8 => NjTy::I8,
        NjTy::U16 => NjTy::I16,
        NjTy::U32 => NjTy::I32,
        NjTy::U64 | NjTy::Ptr => NjTy::I64,
        other => other,
    }
}

pub fn to_unsigned_njvm(ty: NjTy) -> NjTy {
    match ty {
        NjTy::I8 => NjTy::U8,
        NjTy::I16 => NjTy::U16,
        NjTy::I32 => NjTy::U32,
        NjTy::I64 | NjTy::Ptr => NjTy::U64,
        other => other,
    }
}

impl<'a, 'tcx> BackendTypes for Builder<'a, 'tcx> {
    type Value = ValueRef;
    type Function = ValueRef;
    type BasicBlock = BasicBlockId;
    type Type = TypeRef;
    type FunctionSignature = TypeRef;
    type Funclet = NjFunclet;
    type DIScope = DebugScope;
    type DILocation = DebugLoc;
    type DIVariable = DebugVar;
}

impl<'a, 'tcx> rustc_middle::ty::layout::HasTyCtxt<'tcx> for Builder<'a, 'tcx> {
    fn tcx(&self) -> TyCtxt<'tcx> { self.cx.tcx }
}
impl<'a, 'tcx> HasTypingEnv<'tcx> for Builder<'a, 'tcx> {
    fn typing_env(&self) -> ty::TypingEnv<'tcx> { self.cx.typing_env() }
}
impl<'a, 'tcx> rustc_abi::HasDataLayout for Builder<'a, 'tcx> {
    fn data_layout(&self) -> &rustc_abi::TargetDataLayout { self.cx.data_layout() }
}
impl<'a, 'tcx> LayoutOfHelpers<'tcx> for Builder<'a, 'tcx> {
    fn handle_layout_err(&self, err: LayoutError<'tcx>, span: Span, ty: Ty<'tcx>) -> ! {
        self.cx.handle_layout_err(err, span, ty)
    }
}
impl<'a, 'tcx> FnAbiOfHelpers<'tcx> for Builder<'a, 'tcx> {
    fn handle_fn_abi_err(&self, err: FnAbiError<'tcx>, span: Span, req: FnAbiRequest<'tcx>) -> ! {
        self.cx.handle_fn_abi_err(err, span, req)
    }
}

impl<'a, 'tcx> BuilderMethods<'a, 'tcx> for Builder<'a, 'tcx> {
    type CodegenCx = CodegenCx<'tcx>;

    fn build(cx: &'a CodegenCx<'tcx>, llbb: BasicBlockId) -> Self {
        let current_fn = {
            let m = cx.module.borrow();
            m.open_functions
                .iter()
                .find(|(_, f)| f.func_idx == llbb.func_idx)
                .map(|(k, _)| k.clone())
                .unwrap_or_default()
        };
        Self { cx, current_bb: llbb, current_fn }
    }

    fn cx(&self) -> &CodegenCx<'tcx> { self.cx }
    fn llbb(&self) -> BasicBlockId { self.current_bb }
    fn set_span(&mut self, _span: Span) {}

    fn append_block(cx: &'a CodegenCx<'tcx>, llfn: ValueRef, _name: &str) -> BasicBlockId {
        let fn_name = match &cx.values.borrow().get(llfn).kind {
            ValKind::FuncRef { name, .. } => name.clone(),
            _ => panic!("append_block on non-function"),
        };
        let mut m = cx.module.borrow_mut();
        m.open_functions.get_mut(&fn_name).expect("open function").append_block()
    }

    fn append_sibling_block(&mut self, _name: &str) -> BasicBlockId {
        let mut m = self.cx.module.borrow_mut();
        m.open_functions.get_mut(&self.current_fn).expect("open function").append_block()
    }

    fn switch_to_block(&mut self, llbb: BasicBlockId) {
        if llbb.func_idx != self.current_bb.func_idx {
            let m = self.cx.module.borrow();
            if let Some((k, _)) = m
                .open_functions
                .iter()
                .find(|(_, f)| f.func_idx == llbb.func_idx)
            {
                self.current_fn = k.clone();
            }
        }
        self.current_bb = llbb;
    }

    fn ret_void(&mut self) {
        let ir_res = {
            let m = self.cx.module.borrow();
            m.open_functions.get(&self.current_fn).and_then(|f| f.ir_results.first().copied())
        };
        if let Some(rt) = ir_res {
            self.terminate(Op::Return { vals: vec![zero_const_expr(rt)] });
        } else {
            self.terminate(Op::Return { vals: vec![] });
        }
    }

    fn ret(&mut self, v: ValueRef) {
        let (has_agg_ret, ir_res, ret_ty) = {
            let m = self.cx.module.borrow();
            let f = m.open_functions.get(&self.current_fn).expect("open function");
            (f.has_agg_ret, f.ir_results.first().copied(), f.ret_ty)
        };
        if has_agg_ret {
            // Hidden sret pointer is IR param 0
            let sret_ptr = self.cx.alloc_val(ValKind::Local { local_idx: 0, nj_ty: NjTy::Ptr }, self.cx.type_ptr());
            self.store_value_to_ptr(v, sret_ptr);
            self.terminate(Op::Return { vals: vec![] });
        } else if let Some(rt) = ir_res {
            let e = self.val_to_expr_as(v, rt);
            self.terminate(Op::Return { vals: vec![e] });
        } else {
            let _ = ret_ty;
            self.terminate(Op::Return { vals: vec![] });
        }
    }

    fn br(&mut self, dest: BasicBlockId) {
        self.terminate(Op::Jmp { target: dest.label_id });
    }

    fn cond_br(&mut self, cond: ValueRef, then_llbb: BasicBlockId, else_llbb: BasicBlockId) {
        let c = self.val_to_expr_as(cond, NjTy::I32);
        self.emit(Op::JmpIf { cond: c, target: then_llbb.label_id });
        self.terminate(Op::Jmp { target: else_llbb.label_id });
    }

    fn switch(&mut self, v: ValueRef, else_llbb: BasicBlockId, cases: impl ExactSizeIterator<Item = (u128, BasicBlockId)>) {
        let ty = self.cx.val_ty(v);
        let is_128 = self.cx.int_width(ty) == Some(128);
        if is_128 {
            let (vlo, vhi) = self.i128_parts(v);
            let lo_l = self.alloc_local(NjTy::U64);
            let hi_l = self.alloc_local(NjTy::U64);
            self.emit(Op::LocalSet { idx: lo_l, val: vlo });
            self.emit(Op::LocalSet { idx: hi_l, val: vhi });
            for (cval, target) in cases {
                let eq_lo = Expr::binary(BinaryOp::Eq, Expr::LocalGet(lo_l), Expr::Const { ty: NjTy::U64, val: ConstVal::I64((cval as u64) as i64) }, NjTy::U64);
                let eq_hi = Expr::binary(BinaryOp::Eq, Expr::LocalGet(hi_l), Expr::Const { ty: NjTy::U64, val: ConstVal::I64(((cval >> 64) as u64) as i64) }, NjTy::U64);
                let cond = Expr::binary(BinaryOp::And, eq_lo, eq_hi, NjTy::I32);
                self.emit(Op::JmpIf { cond, target: target.label_id });
            }
            self.terminate(Op::Jmp { target: else_llbb.label_id });
            return;
        }
        let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::U64);
        let (expr, from) = self.val_to_expr(v);
        let norm = coerce_njvm_expr(expr, from, sc);
        let scrut_l = self.alloc_local(sc);
        self.emit(Op::LocalSet { idx: scrut_l, val: norm });
        for (cval, target) in cases {
            let cond = Expr::binary(BinaryOp::Eq, Expr::LocalGet(scrut_l), int_bits_const(sc, cval), sc);
            self.emit(Op::JmpIf { cond, target: target.label_id });
        }
        self.terminate(Op::Jmp { target: else_llbb.label_id });
    }

    fn invoke(
        &mut self,
        llty: TypeRef,
        fn_attrs: Option<&CodegenFnAttrs>,
        fn_abi: Option<&FnAbi<'tcx, Ty<'tcx>>>,
        llfn: ValueRef,
        return_slot: ReturnSlot<ValueRef>,
        args: &[ValueRef],
        then: BasicBlockId,
        catch: BasicBlockId,
        funclet: Option<&NjFunclet>,
        instance: Option<Instance<'tcx>>,
    ) -> ValueRef {
        if self.cx.tcx.sess.panic_strategy() == rustc_target::spec::PanicStrategy::Abort {
            let res = self.call(llty, fn_attrs, fn_abi, llfn, return_slot, args, funclet, instance);
            self.br(then);
            return res;
        }
        // Plan A (setjmp/longjmp + TLS unwind chain):
        //   frame.prev = *TLS_HEAD;
        //   *TLS_HEAD = &frame;
        //   if setjmp(&frame.jmp_buf) != 0 { goto catch; }
        //   res = call(...);
        //   *TLS_HEAD = frame.prev;
        //   goto then;
        let head_gid = self.cx.module.borrow_mut().intern_extern_global(crate::unwind::TLS_HEAD_SYM, true, 8);
        let (_, frame_off) = self.alloc_frame_slot(crate::unwind::UNWIND_FRAME_SIZE, crate::unwind::UNWIND_FRAME_ALIGN);
        let frame_ptr = self.frame_ptr_expr(frame_off);
        let prev_l = self.alloc_local(NjTy::Ptr);
        let sj_l = self.alloc_local(NjTy::I32);

        // prev = *TLS_HEAD
        self.emit(Op::LocalSet {
            idx: prev_l,
            val: Expr::Load {
                ty: MemType::Ptr,
                ptr: Box::new(Expr::ExternGlobalAddr(head_gid)),
                offset: 0,
                align: 8,
            },
        });
        // frame->prev = prev
        self.emit(Op::Store {
            ty: MemType::Ptr,
            ptr: frame_ptr.clone(),
            val: Expr::LocalGet(prev_l),
            offset: 0,
            align: 8,
        });
        // *TLS_HEAD = &frame
        self.emit(Op::Store {
            ty: MemType::Ptr,
            ptr: Expr::ExternGlobalAddr(head_gid),
            val: frame_ptr.clone(),
            offset: 0,
            align: 8,
        });
        // sj = setjmp(&frame + UNWIND_FRAME_JMPBUF_OFF)
        let jmpbuf_ptr = Expr::Binary {
            op: BinaryOp::Add,
            lhs: Box::new(frame_ptr),
            rhs: Box::new(Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(crate::unwind::UNWIND_FRAME_JMPBUF_OFF as i64) }),
            ty: NjTy::Ptr,
        };
        self.emit(Op::Setjmp { buf: jmpbuf_ptr, dest: sj_l });
        // if sj != 0 -> goto catch (longjmp already popped *TLS_HEAD)
        self.emit(Op::JmpIf { cond: Expr::LocalGet(sj_l), target: catch.label_id });

        let res = self.call(llty, fn_attrs, fn_abi, llfn, return_slot, args, funclet, instance);

        // Normal return: restore *TLS_HEAD = prev
        self.emit(Op::Store {
            ty: MemType::Ptr,
            ptr: Expr::ExternGlobalAddr(head_gid),
            val: Expr::LocalGet(prev_l),
            offset: 0,
            align: 8,
        });
        self.br(then);
        res
    }

    fn unreachable(&mut self) {
        self.terminate(Op::Unreachable);
    }

    fn add(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Add, lhs, rhs, None) }
    fn fadd(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Add, lhs, rhs, None) }
    fn fadd_fast(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.fadd(lhs, rhs) }
    fn fadd_algebraic(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.fadd(lhs, rhs) }
    fn sub(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Sub, lhs, rhs, None) }
    fn fsub(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Sub, lhs, rhs, None) }
    fn fsub_fast(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.fsub(lhs, rhs) }
    fn fsub_algebraic(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.fsub(lhs, rhs) }
    fn mul(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Mul, lhs, rhs, None) }
    fn fmul(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Mul, lhs, rhs, None) }
    fn fmul_fast(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.fmul(lhs, rhs) }
    fn fmul_algebraic(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.fmul(lhs, rhs) }
    fn udiv(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Div, lhs, rhs, Some(false)) }
    fn exactudiv(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.udiv(lhs, rhs) }
    fn sdiv(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Div, lhs, rhs, Some(true)) }
    fn exactsdiv(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.sdiv(lhs, rhs) }
    fn fdiv(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Div, lhs, rhs, None) }
    fn fdiv_fast(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.fdiv(lhs, rhs) }
    fn fdiv_algebraic(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.fdiv(lhs, rhs) }
    fn urem(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Rem, lhs, rhs, Some(false)) }
    fn srem(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Rem, lhs, rhs, Some(true)) }
    fn frem(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(lhs);
        let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
        let (sym, abi) = if sc == NjTy::F32 { ("fmodf", AbiType::F32) } else { ("fmod", AbiType::F64) };
        let fidx = self.cx.module.borrow_mut().intern_extern_func(sym, CallCSig { params: vec![abi, abi], ret: abi, fixed_args: None });
        let l = self.val_to_expr_as(lhs, sc);
        let r = self.val_to_expr_as(rhs, sc);
        let dst = self.alloc_local(sc);
        self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![l, r], sret_dst: None, ret_local: Some(dst) });
        self.cx.alloc_val(ValKind::Local { local_idx: dst, nj_ty: sc }, ty)
    }
    fn frem_fast(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.frem(lhs, rhs) }
    fn frem_algebraic(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.frem(lhs, rhs) }
    fn shl(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Shl, lhs, rhs, Some(false)) }
    fn lshr(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Shr, lhs, rhs, Some(false)) }
    fn ashr(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Shr, lhs, rhs, Some(true)) }
    fn and(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::And, lhs, rhs, Some(false)) }
    fn or(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Or, lhs, rhs, Some(false)) }
    fn xor(&mut self, lhs: ValueRef, rhs: ValueRef) -> ValueRef { self.int_binop_typed(BinaryOp::Xor, lhs, rhs, Some(false)) }

    fn neg(&mut self, v: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(v);
        if self.cx.int_width(ty) == Some(128) {
            let z = self.cx.const_u128(0);
            return self.sub(z, v);
        }
        let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::I64);
        let e = self.val_to_expr_as(v, sc);
        self.new_scalar_val(ty, sc, Expr::binary(BinaryOp::Sub, zero_const_expr(sc), e, sc))
    }
    fn fneg(&mut self, v: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(v);
        let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
        let e = self.val_to_expr_as(v, sc);
        self.new_scalar_val(ty, sc, Expr::unary(UnaryOp::Neg, e, sc))
    }
    fn not(&mut self, v: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(v);
        if matches!(self.cx.types.borrow().get(ty), NjTypeKind::Bool) {
            let e = self.val_to_expr_as(v, NjTy::U8);
            let x = Expr::binary(BinaryOp::Xor, e, Expr::Const { ty: NjTy::U8, val: ConstVal::I32(1) }, NjTy::U8);
            return self.new_scalar_val(ty, NjTy::U8, x);
        }
        if self.cx.int_width(ty) == Some(128) {
            let all1 = self.cx.const_u128(u128::MAX);
            return self.xor(v, all1);
        }
        let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::U64);
        let e = self.val_to_expr_as(v, sc);
        let mask = match sc {
            NjTy::I8 | NjTy::U8 => Expr::Const { ty: sc, val: ConstVal::I32(0xff) },
            NjTy::I16 | NjTy::U16 => Expr::Const { ty: sc, val: ConstVal::I32(0xffff) },
            NjTy::I32 | NjTy::U32 => Expr::Const { ty: sc, val: ConstVal::I32(-1) },
            _ => Expr::Const { ty: sc, val: ConstVal::I64(-1) },
        };
        self.new_scalar_val(ty, sc, Expr::binary(BinaryOp::Xor, e, mask, sc))
    }

    fn checked_binop(&mut self, oop: OverflowOp, ty: Ty<'_>, lhs: ValueRef, rhs: ValueRef) -> (ValueRef, ValueRef) {
        let is_signed = ty.is_signed();
        let bool_ty = self.cx.intern_type(NjTypeKind::Bool);
        let val_ty = self.cx.val_ty(lhs);
        let width = self.cx.int_width(val_ty).unwrap_or(64);
        if matches!(width, 32 | 64) {
            let nj_ty = match (width, is_signed) {
                (32, true) => NjTy::I32,
                (32, false) => NjTy::U32,
                (64, true) => NjTy::I64,
                (64, false) => NjTy::U64,
                _ => unreachable!(),
            };
            let nj_op = match oop {
                OverflowOp::Add => njvm_ir::OverflowOp::Add,
                OverflowOp::Sub => njvm_ir::OverflowOp::Sub,
                OverflowOp::Mul => njvm_ir::OverflowOp::Mul,
            };
            let l = self.val_to_expr_as(lhs, nj_ty);
            let r = self.val_to_expr_as(rhs, nj_ty);
            let val_local = self.alloc_local(nj_ty);
            let ov_local = self.alloc_local(NjTy::I32);
            self.emit(Op::OverflowArith {
                op: nj_op,
                ty: nj_ty,
                lhs: l,
                rhs: r,
                value: val_local,
                overflowed: ov_local,
            });
            let res = self.cx.alloc_val(ValKind::Local { local_idx: val_local, nj_ty }, val_ty);
            let ov_b = self.cx.alloc_val(ValKind::Local { local_idx: ov_local, nj_ty: NjTy::I32 }, bool_ty);
            return (res, ov_b);
        }
        match oop {
            OverflowOp::Add => {
                let res = self.add(lhs, rhs);
                let ov = if is_signed {
                    let zero = self.cx.const_uint(self.cx.val_ty(lhs), 0);
                    let rhs_neg = self.icmp(IntPredicate::IntSLT, rhs, zero);
                    let res_lt = self.icmp(IntPredicate::IntSLT, res, lhs);
                    let res_gt = self.icmp(IntPredicate::IntSGT, res, lhs);
                    self.select(rhs_neg, res_gt, res_lt)
                } else {
                    self.icmp(IntPredicate::IntULT, res, lhs)
                };
                let ov_b = self.intcast(ov, bool_ty, false);
                (res, ov_b)
            }
            OverflowOp::Sub => {
                let res = self.sub(lhs, rhs);
                let ov = if is_signed {
                    let zero = self.cx.const_uint(self.cx.val_ty(lhs), 0);
                    let rhs_neg = self.icmp(IntPredicate::IntSLT, rhs, zero);
                    let res_lt = self.icmp(IntPredicate::IntSLT, res, lhs);
                    let res_gt = self.icmp(IntPredicate::IntSGT, res, lhs);
                    self.select(rhs_neg, res_lt, res_gt)
                } else {
                    self.icmp(IntPredicate::IntULT, lhs, rhs)
                };
                let ov_b = self.intcast(ov, bool_ty, false);
                (res, ov_b)
            }
            OverflowOp::Mul => {
                let res = self.mul(lhs, rhs);
                let val_ty = self.cx.val_ty(lhs);
                let width = self.cx.int_width(val_ty).unwrap_or(64);
                let ov = if width <= 32 {
                    let wide_ty = self.cx.intern_type(NjTypeKind::Int { bits: 64, signed: is_signed });
                    let wl = self.intcast(lhs, wide_ty, is_signed);
                    let wr = self.intcast(rhs, wide_ty, is_signed);
                    let wp = self.mul(wl, wr);
                    let tr = self.intcast(res, wide_ty, is_signed);
                    self.icmp(IntPredicate::IntNE, wp, tr)
                } else {
                    // 64/128-bit overflow check: rhs != 0 && (res / rhs) != lhs
                    let zero = self.cx.const_uint(val_ty, 0);
                    let nz = self.icmp(IntPredicate::IntNE, rhs, zero);
                    let safe_rhs = self.select(nz, rhs, self.cx.const_uint(val_ty, 1));
                    let q = if is_signed { self.sdiv(res, safe_rhs) } else { self.udiv(res, safe_rhs) };
                    let ne = self.icmp(IntPredicate::IntNE, q, lhs);
                    self.and(nz, ne)
                };
                let ov_b = self.intcast(ov, bool_ty, false);
                (res, ov_b)
            }
        }
    }

    fn from_immediate(&mut self, val: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(val);
        if matches!(self.cx.types.borrow().get(ty), NjTypeKind::Bool) {
            let u8_ty = self.cx.type_i8();
            let e = self.val_to_expr_as(val, NjTy::U8);
            let m = Expr::binary(BinaryOp::And, e, Expr::Const { ty: NjTy::U8, val: ConstVal::I32(1) }, NjTy::U8);
            return self.new_scalar_val(u8_ty, NjTy::U8, m);
        }
        val
    }

    fn to_immediate_scalar(&mut self, val: ValueRef, scalar: Scalar) -> ValueRef {
        if scalar.is_bool() {
            let bool_ty = self.cx.intern_type(NjTypeKind::Bool);
            let e = self.val_to_expr_as(val, NjTy::U8);
            let m = Expr::binary(BinaryOp::And, e, Expr::Const { ty: NjTy::U8, val: ConstVal::I32(1) }, NjTy::U8);
            return self.new_scalar_val(bool_ty, NjTy::U8, m);
        }
        val
    }

    fn alloca(&mut self, size: Size, align: Align) -> ValueRef {
        let sz = size.bytes().max(1) as u32;
        let al = align.bytes().max(1) as u32;
        let (_, off) = self.alloc_frame_slot(sz, al);
        self.cx.alloc_val(ValKind::FramePtr { frame_offset: off }, self.cx.type_ptr())
    }

    fn alloca_with_ty(&mut self, layout: TyAndLayout<'tcx>) -> ValueRef {
        self.alloca(layout.size, layout.align)
    }

    fn load(&mut self, ty: TypeRef, ptr: ValueRef, _align: Align) -> ValueRef {
        self.load_value_from_ptr(ty, ptr)
    }

    fn volatile_load(&mut self, ty: TypeRef, ptr: ValueRef, _align: Align) -> ValueRef {
        self.load_value_from_ptr(ty, ptr)
    }

    fn atomic_load(&mut self, ty: TypeRef, ptr: ValueRef, _order: AtomicOrdering, _volatile: bool, size: Size) -> ValueRef {
        let w = size.bytes() as u8;
        if matches!(w, 1 | 2 | 4 | 8) {
            let p = self.val_to_expr_as(ptr, NjTy::Ptr);
            let res_nj = if w == 8 { NjTy::U64 } else { NjTy::U32 };
            let dst = self.alloc_local(res_nj);
            self.emit(Op::Atomic {
                op: AtomicOp::Load,
                width: w,
                offset: 0,
                ptr: Some(p),
                val: None,
                replacement: None,
                dest: Some(dst),
            });
            let target_sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(res_nj);
            let e = coerce_njvm_expr(Expr::LocalGet(dst), res_nj, target_sc);
            self.new_scalar_val(ty, target_sc, e)
        } else {
            self.load_value_from_ptr(ty, ptr)
        }
    }

    fn load_operand(&mut self, place: PlaceRef<'tcx, ValueRef>) -> OperandRef<'tcx, ValueRef> {
        if place.layout.is_zst() {
            return OperandRef::zero_sized(place.layout);
        }
        if matches!(place.layout.backend_repr, BackendRepr::Scalar(_) | BackendRepr::SimdVector { .. }) {
            let ty = self.cx.backend_type(place.layout);
            let mut val = self.load(ty, place.val.llval, place.val.align);
            if let BackendRepr::Scalar(scalar) = place.layout.backend_repr {
                val = self.to_immediate_scalar(val, scalar);
            }
            return OperandRef { val: OperandValue::Immediate(val), layout: place.layout, move_annotation: None };
        }
        match place.layout.backend_repr {
            BackendRepr::ScalarPair { a, b, b_offset } => {
                let a_ty = self.cx.scalar_pair_element_backend_type(place.layout, 0, false);
                let b_ty = self.cx.scalar_pair_element_backend_type(place.layout, 1, false);
                let a_val = self.load(a_ty, place.val.llval, place.val.align);
                let a_val = self.to_immediate_scalar(a_val, a);
                let b_ptr = if b_offset.bytes() > 0 {
                    let off = self.cx.const_usize(b_offset.bytes());
                    self.inbounds_ptradd(place.val.llval, off)
                } else {
                    place.val.llval
                };
                let b_val = self.load(b_ty, b_ptr, place.val.align.restrict_for_offset(b_offset));
                let b_val = self.to_immediate_scalar(b_val, b);
                OperandRef { val: OperandValue::Pair(a_val, b_val), layout: place.layout, move_annotation: None }
            }
            _ => OperandRef { val: OperandValue::Ref(place.val), layout: place.layout, move_annotation: None },
        }
    }

    fn write_operand_repeatedly(&mut self, elem: OperandRef<'tcx, ValueRef>, count: u64, dest: PlaceRef<'tcx, ValueRef>) {
        let elem_size = elem.layout.size.bytes();
        if count == 0 || elem_size == 0 { return; }
        if count <= 16 {
            for i in 0..count {
                let off = i * elem_size;
                let dst_ptr = if off == 0 {
                    dest.val.llval
                } else {
                    let off_v = self.cx.const_usize(off);
                    self.inbounds_ptradd(dest.val.llval, off_v)
                };
                let dst_place = PlaceRef::new_sized(dst_ptr, elem.layout);
                elem.val.store(self, dst_place);
            }
            return;
        }
        // Loop in NJVM IR for larger repeat counts
        let idx_l = self.alloc_local(NjTy::U64);
        self.emit(Op::LocalSet { idx: idx_l, val: Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0) } });
        let loop_bb = self.append_sibling_block("repeat_loop");
        let body_bb = self.append_sibling_block("repeat_body");
        let done_bb = self.append_sibling_block("repeat_done");
        self.br(loop_bb);
        self.switch_to_block(loop_bb);
        let cond = Expr::binary(BinaryOp::Lt, Expr::LocalGet(idx_l), Expr::Const { ty: NjTy::U64, val: ConstVal::I64(count as i64) }, NjTy::U64);
        self.emit(Op::JmpIf { cond, target: body_bb.label_id });
        self.terminate(Op::Jmp { target: done_bb.label_id });
        self.switch_to_block(body_bb);
        let base = self.val_to_expr_as(dest.val.llval, NjTy::Ptr);
        let byte_off = Expr::binary(BinaryOp::Mul, Expr::LocalGet(idx_l), Expr::Const { ty: NjTy::U64, val: ConstVal::I64(elem_size as i64) }, NjTy::U64);
        let elem_ptr_e = Expr::binary(BinaryOp::Add, base, coerce_njvm_expr(byte_off, NjTy::U64, NjTy::Ptr), NjTy::Ptr);
        let elem_ptr = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, elem_ptr_e);
        elem.val.store(self, PlaceRef::new_sized(elem_ptr, elem.layout));
        self.emit(Op::LocalSet { idx: idx_l, val: Expr::binary(BinaryOp::Add, Expr::LocalGet(idx_l), Expr::Const { ty: NjTy::U64, val: ConstVal::I64(1) }, NjTy::U64) });
        self.br(loop_bb);
        self.switch_to_block(done_bb);
    }

    fn range_metadata(&mut self, _load: ValueRef, _range: WrappingRange) {}
    fn nonnull_metadata(&mut self, _load: ValueRef) {}

    fn store(&mut self, val: ValueRef, ptr: ValueRef, _align: Align) {
        self.store_value_to_ptr(val, ptr);
    }

    fn store_with_flags(&mut self, val: ValueRef, ptr: ValueRef, align: Align, _flags: MemFlags) {
        self.store(val, ptr, align);
    }

    fn atomic_store(&mut self, val: ValueRef, ptr: ValueRef, _order: AtomicOrdering, _volatile: bool, size: Size) {
        let w = size.bytes() as u8;
        if matches!(w, 1 | 2 | 4 | 8) {
            let p = self.val_to_expr_as(ptr, NjTy::Ptr);
            let v_ty = if w == 8 { NjTy::U64 } else { NjTy::U32 };
            let v = self.val_to_expr_as(val, v_ty);
            self.emit(Op::Atomic {
                op: AtomicOp::Store,
                width: w,
                offset: 0,
                ptr: Some(p),
                val: Some(v),
                replacement: None,
                dest: None,
            });
        } else {
            self.store_value_to_ptr(val, ptr);
        }
    }

    fn gep(&mut self, stride: Size, ptr: ValueRef, index: ValueRef) -> ValueRef {
        let base = self.val_to_expr_as(ptr, NjTy::Ptr);
        let idx = self.val_to_expr_as(index, NjTy::I64);
        let s = stride.bytes() as i64;
        let byte_off = if s == 1 {
            idx
        } else {
            Expr::binary(BinaryOp::Mul, idx, Expr::Const { ty: NjTy::I64, val: ConstVal::I64(s) }, NjTy::I64)
        };
        let res = Expr::binary(BinaryOp::Add, base, coerce_njvm_expr(byte_off, NjTy::I64, NjTy::Ptr), NjTy::Ptr);
        self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, res)
    }

    fn inbounds_gep(&mut self, stride: Size, ptr: ValueRef, index: ValueRef) -> ValueRef {
        self.gep(stride, ptr, index)
    }

    fn vscale(&mut self, ty: TypeRef) -> ValueRef { self.cx.const_uint(ty, 1) }

    fn trunc(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef { self.intcast(val, dest_ty, false) }
    fn sext(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef { self.intcast(val, dest_ty, true) }
    fn zext(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef { self.intcast(val, dest_ty, false) }

    fn fptoui_sat(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef { self.fptoui(val, dest_ty) }
    fn fptosi_sat(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef { self.fptosi(val, dest_ty) }
    fn fptoui(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let sc = to_unsigned_njvm(self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::U64));
        let (e, from) = self.val_to_expr(val);
        self.new_scalar_val(dest_ty, sc, Expr::Convert { from, to: sc, val: Box::new(e) })
    }
    fn fptosi(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let sc = to_signed_njvm(self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::I64));
        let (e, from) = self.val_to_expr(val);
        self.new_scalar_val(dest_ty, sc, Expr::Convert { from, to: sc, val: Box::new(e) })
    }
    fn uitofp(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let to = self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::F64);
        let (e, from) = self.val_to_expr(val);
        let u_from = to_unsigned_njvm(from);
        let e_u = coerce_njvm_expr(e, from, u_from);
        self.new_scalar_val(dest_ty, to, Expr::Convert { from: u_from, to, val: Box::new(e_u) })
    }
    fn sitofp(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let to = self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::F64);
        let (e, from) = self.val_to_expr(val);
        let s_from = to_signed_njvm(from);
        let e_s = coerce_njvm_expr(e, from, s_from);
        self.new_scalar_val(dest_ty, to, Expr::Convert { from: s_from, to, val: Box::new(e_s) })
    }
    fn fptrunc(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let to = self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::F32);
        let (e, from) = self.val_to_expr(val);
        self.new_scalar_val(dest_ty, to, coerce_njvm_expr(e, from, to))
    }
    fn fpext(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let to = self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::F64);
        let (e, from) = self.val_to_expr(val);
        self.new_scalar_val(dest_ty, to, coerce_njvm_expr(e, from, to))
    }
    fn ptrtoint(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let to = self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::U64);
        let e = self.val_to_expr_as(val, NjTy::Ptr);
        self.new_scalar_val(dest_ty, to, coerce_njvm_expr(e, NjTy::Ptr, to))
    }
    fn inttoptr(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let e = self.val_to_expr_as(val, NjTy::U64);
        self.new_scalar_val(dest_ty, NjTy::Ptr, coerce_njvm_expr(e, NjTy::U64, NjTy::Ptr))
    }
    fn bitcast(&mut self, val: ValueRef, dest_ty: TypeRef) -> ValueRef {
        let src_ty = self.cx.val_ty(val);
        if src_ty == dest_ty { return val; }
        let (src_sc, dst_sc) = {
            let ts = self.cx.types.borrow();
            (ts.to_njvm_scalar(src_ty), ts.to_njvm_scalar(dest_ty))
        };
        if let (Some(f), Some(t)) = (src_sc, dst_sc) {
            if f != NjTy::V128 && t != NjTy::V128 {
                let e = self.val_to_expr_as(val, f);
                return self.new_scalar_val(dest_ty, t, coerce_njvm_expr(e, f, t));
            }
        }
        // Fallback via stack frame slot
        let p = self.materialize_to_ptr(val);
        let p_v = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, p);
        self.load_value_from_ptr(dest_ty, p_v)
    }
    fn intcast(&mut self, val: ValueRef, dest_ty: TypeRef, is_signed: bool) -> ValueRef {
        let src_ty = self.cx.val_ty(val);
        let src_w = self.cx.int_width(src_ty).unwrap_or(64);
        let dst_w = self.cx.int_width(dest_ty).unwrap_or(64);
        if src_w == 128 && dst_w == 128 {
            return val;
        }
        if src_w == 128 {
            let (lo, _) = self.i128_parts(val);
            let dst_sc = self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::U64);
            return self.new_scalar_val(dest_ty, dst_sc, coerce_njvm_expr(lo, NjTy::U64, dst_sc));
        }
        if dst_w == 128 {
            let (e, from) = self.val_to_expr(val);
            let lo = if is_signed {
                let s_from = to_signed_njvm(from);
                coerce_njvm_expr(coerce_njvm_expr(e, from, s_from), s_from, NjTy::I64)
            } else {
                let u_from = to_unsigned_njvm(from);
                coerce_njvm_expr(coerce_njvm_expr(e, from, u_from), u_from, NjTy::U64)
            };
            let lo_u64 = coerce_njvm_expr(lo.clone(), if is_signed { NjTy::I64 } else { NjTy::U64 }, NjTy::U64);
            let hi = if is_signed {
                coerce_njvm_expr(Expr::binary(BinaryOp::Shr, lo, Expr::Const { ty: NjTy::I64, val: ConstVal::I64(63) }, NjTy::I64), NjTy::I64, NjTy::U64)
            } else {
                Expr::Const { ty: NjTy::U64, val: ConstVal::I64(0) }
            };
            return self.make_i128(dest_ty, lo_u64, hi);
        }
        let (e, from) = self.val_to_expr(val);
        let dst_sc = self.cx.types.borrow().to_njvm_scalar(dest_ty).unwrap_or(NjTy::U64);
        let norm_from = if is_signed { to_signed_njvm(from) } else { to_unsigned_njvm(from) };
        let e1 = coerce_njvm_expr(e, from, norm_from);
        let mut e2 = coerce_njvm_expr(e1, norm_from, dst_sc);
        if matches!(self.cx.types.borrow().get(dest_ty), NjTypeKind::Bool) {
            e2 = Expr::binary(BinaryOp::And, e2, Expr::Const { ty: dst_sc, val: ConstVal::I32(1) }, dst_sc);
        }
        self.new_scalar_val(dest_ty, dst_sc, e2)
    }
    fn pointercast(&mut self, val: ValueRef, _dest_ty: TypeRef) -> ValueRef { val }

    fn icmp(&mut self, op: IntPredicate, lhs: ValueRef, rhs: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(lhs);
        let bool_ty = self.cx.intern_type(NjTypeKind::Bool);
        let signed = matches!(op, IntPredicate::IntSGT | IntPredicate::IntSGE | IntPredicate::IntSLT | IntPredicate::IntSLE);
        if self.cx.int_width(ty) == Some(128) {
            let (llo, lhi) = self.i128_parts(lhs);
            let (rlo, rhi) = self.i128_parts(rhs);
            let hi_ty = if signed { NjTy::I64 } else { NjTy::U64 };
            let lh = coerce_njvm_expr(lhi, NjTy::U64, hi_ty);
            let rh = coerce_njvm_expr(rhi, NjTy::U64, hi_ty);
            let res = match op {
                IntPredicate::IntEQ => Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::Eq, lh, rh, hi_ty), Expr::binary(BinaryOp::Eq, llo, rlo, NjTy::U64), NjTy::I32),
                IntPredicate::IntNE => Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Ne, lh, rh, hi_ty), Expr::binary(BinaryOp::Ne, llo, rlo, NjTy::U64), NjTy::I32),
                IntPredicate::IntULT | IntPredicate::IntSLT => Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Lt, lh.clone(), rh.clone(), hi_ty), Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::Eq, lh, rh, hi_ty), Expr::binary(BinaryOp::Lt, llo, rlo, NjTy::U64), NjTy::I32), NjTy::I32),
                IntPredicate::IntULE | IntPredicate::IntSLE => Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Lt, lh.clone(), rh.clone(), hi_ty), Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::Eq, lh, rh, hi_ty), Expr::binary(BinaryOp::Le, llo, rlo, NjTy::U64), NjTy::I32), NjTy::I32),
                IntPredicate::IntUGT | IntPredicate::IntSGT => Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Gt, lh.clone(), rh.clone(), hi_ty), Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::Eq, lh, rh, hi_ty), Expr::binary(BinaryOp::Gt, llo, rlo, NjTy::U64), NjTy::I32), NjTy::I32),
                IntPredicate::IntUGE | IntPredicate::IntSGE => Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Gt, lh.clone(), rh.clone(), hi_ty), Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::Eq, lh, rh, hi_ty), Expr::binary(BinaryOp::Ge, llo, rlo, NjTy::U64), NjTy::I32), NjTy::I32),
            };
            return self.new_scalar_val(bool_ty, NjTy::U8, coerce_njvm_expr(res, NjTy::I32, NjTy::U8));
        }
        let base_sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::U64);
        let cmp_ty = if base_sc == NjTy::Ptr { NjTy::U64 } else if signed { to_signed_njvm(base_sc) } else { to_unsigned_njvm(base_sc) };
        let bop = match op {
            IntPredicate::IntEQ => BinaryOp::Eq,
            IntPredicate::IntNE => BinaryOp::Ne,
            IntPredicate::IntUGT | IntPredicate::IntSGT => BinaryOp::Gt,
            IntPredicate::IntUGE | IntPredicate::IntSGE => BinaryOp::Ge,
            IntPredicate::IntULT | IntPredicate::IntSLT => BinaryOp::Lt,
            IntPredicate::IntULE | IntPredicate::IntSLE => BinaryOp::Le,
        };
        let l = self.val_to_expr_as(lhs, cmp_ty);
        let r = self.val_to_expr_as(rhs, cmp_ty);
        let cmp_e = Expr::binary(bop, l, r, cmp_ty);
        self.new_scalar_val(bool_ty, NjTy::U8, coerce_njvm_expr(cmp_e, NjTy::I32, NjTy::U8))
    }

    fn fcmp(&mut self, op: RealPredicate, lhs: ValueRef, rhs: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(lhs);
        let bool_ty = self.cx.intern_type(NjTypeKind::Bool);
        let fty = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
        let l = self.val_to_expr_as(lhs, fty);
        let r = self.val_to_expr_as(rhs, fty);
        let e = match op {
            RealPredicate::RealPredicateFalse => Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) },
            RealPredicate::RealPredicateTrue => Expr::Const { ty: NjTy::I32, val: ConstVal::I32(1) },
            RealPredicate::RealOEQ => Expr::binary(BinaryOp::Eq, l, r, fty),
            RealPredicate::RealOGT => Expr::binary(BinaryOp::Gt, l, r, fty),
            RealPredicate::RealOGE => Expr::binary(BinaryOp::Ge, l, r, fty),
            RealPredicate::RealOLT => Expr::binary(BinaryOp::Lt, l, r, fty),
            RealPredicate::RealOLE => Expr::binary(BinaryOp::Le, l, r, fty),
            RealPredicate::RealONE => Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::Ne, l.clone(), r.clone(), fty), Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::Eq, l.clone(), l, fty), Expr::binary(BinaryOp::Eq, r.clone(), r, fty), NjTy::I32), NjTy::I32),
            RealPredicate::RealORD => Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::Eq, l.clone(), l, fty), Expr::binary(BinaryOp::Eq, r.clone(), r, fty), NjTy::I32),
            RealPredicate::RealUNO => Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Ne, l.clone(), l, fty), Expr::binary(BinaryOp::Ne, r.clone(), r, fty), NjTy::I32),
            RealPredicate::RealUNE => Expr::binary(BinaryOp::Ne, l, r, fty),
            RealPredicate::RealUEQ => Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Eq, l.clone(), r.clone(), fty), Expr::binary(BinaryOp::Or, Expr::binary(BinaryOp::Ne, l.clone(), l, fty), Expr::binary(BinaryOp::Ne, r.clone(), r, fty), NjTy::I32), NjTy::I32),
            RealPredicate::RealUGT => Expr::binary(BinaryOp::Eq, Expr::binary(BinaryOp::Le, l, r, fty), Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) }, NjTy::I32),
            RealPredicate::RealUGE => Expr::binary(BinaryOp::Eq, Expr::binary(BinaryOp::Lt, l, r, fty), Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) }, NjTy::I32),
            RealPredicate::RealULT => Expr::binary(BinaryOp::Eq, Expr::binary(BinaryOp::Ge, l, r, fty), Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) }, NjTy::I32),
            RealPredicate::RealULE => Expr::binary(BinaryOp::Eq, Expr::binary(BinaryOp::Gt, l, r, fty), Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) }, NjTy::I32),
        };
        self.new_scalar_val(bool_ty, NjTy::U8, coerce_njvm_expr(e, NjTy::I32, NjTy::U8))
    }

    fn memcpy(&mut self, dst: ValueRef, _dst_align: Align, src: ValueRef, _src_align: Align, size: ValueRef, _flags: MemFlags, _tt: Option<FncTree>) {
        let d = self.val_to_expr_as(dst, NjTy::Ptr);
        let s = self.val_to_expr_as(src, NjTy::Ptr);
        if let Some(n) = self.cx.values.borrow().as_u64(size) {
            self.emit_copy_bytes(d, s, n);
            return;
        }
        let len = self.val_to_expr_as(size, NjTy::U64);
        let fidx = self.cx.module.borrow_mut().intern_extern_func("memcpy", CallCSig { params: vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64], ret: AbiType::Ptr, fixed_args: None });
        self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![d, s, len], sret_dst: None, ret_local: None });
    }

    fn memmove(&mut self, dst: ValueRef, _dst_align: Align, src: ValueRef, _src_align: Align, size: ValueRef, _flags: MemFlags) {
        let d = self.val_to_expr_as(dst, NjTy::Ptr);
        let s = self.val_to_expr_as(src, NjTy::Ptr);
        let len = self.val_to_expr_as(size, NjTy::U64);
        let fidx = self.cx.module.borrow_mut().intern_extern_func("memmove", CallCSig { params: vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64], ret: AbiType::Ptr, fixed_args: None });
        self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![d, s, len], sret_dst: None, ret_local: None });
    }

    fn memset(&mut self, ptr: ValueRef, fill_byte: ValueRef, size: ValueRef, _align: Align, _flags: MemFlags) {
        let d = self.val_to_expr_as(ptr, NjTy::Ptr);
        let v = self.val_to_expr_as(fill_byte, NjTy::I32);
        let len = self.val_to_expr_as(size, NjTy::U64);
        let fidx = self.cx.module.borrow_mut().intern_extern_func("memset", CallCSig { params: vec![AbiType::Ptr, AbiType::I32, AbiType::U64], ret: AbiType::Ptr, fixed_args: None });
        self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![d, v, len], sret_dst: None, ret_local: None });
    }

    fn select(&mut self, cond: ValueRef, then_val: ValueRef, else_val: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(then_val);
        let c = self.val_to_expr_as(cond, NjTy::I32);
        if let Some(sc) = self.cx.types.borrow().to_njvm_scalar(ty) {
            if !matches!(sc, NjTy::F32 | NjTy::F64 | NjTy::V128) {
                let t = self.val_to_expr_as(then_val, sc);
                let e = self.val_to_expr_as(else_val, sc);
                return self.new_scalar_val(ty, sc, Expr::Select { cond: Box::new(c), then_val: Box::new(t), else_val: Box::new(e) });
            }
        }
        // Aggregate select via pointer select + copy
        let tp = self.materialize_to_ptr(then_val);
        let ep = self.materialize_to_ptr(else_val);
        let sel_p = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, Expr::Select { cond: Box::new(c), then_val: Box::new(tp), else_val: Box::new(ep) });
        self.load_value_from_ptr(ty, sel_p)
    }

    fn va_arg(&mut self, _list: ValueRef, ty: TypeRef) -> ValueRef { self.cx.const_null(ty) }

    fn extract_element(&mut self, vec: ValueRef, idx: ValueRef) -> ValueRef {
        let vty = self.cx.val_ty(vec);
        let elem_ty = self.cx.vector_element_type_and_length(vty).map_or(self.cx.type_i8(), |(e, _)| e);
        let p = self.materialize_to_ptr(vec);
        let p_v = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, p);
        let stride = Size::from_bytes(self.cx.types.borrow().size_bytes(elem_ty));
        let ep = self.gep(stride, p_v, idx);
        self.load_value_from_ptr(elem_ty, ep)
    }

    fn vector_splat(&mut self, num_elts: u64, elt: ValueRef) -> ValueRef {
        let elem_ty = self.cx.val_ty(elt);
        let vty = self.cx.intern_type(NjTypeKind::Vector { elem: elem_ty, len: num_elts });
        let (sz, align, esz) = {
            let ts = self.cx.types.borrow();
            (ts.size_bytes(vty) as u32, ts.align_bytes(vty) as u32, ts.size_bytes(elem_ty))
        };
        let (_, off) = self.alloc_frame_slot(sz.max(1), align.max(1));
        for i in 0..num_elts {
            let fp = self.frame_ptr_expr(off + (i * esz) as u32);
            let fp_v = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, fp);
            self.store_value_to_ptr(elt, fp_v);
        }
        self.cx.alloc_val(ValKind::FrameAgg { frame_offset: off, size: sz }, vty)
    }

    fn extract_value(&mut self, agg_val: ValueRef, idx: u64) -> ValueRef {
        let ty = self.cx.val_ty(agg_val);
        let (foff, fty) = self.cx.types.borrow().struct_field_offset(ty, idx as usize);
        let p = self.materialize_to_ptr(agg_val);
        let fp = if foff == 0 { p } else { Expr::binary(BinaryOp::Add, p, Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(foff as i64) }, NjTy::Ptr) };
        let fp_v = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, fp);
        self.load_value_from_ptr(fty, fp_v)
    }

    fn insert_value(&mut self, agg_val: ValueRef, elt: ValueRef, idx: u64) -> ValueRef {
        let ty = self.cx.val_ty(agg_val);
        let (sz, align, foff) = {
            let ts = self.cx.types.borrow();
            let (foff, _) = ts.struct_field_offset(ty, idx as usize);
            (ts.size_bytes(ty), ts.align_bytes(ty), foff)
        };
        let (_, off) = self.alloc_frame_slot(sz.max(1) as u32, align.max(1) as u32);
        let dst = self.frame_ptr_expr(off);
        let dst_v = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, dst.clone());
        self.store_value_to_ptr(agg_val, dst_v);
        let fp = if foff == 0 { dst } else { Expr::binary(BinaryOp::Add, dst, Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(foff as i64) }, NjTy::Ptr) };
        let fp_v = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, fp);
        self.store_value_to_ptr(elt, fp_v);
        self.cx.alloc_val(ValKind::FrameAgg { frame_offset: off, size: sz as u32 }, ty)
    }

    fn set_personality_fn(&mut self, _personality: ValueRef) {}
    fn cleanup_landing_pad(&mut self, _pers_fn: ValueRef) -> (ValueRef, ValueRef) {
        let exc_gid = self.cx.module.borrow_mut().intern_extern_global(crate::unwind::TLS_EXC_SYM, true, 8);
        let exc_e = Expr::Load {
            ty: MemType::Ptr,
            ptr: Box::new(Expr::ExternGlobalAddr(exc_gid)),
            offset: 0,
            align: 8,
        };
        let exc_v = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, exc_e);
        (exc_v, self.cx.const_i32(0))
    }
    fn filter_landing_pad(&mut self, _pers_fn: ValueRef) {}
    fn resume(&mut self, exn0: ValueRef, _exn1: ValueRef) {
        let exc_e = self.val_to_expr_as(exn0, NjTy::Ptr);
        let fidx = self.cx.module.borrow_mut().intern_extern_func(
            "_Unwind_Resume",
            CallCSig { params: vec![AbiType::Ptr], ret: AbiType::Void, fixed_args: None },
        );
        self.cx.module.borrow_mut().set_extern_func_noreturn(fidx);
        self.emit(Op::CallC {
            func_idx: fidx,
            sig_override: None,
            args: vec![exc_e],
            sret_dst: None,
            ret_local: None,
        });
        self.terminate(Op::Unreachable);
    }
    fn cleanup_pad(&mut self, _parent: Option<ValueRef>, _args: &[ValueRef]) -> NjFunclet { NjFunclet }
    fn cleanup_ret(&mut self, _funclet: &NjFunclet, unwind: Option<BasicBlockId>) {
        if let Some(u) = unwind { self.br(u); } else { self.unreachable(); }
    }
    fn catch_pad(&mut self, _parent: ValueRef, _args: &[ValueRef]) -> NjFunclet { NjFunclet }
    fn get_funclet_cleanuppad(&self, _funclet: &NjFunclet) -> ValueRef { self.cx.const_null(self.cx.type_ptr()) }
    fn catch_switch(&mut self, _parent: Option<ValueRef>, _unwind: Option<BasicBlockId>, handlers: &[BasicBlockId]) -> ValueRef {
        if let Some(&h) = handlers.first() { self.br(h); } else { self.unreachable(); }
        self.cx.const_null(self.cx.type_ptr())
    }

    fn atomic_cmpxchg(&mut self, dst: ValueRef, cmp_v: ValueRef, src: ValueRef, _order: AtomicOrdering, _failure_order: AtomicOrdering, _weak: bool) -> (ValueRef, ValueRef) {
        let ty = self.cx.val_ty(cmp_v);
        let w = self.cx.types.borrow().size_bytes(ty) as u8;
        let p = self.val_to_expr_as(dst, NjTy::Ptr);
        let op_nj = if w == 8 { NjTy::U64 } else { NjTy::U32 };
        let c = self.val_to_expr_as(cmp_v, op_nj);
        let s = self.val_to_expr_as(src, op_nj);
        let old_l = self.alloc_local(op_nj);
        self.emit(Op::Atomic { op: AtomicOp::Cmpxchg, width: w.max(1), offset: 0, ptr: Some(p), val: Some(c), replacement: Some(s), dest: Some(old_l) });
        let target_sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(op_nj);
        let old_v = self.new_scalar_val(ty, target_sc, coerce_njvm_expr(Expr::LocalGet(old_l), op_nj, target_sc));
        let ok = self.icmp(IntPredicate::IntEQ, old_v, cmp_v);
        (old_v, ok)
    }

    fn atomic_rmw(&mut self, op: AtomicRmwBinOp, dst: ValueRef, src: ValueRef, _order: AtomicOrdering, _ret_ptr: bool) -> ValueRef {
        let ty = self.cx.val_ty(src);
        let w = self.cx.types.borrow().size_bytes(ty) as u8;
        let aop = match op {
            AtomicRmwBinOp::AtomicXchg => AtomicOp::Xchg,
            AtomicRmwBinOp::AtomicAdd => AtomicOp::Add,
            AtomicRmwBinOp::AtomicSub => AtomicOp::Sub,
            AtomicRmwBinOp::AtomicAnd => AtomicOp::And,
            AtomicRmwBinOp::AtomicOr => AtomicOp::Or,
            AtomicRmwBinOp::AtomicXor => AtomicOp::Xor,
            _ => {
                // CAS loop fallback for Nand/Min/Max/UMin/UMax
                let old_l = self.alloc_local(if w == 8 { NjTy::U64 } else { NjTy::U32 });
                let loop_bb = self.append_sibling_block("rmw_cas");
                let done_bb = self.append_sibling_block("rmw_done");
                self.br(loop_bb);
                self.switch_to_block(loop_bb);
                let cur = self.atomic_load(ty, dst, AtomicOrdering::SeqCst, false, Size::from_bytes(w as u64));
                let next = match op {
                    AtomicRmwBinOp::AtomicNand => { let a = self.and(cur, src); self.not(a) }
                    AtomicRmwBinOp::AtomicMax => { let c = self.icmp(IntPredicate::IntSGT, cur, src); self.select(c, cur, src) }
                    AtomicRmwBinOp::AtomicMin => { let c = self.icmp(IntPredicate::IntSLT, cur, src); self.select(c, cur, src) }
                    AtomicRmwBinOp::AtomicUMax => { let c = self.icmp(IntPredicate::IntUGT, cur, src); self.select(c, cur, src) }
                    AtomicRmwBinOp::AtomicUMin => { let c = self.icmp(IntPredicate::IntULT, cur, src); self.select(c, cur, src) }
                    _ => src,
                };
                let (prev, ok) = self.atomic_cmpxchg(dst, cur, next, AtomicOrdering::SeqCst, AtomicOrdering::SeqCst, false);
                let op_nj = if w == 8 { NjTy::U64 } else { NjTy::U32 };
                let prev_e = self.val_to_expr_as(prev, op_nj);
                self.emit(Op::LocalSet { idx: old_l, val: prev_e });
                self.cond_br(ok, done_bb, loop_bb);
                self.switch_to_block(done_bb);
                let target_sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(op_nj);
                return self.new_scalar_val(ty, target_sc, coerce_njvm_expr(Expr::LocalGet(old_l), op_nj, target_sc));
            }
        };
        let p = self.val_to_expr_as(dst, NjTy::Ptr);
        let op_nj = if w == 8 { NjTy::U64 } else { NjTy::U32 };
        let s = self.val_to_expr_as(src, op_nj);
        let old_l = self.alloc_local(op_nj);
        self.emit(Op::Atomic { op: aop, width: w.max(1), offset: 0, ptr: Some(p), val: Some(s), replacement: None, dest: Some(old_l) });
        let target_sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(op_nj);
        self.new_scalar_val(ty, target_sc, coerce_njvm_expr(Expr::LocalGet(old_l), op_nj, target_sc))
    }

    fn atomic_fence(&mut self, _order: AtomicOrdering, _scope: SynchronizationScope) {
        self.emit(Op::Atomic { op: AtomicOp::Fence, width: 0, offset: 0, ptr: None, val: None, replacement: None, dest: None });
    }

    fn set_invariant_load(&mut self, _load: ValueRef) {}
    fn lifetime_start(&mut self, _ptr: ValueRef, _size: Size) {}
    fn lifetime_end(&mut self, _ptr: ValueRef, _size: Size) {}

    fn call(
        &mut self,
        llty: TypeRef,
        _fn_attrs: Option<&CodegenFnAttrs>,
        fn_abi: Option<&FnAbi<'tcx, Ty<'tcx>>>,
        llfn: ValueRef,
        return_slot: ReturnSlot<ValueRef>,
        args: &[ValueRef],
        _funclet: Option<&NjFunclet>,
        _instance: Option<Instance<'tcx>>,
    ) -> ValueRef {
        let actual_args_vec: Vec<ValueRef> = match return_slot {
            ReturnSlot::Indirect(ptr) => {
                let mut v = Vec::with_capacity(args.len() + 1);
                v.push(ptr);
                v.extend_from_slice(args);
                v
            }
            ReturnSlot::Direct => args.to_vec(),
        };
        let args = &actual_args_vec[..];
        let (ret_ty, sig_arg_tys, is_variadic) = match self.cx.types.borrow().get(llty).clone() {
            NjTypeKind::Func { ret, args, variadic } => (ret, args, variadic),
            _ => (TypeRef(0), vec![], false),
        };
        let variadic = is_variadic || fn_abi.is_some_and(|a| a.c_variadic);
        let fixed_args = if variadic {
            let n = fn_abi.map(|a| a.fixed_count as u32).unwrap_or(sig_arg_tys.len() as u32);
            Some(n)
        } else {
            None
        };

        let mut abi_params: Vec<AbiType> = Vec::with_capacity(args.len());
        let mut call_args: Vec<Expr> = Vec::with_capacity(args.len());
        for (i, &arg_v) in args.iter().enumerate() {
            let arg_ty = sig_arg_tys.get(i).copied().unwrap_or_else(|| self.cx.val_ty(arg_v));
            let at = {
                let ts = self.cx.types.borrow();
                let mut m = self.cx.module.borrow_mut();
                ts.to_abi_type(arg_ty, &mut m.ir.abi_structs)
            };
            if at == AbiType::Void { continue; }
            abi_params.push(at);
            if let Some(sc) = at.to_ir_type() {
                call_args.push(self.val_to_expr_as(arg_v, sc));
            } else {
                call_args.push(self.materialize_to_ptr(arg_v));
            }
        }

        let abi_ret = {
            let ts = self.cx.types.borrow();
            let mut m = self.cx.module.borrow_mut();
            ts.to_abi_type(ret_ty, &mut m.ir.abi_structs)
        };
        let has_agg_ret = matches!(abi_ret, AbiType::Struct(_));
        let call_sig = CallCSig { params: abi_params, ret: abi_ret, fixed_args };

        let (sret_off, sret_dst) = if has_agg_ret {
            let (sz, al) = {
                let ts = self.cx.types.borrow();
                (ts.size_bytes(ret_ty).max(1) as u32, ts.align_bytes(ret_ty).max(1) as u32)
            };
            let (_, off) = self.alloc_frame_slot(sz, al);
            (Some((off, sz)), Some(self.frame_ptr_expr(off)))
        } else {
            (None, None)
        };

        let ret_local = if !has_agg_ret {
            abi_ret.to_ir_type().map(|t| (self.alloc_local(t), t))
        } else {
            None
        };

        // Check if callee is a direct FuncRef
        let fn_info = self.cx.values.borrow().get(llfn).kind.clone();
        if let ValKind::FuncRef { ref name, .. } = fn_info {
            if let Some(gpu_res) = self.try_codegen_gpu_intrinsic(name, ret_ty, args) {
                return gpu_res;
            }
        }
        match fn_info {
            ValKind::FuncRef { name, .. } => {
                let local_idx = self.cx.module.borrow().local_funcs.get(&name).copied();
                if let Some(fidx) = local_idx {
                    let use_direct = !variadic && !has_agg_ret && !call_sig.params.iter().any(|p| matches!(p, AbiType::Struct(_)));
                    if use_direct {
                        let callee_params = self.cx.module.borrow().ir.functions[fidx as usize].params.clone();
                        if callee_params.len() == call_args.len() {
                            let coerced_args: Vec<Expr> = call_args.into_iter().zip(callee_params.iter()).zip(call_sig.params.iter()).map(|((e, &to_t), &ab)| {
                                let from_t = ab.to_ir_type().unwrap_or(NjTy::Ptr);
                                coerce_njvm_expr(e, from_t, to_t)
                            }).collect();
                            if let Some((rl, rt)) = ret_local {
                                let callee_rt = self.cx.module.borrow().ir.functions[fidx as usize].results.first().copied().unwrap_or(rt);
                                let ce = coerce_njvm_expr(Expr::Call { func_idx: fidx, args: coerced_args }, callee_rt, rt);
                                self.emit(Op::LocalSet { idx: rl, val: ce });
                                return self.cx.alloc_val(ValKind::Local { local_idx: rl, nj_ty: rt }, ret_ty);
                            } else {
                                self.emit(Op::Call { func_idx: fidx, args: coerced_args });
                                return self.cx.alloc_val(ValKind::Zero, ret_ty);
                            }
                        }
                    }
                    // Local function with aggregate ABI or variadic: call via CallCIndirect(FuncAddr(fidx))
                    let sig_idx = self.cx.module.borrow_mut().intern_call_c_sig(call_sig);
                    self.emit(Op::CallCIndirect {
                        sig_idx,
                        callee: Expr::FuncAddr(fidx),
                        args: call_args,
                        sret_dst,
                        ret_local: ret_local.map(|(l, _)| l),
                    });
                } else {
                    // External C / Rust crate function -> CallC
                    let ext_idx = self.cx.module.borrow_mut().intern_extern_func(&name, call_sig.clone());
                    if fn_abi.is_some_and(|a| a.ret.layout.is_uninhabited()) {
                        self.cx.module.borrow_mut().set_extern_func_noreturn(ext_idx);
                    }
                    let sig_override = Some(self.cx.module.borrow_mut().intern_call_c_sig(call_sig));
                    self.emit(Op::CallC {
                        func_idx: ext_idx,
                        sig_override,
                        args: call_args,
                        sret_dst,
                        ret_local: ret_local.map(|(l, _)| l),
                    });
                }
            }
            _ => {
                // Indirect call through function pointer
                let callee_e = self.val_to_expr_as(llfn, NjTy::Ptr);
                let sig_idx = self.cx.module.borrow_mut().intern_call_c_sig(call_sig);
                self.emit(Op::CallCIndirect {
                    sig_idx,
                    callee: callee_e,
                    args: call_args,
                    sret_dst,
                    ret_local: ret_local.map(|(l, _)| l),
                });
            }
        }

        if let Some((off, sz)) = sret_off {
            self.cx.alloc_val(ValKind::FrameAgg { frame_offset: off, size: sz }, ret_ty)
        } else if let Some((rl, rt)) = ret_local {
            self.cx.alloc_val(ValKind::Local { local_idx: rl, nj_ty: rt }, ret_ty)
        } else {
            self.cx.alloc_val(ValKind::Zero, ret_ty)
        }
    }

    fn tail_call(&mut self, llty: TypeRef, fn_attrs: Option<&CodegenFnAttrs>, fn_abi: &FnAbi<'tcx, Ty<'tcx>>, llfn: ValueRef, return_slot: ReturnSlot<ValueRef>, args: &[ValueRef], funclet: Option<&NjFunclet>, instance: Option<Instance<'tcx>>) {
        if self.try_emit_tail_call(llty, fn_abi, llfn, return_slot, args, funclet) {
            return;
        }
        let res = self.call(llty, fn_attrs, Some(fn_abi), llfn, return_slot, args, funclet, instance);
        if fn_abi.ret.is_ignore() || fn_abi.ret.is_indirect() {
            self.ret_void();
        } else {
            self.ret(res);
        }
    }

    fn apply_attrs_to_cleanup_callsite(&mut self, _llret: ValueRef) {}
}

impl<'a, 'tcx> ArgAbiBuilderMethods<'tcx> for Builder<'a, 'tcx> {
    fn store_fn_arg(&mut self, arg_abi: &ArgAbi<'tcx, Ty<'tcx>>, idx: &mut usize, dst: PlaceRef<'tcx, ValueRef>) {
        match arg_abi.mode {
            PassMode::Ignore => {}
            PassMode::Pair(_, _) => {
                let a = self.get_param(*idx); *idx += 1;
                let b = self.get_param(*idx); *idx += 1;
                self.store(a, dst.val.llval, dst.val.align);
                let b_offset = match dst.layout.backend_repr {
                    BackendRepr::ScalarPair { b_offset, .. } => b_offset,
                    _ => panic!("store_fn_arg Pair on non-ScalarPair"),
                };
                let b_ptr = if b_offset.bytes() > 0 {
                    let off = self.cx.const_usize(b_offset.bytes());
                    self.inbounds_ptradd(dst.val.llval, off)
                } else {
                    dst.val.llval
                };
                self.store(b, b_ptr, dst.val.align);
            }
            PassMode::Indirect { .. } | PassMode::IndirectUnsized { .. } => {
                let val = self.get_param(*idx); *idx += 1;
                let size = self.cx.const_usize(dst.layout.size.bytes());
                self.memcpy(dst.val.llval, dst.val.align, val, dst.val.align, size, MemFlags::empty(), None);
            }
            PassMode::Cast { ref cast, .. } => {
                let val = self.get_param(*idx); *idx += 1;
                let cast = cast.clone();
                let scratch_size = cast.size(self);
                let scratch_align = cast.align(self);
                let copy_bytes = cmp::min(cast.unaligned_size(self).bytes(), dst.layout.size.bytes());
                let scratch = self.alloca(scratch_size, scratch_align);
                rustc_codegen_ssa::mir::store_cast(self, &cast, val, scratch, scratch_align);
                let size_val = self.cx.const_usize(copy_bytes);
                self.memcpy(dst.val.llval, dst.val.align, scratch, scratch_align, size_val, MemFlags::empty(), None);
            }
            _ => {
                let val = self.get_param(*idx); *idx += 1;
                self.store(val, dst.val.llval, dst.val.align);
            }
        }
    }

    fn store_arg(&mut self, arg_abi: &ArgAbi<'tcx, Ty<'tcx>>, val: ValueRef, dst: PlaceRef<'tcx, ValueRef>) {
        match &arg_abi.mode {
            PassMode::Cast { cast, .. } => {
                let scratch_size = cast.size(self);
                let scratch_align = cast.align(self);
                let copy_bytes = cmp::min(cast.unaligned_size(self).bytes(), arg_abi.layout.size.bytes());
                let scratch = self.alloca(scratch_size, scratch_align);
                rustc_codegen_ssa::mir::store_cast(self, cast, val, scratch, scratch_align);
                let size_val = self.cx.const_usize(copy_bytes);
                self.memcpy(dst.val.llval, dst.val.align, scratch, scratch_align, size_val, MemFlags::empty(), None);
            }
            PassMode::Indirect { attrs, .. } => {
                let align = attrs.pointee_align.unwrap_or(arg_abi.layout.align);
                OperandValue::Ref(PlaceValue::new_sized(val, align)).store(self, dst);
            }
            _ => { self.store(val, dst.val.llval, dst.val.align); }
        }
    }
}

impl<'a, 'tcx> AbiBuilderMethods for Builder<'a, 'tcx> {
    fn get_param(&mut self, index: usize) -> ValueRef {
        let (has_agg_ret, param_ty, ir_idx, ir_ty, is_agg_param) = {
            let m = self.cx.module.borrow();
            let f = m.open_functions.get(&self.current_fn).expect("open function");
            let ir_idx = (index + usize::from(f.has_agg_ret)) as u32;
            let param_ty = f.param_types.get(index).copied().unwrap_or_else(|| self.cx.type_ptr());
            let ir_ty = f.ir_params.get(ir_idx as usize).copied().unwrap_or(NjTy::Ptr);
            let is_agg = f.agg_param_indices.contains(&index);
            (f.has_agg_ret, param_ty, ir_idx, ir_ty, is_agg)
        };
        let _ = has_agg_ret;
        if is_agg_param {
            // NJVM passes pointer to aggregate copy in IR param `ir_idx`.
            // Copy into local frame or return pointer depending on whether it is on-stack Indirect.
            let ptr_v = self.cx.alloc_val(ValKind::Local { local_idx: ir_idx, nj_ty: NjTy::Ptr }, self.cx.type_ptr());
            self.load_value_from_ptr(param_ty, ptr_v)
        } else {
            self.cx.alloc_val(ValKind::Local { local_idx: ir_idx, nj_ty: ir_ty }, param_ty)
        }
    }
}

impl<'a, 'tcx> StaticBuilderMethods for Builder<'a, 'tcx> {
    fn get_static(&mut self, def_id: rustc_hir::def_id::DefId) -> ValueRef {
        if let Some(&v) = self.cx.statics_cache.borrow().get(&def_id) {
            return v;
        }
        let instance = Instance::mono(self.cx.tcx, def_id);
        let sym = self.cx.tcx.symbol_name(instance).name.to_string();
        self.cx.maybe_register_gpu_shared_static(def_id, &sym);
        let is_tls = self.cx.tcx.is_thread_local_static(def_id);
        let v = self.cx.alloc_val(ValKind::SymbolAddr { name: sym, offset: 0, is_tls }, self.cx.type_ptr());
        self.cx.statics_cache.borrow_mut().insert(def_id, v);
        v
    }
}
