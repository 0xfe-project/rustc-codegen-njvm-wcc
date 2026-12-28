use njvm_ir::MemType;
use njvm_ir::{AbiType, BinaryOp, CallCSig, ConstVal, Expr, Op, SimdBinaryOp, SimdLaneShape, SimdShiftOp, SimdTernaryOp, SimdUnaryOp, Type as NjTy, UnaryOp};
use rustc_abi::Size;
use rustc_codegen_ssa::RetagInfo;
use rustc_codegen_ssa::common::IntPredicate;
use rustc_codegen_ssa::mir::IntrinsicResult;
use rustc_codegen_ssa::mir::operand::OperandRef;
use rustc_codegen_ssa::mir::place::{PlaceRef, PlaceValue};
use rustc_codegen_ssa::traits::*;
use rustc_middle::mir;
use rustc_middle::ty::{self, Instance};
use rustc_span::{BytePos, SourceFile, Span, Symbol, sym};
use rustc_target::callconv::FnAbi;

use crate::builder::{Builder, coerce_njvm_expr};
use crate::context::{CodegenCx, DebugLoc, DebugScope, DebugVar};
use crate::values::{BasicBlockId, ValKind, ValueRef};

impl<'a, 'tcx> IntrinsicCallBuilderMethods<'tcx> for Builder<'a, 'tcx> {
    fn codegen_intrinsic_call(
        &mut self,
        instance: Instance<'tcx>,
        args: &[OperandRef<'tcx, ValueRef>],
        result_layout: ty::layout::TyAndLayout<'tcx>,
        result_place: Option<PlaceValue<ValueRef>>,
        span: Span,
    ) -> IntrinsicResult<'tcx, ValueRef> {
        let result_dest = match result_place {
            Some(val) => PlaceRef::new_sized(val.llval, result_layout),
            None => {
                if result_layout.is_zst() {
                    PlaceRef::new_sized(self.cx.const_null(self.cx.type_ptr()), result_layout)
                } else {
                    let llval = self.alloca(result_layout.size, result_layout.align);
                    PlaceRef::new_sized(llval, result_layout)
                }
            }
        };
        match self.codegen_intrinsic_call_inner(instance, args, result_dest, span) {
            Ok(()) => {
                if result_place.is_some() {
                    IntrinsicResult::WroteIntoPlace
                } else {
                    IntrinsicResult::Operand(self.load_operand(result_dest).val)
                }
            }
            Err(fb) => IntrinsicResult::Fallback(fb),
        }
    }

    fn codegen_llvm_intrinsic_call(&mut self, _instance: Instance<'tcx>, _args: &[OperandRef<'tcx, ValueRef>], _is_cleanup: bool) -> ValueRef {
        self.cx.const_null(self.cx.type_ptr())
    }

    fn abort_immediate(&mut self) {
        let fidx = self.cx.module.borrow_mut().intern_extern_func(
            "abort",
            CallCSig { params: vec![], ret: AbiType::Void, fixed_args: None },
        );
        self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![], sret_dst: None, ret_local: None });
        self.terminate(Op::Unreachable);
    }

    fn assume(&mut self, _val: ValueRef) {}
    fn expect(&mut self, cond: ValueRef, _expected: bool) -> ValueRef { cond }

    fn ctpop(&mut self, val: ValueRef) -> ValueRef {
        let ty = self.cx.val_ty(val);
        let bits = self.cx.int_width(ty).unwrap_or(64);
        if bits <= 32 {
            let e = self.val_to_expr_as(val, NjTy::U32);
            let masked = if bits < 32 {
                Expr::binary(BinaryOp::And, e, Expr::Const { ty: NjTy::U32, val: ConstVal::I32(((1u32 << bits) - 1) as i32) }, NjTy::U32)
            } else { e };
            let pop = Expr::unary(UnaryOp::Popcnt, masked, NjTy::U32);
            let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::U32);
            self.new_scalar_val(ty, sc, coerce_njvm_expr(pop, NjTy::U32, sc))
        } else if bits == 64 {
            let e = self.val_to_expr_as(val, NjTy::U64);
            let pop = Expr::unary(UnaryOp::Popcnt, e, NjTy::U64);
            self.new_scalar_val(ty, NjTy::U64, pop)
        } else {
            self.cx.const_uint(ty, 0)
        }
    }

    fn type_checked_load(&mut self, _llvtable: ValueRef, _vtable_byte_offset: u64, _typeid: &[u8]) -> ValueRef {
        self.cx.const_null(self.cx.type_ptr())
    }
    fn va_start(&mut self, _val: ValueRef) {}
    fn retag_mem(&mut self, _place: ValueRef, _info: &RetagInfo<ValueRef>) {}
    fn retag_reg(&mut self, ptr: ValueRef, _info: &RetagInfo<ValueRef>) -> ValueRef { ptr }
}

impl<'a, 'tcx> Builder<'a, 'tcx> {
    fn codegen_intrinsic_call_inner(
        &mut self,
        instance: Instance<'tcx>,
        args: &[OperandRef<'tcx, ValueRef>],
        result_dest: PlaceRef<'tcx, ValueRef>,
        span: Span,
    ) -> Result<(), Instance<'tcx>> {
        let name = self.cx.tcx.item_name(instance.def_id());
        match name {
            sym::black_box => {
                args[0].val.store(self, result_dest);
                Ok(())
            }
            sym::volatile_load | sym::unaligned_volatile_load => {
                let tp_ty = instance.args.type_at(0);
                let ptr = args[0].immediate();
                let load_ty = self.backend_type(self.layout_of(tp_ty));
                let val = self.volatile_load(load_ty, ptr, result_dest.val.align);
                self.store(val, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::volatile_store => {
                let dst = args[0].immediate();
                let val = args[1].immediate();
                self.store(val, dst, result_dest.val.align);
                Ok(())
            }
            sym::prefetch_read_data | sym::prefetch_write_data
            | sym::prefetch_read_instruction | sym::prefetch_write_instruction => Ok(()),
            sym::is_val_statically_known => {
                let val = self.cx.const_bool(false);
                self.store(val, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::select_unpredictable => {
                let res = self.select(args[0].immediate(), args[1].immediate(), args[2].immediate());
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::compare_bytes => {
                let fidx = self.cx.module.borrow_mut().intern_extern_func(
                    "memcmp",
                    CallCSig { params: vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64], ret: AbiType::I32, fixed_args: None },
                );
                let a = self.val_to_expr_as(args[0].immediate(), NjTy::Ptr);
                let b = self.val_to_expr_as(args[1].immediate(), NjTy::Ptr);
                let n = self.val_to_expr_as(args[2].immediate(), NjTy::U64);
                let dst = self.alloc_local(NjTy::I32);
                self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![a, b, n], sret_dst: None, ret_local: Some(dst) });
                let v = self.cx.alloc_val(ValKind::Local { local_idx: dst, nj_ty: NjTy::I32 }, self.cx.type_i32());
                self.store(v, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::ctlz | sym::ctlz_nonzero => {
                let v = args[0].immediate();
                let ty = self.cx.val_ty(v);
                let bits = self.cx.int_width(ty).unwrap_or(64);
                let out_ty = self.backend_type(result_dest.layout);
                let res = if bits <= 32 {
                    let e = self.val_to_expr_as(v, NjTy::U32);
                    let clz32 = Expr::unary(UnaryOp::Clz, e, NjTy::U32);
                    let adj = if bits < 32 {
                        Expr::binary(BinaryOp::Sub, clz32, Expr::Const { ty: NjTy::U32, val: ConstVal::I32((32 - bits) as i32) }, NjTy::U32)
                    } else { clz32 };
                    let sc = self.cx.types.borrow().to_njvm_scalar(out_ty).unwrap_or(NjTy::U32);
                    self.new_scalar_val(out_ty, sc, coerce_njvm_expr(adj, NjTy::U32, sc))
                } else if bits == 64 {
                    let e = self.val_to_expr_as(v, NjTy::U64);
                    let clz64 = Expr::unary(UnaryOp::Clz, e, NjTy::U64);
                    let sc = self.cx.types.borrow().to_njvm_scalar(out_ty).unwrap_or(NjTy::U32);
                    self.new_scalar_val(out_ty, sc, coerce_njvm_expr(clz64, NjTy::U64, sc))
                } else {
                    self.cx.const_uint(out_ty, 0)
                };
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::cttz | sym::cttz_nonzero => {
                let v = args[0].immediate();
                let ty = self.cx.val_ty(v);
                let bits = self.cx.int_width(ty).unwrap_or(64);
                let out_ty = self.backend_type(result_dest.layout);
                let res = if bits <= 32 {
                    let e = self.val_to_expr_as(v, NjTy::U32);
                    let masked = if bits < 32 {
                        Expr::binary(BinaryOp::Or, e, Expr::Const { ty: NjTy::U32, val: ConstVal::I32(1i32 << bits) }, NjTy::U32)
                    } else { e };
                    let ctz32 = Expr::unary(UnaryOp::Ctz, masked, NjTy::U32);
                    let sc = self.cx.types.borrow().to_njvm_scalar(out_ty).unwrap_or(NjTy::U32);
                    self.new_scalar_val(out_ty, sc, coerce_njvm_expr(ctz32, NjTy::U32, sc))
                } else if bits == 64 {
                    let e = self.val_to_expr_as(v, NjTy::U64);
                    let ctz64 = Expr::unary(UnaryOp::Ctz, e, NjTy::U64);
                    let sc = self.cx.types.borrow().to_njvm_scalar(out_ty).unwrap_or(NjTy::U32);
                    self.new_scalar_val(out_ty, sc, coerce_njvm_expr(ctz64, NjTy::U64, sc))
                } else {
                    self.cx.const_uint(out_ty, 0)
                };
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::ctpop => {
                let v = args[0].immediate();
                let res = self.ctpop(v);
                let out_ty = self.backend_type(result_dest.layout);
                let cast = self.intcast(res, out_ty, false);
                self.store(cast, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::rotate_left | sym::rotate_right => {
                let v = args[0].immediate();
                let s = args[1].immediate();
                let ty = self.cx.val_ty(v);
                let bits = self.cx.int_width(ty).unwrap_or(64);
                let res = if bits == 32 || bits == 64 {
                    let sc = if bits == 64 { NjTy::U64 } else { NjTy::U32 };
                    let ve = self.val_to_expr_as(v, sc);
                    let se = self.val_to_expr_as(s, sc);
                    let op = if name == sym::rotate_left { BinaryOp::Rotl } else { BinaryOp::Rotr };
                    self.new_scalar_val(ty, sc, Expr::binary(op, ve, se, sc))
                } else {
                    let mask = self.cx.const_uint(ty, bits - 1);
                    let s_cast = self.intcast(s, ty, false);
                    let sh = self.and(s_cast, mask);
                    let bw = self.cx.const_uint(ty, bits);
                    let diff = self.sub(bw, sh);
                    let inv = self.and(diff, mask);
                    if name == sym::rotate_left {
                        let a = self.shl(v, sh);
                        let b = self.lshr(v, inv);
                        self.or(a, b)
                    } else {
                        let a = self.lshr(v, sh);
                        let b = self.shl(v, inv);
                        self.or(a, b)
                    }
                };
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::bswap => {
                let v = args[0].immediate();
                let ty = self.cx.val_ty(v);
                let bits = self.cx.int_width(ty).unwrap_or(64);
                let res = match bits {
                    8 => v,
                    16 => {
                        let c8 = self.cx.const_uint(ty, 8);
                        let a = self.shl(v, c8);
                        let b = self.lshr(v, c8);
                        self.or(a, b)
                    }
                    32 => {
                        let mut acc = self.cx.const_uint(ty, 0);
                        for i in 0..4u64 {
                            let sh = self.lshr(v, self.cx.const_uint(ty, i * 8));
                            let b = self.and(sh, self.cx.const_uint(ty, 0xff));
                            let p = self.shl(b, self.cx.const_uint(ty, (3 - i) * 8));
                            acc = self.or(acc, p);
                        }
                        acc
                    }
                    64 => {
                        let mut acc = self.cx.const_uint(ty, 0);
                        for i in 0..8u64 {
                            let sh = self.lshr(v, self.cx.const_uint(ty, i * 8));
                            let b = self.and(sh, self.cx.const_uint(ty, 0xff));
                            let p = self.shl(b, self.cx.const_uint(ty, (7 - i) * 8));
                            acc = self.or(acc, p);
                        }
                        acc
                    }
                    _ => v,
                };
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::integer_min | sym::integer_max => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let tp_ty = instance.args.type_at(0);
                let pred = match (name == sym::integer_min, tp_ty.is_signed()) {
                    (true, true) => IntPredicate::IntSLT,
                    (true, false) => IntPredicate::IntULT,
                    (false, true) => IntPredicate::IntSGT,
                    (false, false) => IntPredicate::IntUGT,
                };
                let cmp = self.icmp(pred, a, b);
                let res = self.select(cmp, a, b);
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::saturating_add | sym::saturating_sub => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let tp_ty = instance.args.type_at(0);
                let is_signed = tp_ty.is_signed();
                let ty = self.cx.val_ty(a);
                let bits = self.cx.int_width(ty).unwrap_or(64);
                let oop = if name == sym::saturating_add { OverflowOp::Add } else { OverflowOp::Sub };
                let (res, ov) = self.checked_binop(oop, tp_ty, a, b);
                let sat = if is_signed {
                    let max_val = if bits >= 128 {
                        self.cx.const_u128((1u128 << 127) - 1)
                    } else {
                        self.cx.const_uint(ty, (1u64 << (bits - 1)) - 1)
                    };
                    let min_val = if bits >= 128 {
                        self.cx.const_u128(1u128 << 127)
                    } else {
                        self.cx.const_uint(ty, 1u64 << (bits - 1))
                    };
                    let zero = self.cx.const_uint(ty, 0);
                    let neg_res = self.icmp(IntPredicate::IntSLT, res, zero);
                    // On signed overflow: if wrapped result is negative, true result was > MAX -> clamp MAX; else clamp MIN.
                    self.select(neg_res, max_val, min_val)
                } else if name == sym::saturating_add {
                    if bits >= 128 { self.cx.const_u128(u128::MAX) } else { self.cx.const_uint(ty, u64::MAX >> (64 - bits)) }
                } else {
                    self.cx.const_uint(ty, 0)
                };
                let final_v = self.select(ov, sat, res);
                self.store(final_v, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::raw_eq => {
                let lhs = args[0].immediate();
                let rhs = args[1].immediate();
                let tp_ty = instance.args.type_at(0);
                let sz = self.layout_of(tp_ty).size.bytes();
                let fidx = self.cx.module.borrow_mut().intern_extern_func(
                    "memcmp",
                    CallCSig { params: vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64], ret: AbiType::I32, fixed_args: None },
                );
                let a = self.val_to_expr_as(lhs, NjTy::Ptr);
                let b = self.val_to_expr_as(rhs, NjTy::Ptr);
                let dst = self.alloc_local(NjTy::I32);
                self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![a, b, Expr::Const { ty: NjTy::U64, val: ConstVal::I64(sz as i64) }], sret_dst: None, ret_local: Some(dst) });
                let eq0 = Expr::binary(BinaryOp::Eq, Expr::LocalGet(dst), Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) }, NjTy::I32);
                let v = self.new_scalar_val(self.cx.type_i8(), NjTy::U8, coerce_njvm_expr(eq0, NjTy::I32, NjTy::U8));
                self.store(v, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::typed_swap_nonoverlapping => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let tp_ty = instance.args.type_at(0);
                let layout = self.layout_of(tp_ty);
                if !layout.is_zst() {
                    let tmp = self.alloca(layout.size, layout.align);
                    let sz = self.cx.const_usize(layout.size.bytes());
                    self.memcpy(tmp, layout.align, a, layout.align, sz, rustc_codegen_ssa::MemFlags::empty(), None);
                    self.memcpy(a, layout.align, b, layout.align, sz, rustc_codegen_ssa::MemFlags::empty(), None);
                    self.memcpy(b, layout.align, tmp, layout.align, sz, rustc_codegen_ssa::MemFlags::empty(), None);
                }
                Ok(())
            }
            sym::bitreverse => {
                let v = args[0].immediate();
                let ty = self.cx.val_ty(v);
                let bits = self.cx.int_width(ty).unwrap_or(64);
                let mut acc = self.cx.const_uint(ty, 0);
                let one = self.cx.const_uint(ty, 1);
                for i in 0..bits {
                    let sh = self.lshr(v, self.cx.const_uint(ty, i));
                    let bit = self.and(sh, one);
                    let placed = self.shl(bit, self.cx.const_uint(ty, bits - 1 - i));
                    acc = self.or(acc, placed);
                }
                self.store(acc, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::sqrt | sym::floor | sym::ceil | sym::trunc | sym::round_ties_even => {
                let v = args[0].immediate();
                let ty = self.cx.val_ty(v);
                let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
                let uop = match name {
                    sym::sqrt => UnaryOp::Sqrt,
                    sym::floor => UnaryOp::Floor,
                    sym::ceil => UnaryOp::Ceil,
                    sym::trunc => UnaryOp::Trunc,
                    _ => UnaryOp::Nearest,
                };
                let e = self.val_to_expr_as(v, sc);
                let res = self.new_scalar_val(ty, sc, Expr::unary(uop, e, sc));
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::sin | sym::cos | sym::exp | sym::exp2 | sym::log | sym::log10 | sym::log2 | sym::round => {
                let v = args[0].immediate();
                let ty = self.cx.val_ty(v);
                let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
                let is_f32 = sc == NjTy::F32;
                let cfn = match (name, is_f32) {
                    (sym::sin, true) => "sinf", (sym::sin, false) => "sin",
                    (sym::cos, true) => "cosf", (sym::cos, false) => "cos",
                    (sym::exp, true) => "expf", (sym::exp, false) => "exp",
                    (sym::exp2, true) => "exp2f", (sym::exp2, false) => "exp2",
                    (sym::log, true) => "logf", (sym::log, false) => "log",
                    (sym::log10, true) => "log10f", (sym::log10, false) => "log10",
                    (sym::log2, true) => "log2f", (sym::log2, false) => "log2",
                    (_, true) => "roundf", (_, false) => "round",
                };
                let abi = if is_f32 { AbiType::F32 } else { AbiType::F64 };
                let fidx = self.cx.module.borrow_mut().intern_extern_func(cfn, CallCSig { params: vec![abi], ret: abi, fixed_args: None });
                let e = self.val_to_expr_as(v, sc);
                let dst = self.alloc_local(sc);
                self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![e], sret_dst: None, ret_local: Some(dst) });
                let res = self.cx.alloc_val(ValKind::Local { local_idx: dst, nj_ty: sc }, ty);
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::copysignf32 | sym::copysignf64 | sym::minimumf32 | sym::minimumf64 | sym::maximumf32 | sym::maximumf64
            | sym::minimum_number_nsz_f32 | sym::minimum_number_nsz_f64 | sym::maximum_number_nsz_f32 | sym::maximum_number_nsz_f64 => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let ty = self.cx.val_ty(a);
                let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
                let bop = if matches!(name, sym::copysignf32 | sym::copysignf64) { BinaryOp::Copysign }
                    else if matches!(name, sym::minimumf32 | sym::minimumf64 | sym::minimum_number_nsz_f32 | sym::minimum_number_nsz_f64) { BinaryOp::Min }
                    else { BinaryOp::Max };
                let ae = self.val_to_expr_as(a, sc);
                let be = self.val_to_expr_as(b, sc);
                let res = self.new_scalar_val(ty, sc, Expr::binary(bop, ae, be, sc));
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::fabs => {
                let v = args[0].immediate();
                let ty = self.cx.val_ty(v);
                let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
                let e = self.val_to_expr_as(v, sc);
                let res = self.new_scalar_val(ty, sc, Expr::unary(UnaryOp::Abs, e, sc));
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::catch_unwind => {
                let try_fn = args[0].immediate();
                let data = args[1].immediate();
                let catch_fn = args[2].immediate();
                let try_sig = self.cx.type_func(&[self.cx.type_ptr()], self.cx.intern_type(crate::types::NjTypeKind::Void));
                let out_ty = self.backend_type(result_dest.layout);
                if self.cx.tcx.sess.panic_strategy() == rustc_target::spec::PanicStrategy::Abort {
                    self.call(try_sig, None, None, try_fn, ReturnSlot::Direct, &[data], None, None);
                    let zero = self.cx.const_uint(out_ty, 0);
                    self.store(zero, result_dest.val.llval, result_dest.val.align);
                    return Ok(());
                }
                let catch_sig = self.cx.type_func(
                    &[self.cx.type_ptr(), self.cx.type_ptr()],
                    self.cx.intern_type(crate::types::NjTypeKind::Void),
                );
                let head_gid = self.cx.module.borrow_mut().intern_extern_global(crate::unwind::TLS_HEAD_SYM, true, 8);
                let exc_gid = self.cx.module.borrow_mut().intern_extern_global(crate::unwind::TLS_EXC_SYM, true, 8);
                let (_, frame_off) = self.alloc_frame_slot(crate::unwind::UNWIND_FRAME_SIZE, crate::unwind::UNWIND_FRAME_ALIGN);
                let frame_ptr = self.frame_ptr_expr(frame_off);
                let prev_l = self.alloc_local(NjTy::Ptr);
                let sj_l = self.alloc_local(NjTy::I32);

                let catch_bb = self.append_sibling_block("catch_unwind_catch");
                let done_bb = self.append_sibling_block("catch_unwind_done");

                // prev = *TLS_HEAD; frame->prev = prev; *TLS_HEAD = &frame;
                self.emit(Op::LocalSet {
                    idx: prev_l,
                    val: Expr::Load {
                        ty: MemType::Ptr,
                        ptr: Box::new(Expr::ExternGlobalAddr(head_gid)),
                        offset: 0,
                        align: 8,
                    },
                });
                self.emit(Op::Store {
                    ty: MemType::Ptr,
                    ptr: frame_ptr.clone(),
                    val: Expr::LocalGet(prev_l),
                    offset: 0,
                    align: 8,
                });
                self.emit(Op::Store {
                    ty: MemType::Ptr,
                    ptr: Expr::ExternGlobalAddr(head_gid),
                    val: frame_ptr.clone(),
                    offset: 0,
                    align: 8,
                });
                let jmpbuf_ptr = Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(frame_ptr),
                    rhs: Box::new(Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(crate::unwind::UNWIND_FRAME_JMPBUF_OFF as i64) }),
                    ty: NjTy::Ptr,
                };
                self.emit(Op::Setjmp { buf: jmpbuf_ptr, dest: sj_l });
                self.emit(Op::JmpIf { cond: Expr::LocalGet(sj_l), target: catch_bb.0 });

                // Try path: call try_fn(data), pop frame, store 0 (no panic), goto done_bb
                self.call(try_sig, None, None, try_fn, ReturnSlot::Direct, &[data], None, None);
                self.emit(Op::Store {
                    ty: MemType::Ptr,
                    ptr: Expr::ExternGlobalAddr(head_gid),
                    val: Expr::LocalGet(prev_l),
                    offset: 0,
                    align: 8,
                });
                let zero = self.cx.const_uint(out_ty, 0);
                self.store(zero, result_dest.val.llval, result_dest.val.align);
                self.br(done_bb);

                // Catch path: load exc from *TLS_EXC, call catch_fn(data, exc), store 1 (panicked), goto done_bb
                self.switch_to_block(catch_bb);
                let exc_e = Expr::Load {
                    ty: MemType::Ptr,
                    ptr: Box::new(Expr::ExternGlobalAddr(exc_gid)),
                    offset: 0,
                    align: 8,
                };
                let exc_v = self.new_scalar_val(self.cx.type_ptr(), NjTy::Ptr, exc_e);
                self.call(catch_sig, None, None, catch_fn, ReturnSlot::Direct, &[data, exc_v], None, None);
                let one = self.cx.const_uint(out_ty, 1);
                self.store(one, result_dest.val.llval, result_dest.val.align);
                self.br(done_bb);

                self.switch_to_block(done_bb);
                Ok(())
            }
            sym::simd_splat => {
                let elem = args[0].immediate();
                let (elem_ty, count) = self.cx.vector_element_type_and_length(self.backend_type(result_dest.layout)).unwrap_or((self.cx.val_ty(elem), 1));
                let res_ty = self.backend_type(result_dest.layout);
                if let Some(shape) = simd_shape(self, elem_ty, count) {
                    let lane_nj = lane_scalar_njvm(shape);
                    let e = self.val_to_expr_as(elem, lane_nj);
                    let v = self.new_scalar_val(res_ty, NjTy::V128, Expr::SimdSplat { shape, val: Box::new(e) });
                    self.store(v, result_dest.val.llval, result_dest.val.align);
                } else {
                    let v = self.vector_splat(count, elem);
                    self.store(v, result_dest.val.llval, result_dest.val.align);
                }
                Ok(())
            }
            sym::simd_bitmask => {
                let vec = args[0].immediate();
                let vty = self.cx.val_ty(vec);
                let out_ty = self.backend_type(result_dest.layout);
                let (elem_ty, count) = self.cx.vector_element_type_and_length(vty).unwrap_or((self.cx.type_i8(), 16));
                if let Some(shape) = simd_shape(self, elem_ty, count).filter(|s| s.is_int()) {
                    let ve = self.val_to_expr_as(vec, NjTy::V128);
                    let bm = Expr::SimdUnary { op: SimdUnaryOp::Bitmask(shape), val: Box::new(ve) };
                    let out_sc = self.cx.types.borrow().to_njvm_scalar(out_ty).unwrap_or(NjTy::U32);
                    let res = self.new_scalar_val(out_ty, out_sc, coerce_njvm_expr(bm, NjTy::I32, out_sc));
                    self.store(res, result_dest.val.llval, result_dest.val.align);
                } else {
                    let mut mask = self.cx.const_uint(out_ty, 0);
                    let ebits = self.cx.int_width(elem_ty).unwrap_or(8);
                    let msb_shift = self.cx.const_uint(elem_ty, ebits - 1);
                    let one = self.cx.const_uint(out_ty, 1);
                    for i in 0..count {
                        let lane = self.extract_element(vec, self.cx.const_usize(i));
                        let bit = self.lshr(lane, msb_shift);
                        let bit_c = self.intcast(bit, out_ty, false);
                        let bit_out = self.and(bit_c, one);
                        let shifted = self.shl(bit_out, self.cx.const_uint(out_ty, i));
                        mask = self.or(mask, shifted);
                    }
                    self.store(mask, result_dest.val.llval, result_dest.val.align);
                }
                Ok(())
            }
            sym::simd_eq | sym::simd_ne | sym::simd_lt | sym::simd_le | sym::simd_gt | sym::simd_ge => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let vty = self.cx.val_ty(a);
                let res_ty = self.backend_type(result_dest.layout);
                let (elem_ty, count) = self.cx.vector_element_type_and_length(vty).unwrap_or((self.cx.type_i8(), 16));
                let is_signed = matches!(self.cx.types.borrow().get(elem_ty), crate::types::NjTypeKind::Int { signed: true, .. });
                if let Some(shape) = simd_shape(self, elem_ty, count) {
                    let bop_opt = match (name, shape, shape.is_float(), is_signed) {
                        (sym::simd_eq, _, _, _) => Some(SimdBinaryOp::Eq(shape)),
                        (sym::simd_ne, _, _, _) => Some(SimdBinaryOp::Ne(shape)),
                        (sym::simd_lt, _, true, _) => Some(SimdBinaryOp::LtF(shape)),
                        (sym::simd_lt, _, false, true) => Some(SimdBinaryOp::LtS(shape)),
                        (sym::simd_lt, s, false, false) if s != SimdLaneShape::I64x2 => Some(SimdBinaryOp::LtU(shape)),
                        (sym::simd_le, _, true, _) => Some(SimdBinaryOp::LeF(shape)),
                        (sym::simd_le, _, false, true) => Some(SimdBinaryOp::LeS(shape)),
                        (sym::simd_le, s, false, false) if s != SimdLaneShape::I64x2 => Some(SimdBinaryOp::LeU(shape)),
                        (sym::simd_gt, _, true, _) => Some(SimdBinaryOp::GtF(shape)),
                        (sym::simd_gt, _, false, true) => Some(SimdBinaryOp::GtS(shape)),
                        (sym::simd_gt, s, false, false) if s != SimdLaneShape::I64x2 => Some(SimdBinaryOp::GtU(shape)),
                        (sym::simd_ge, _, true, _) => Some(SimdBinaryOp::GeF(shape)),
                        (sym::simd_ge, _, false, true) => Some(SimdBinaryOp::GeS(shape)),
                        (sym::simd_ge, s, false, false) if s != SimdLaneShape::I64x2 => Some(SimdBinaryOp::GeU(shape)),
                        _ => None,
                    };
                    if let Some(bop) = bop_opt {
                        let ae = self.val_to_expr_as(a, NjTy::V128);
                        let be = self.val_to_expr_as(b, NjTy::V128);
                        let res = self.new_scalar_val(res_ty, NjTy::V128, Expr::SimdBinary { op: bop, lhs: Box::new(ae), rhs: Box::new(be) });
                        self.store(res, result_dest.val.llval, result_dest.val.align);
                        return Ok(());
                    }
                }
                let pred = match (name, is_signed) {
                    (sym::simd_eq, _) => IntPredicate::IntEQ,
                    (sym::simd_ne, _) => IntPredicate::IntNE,
                    (sym::simd_lt, true) => IntPredicate::IntSLT,
                    (sym::simd_lt, false) => IntPredicate::IntULT,
                    (sym::simd_le, true) => IntPredicate::IntSLE,
                    (sym::simd_le, false) => IntPredicate::IntULE,
                    (sym::simd_gt, true) => IntPredicate::IntSGT,
                    (sym::simd_gt, false) => IntPredicate::IntUGT,
                    (_, true) => IntPredicate::IntSGE,
                    (_, false) => IntPredicate::IntUGE,
                };
                let (out_elem, _) = self.cx.vector_element_type_and_length(res_ty).unwrap_or((elem_ty, count));
                let esz = self.cx.types.borrow().size_bytes(out_elem);
                let zero = self.cx.const_uint(out_elem, 0);
                let all1 = self.cx.const_int(out_elem, -1);
                for i in 0..count {
                    let la = self.extract_element(a, self.cx.const_usize(i));
                    let lb = self.extract_element(b, self.cx.const_usize(i));
                    let c = self.icmp(pred, la, lb);
                    let mv = self.select(c, all1, zero);
                    let dst_p = self.gep(Size::from_bytes(esz), result_dest.val.llval, self.cx.const_usize(i));
                    self.store(mv, dst_p, result_dest.val.align);
                }
                Ok(())
            }
            sym::simd_and | sym::simd_or | sym::simd_xor | sym::simd_add | sym::simd_sub | sym::simd_mul => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let vty = self.cx.val_ty(a);
                let (elem_ty, count) = self.cx.vector_element_type_and_length(vty).unwrap_or((self.cx.type_i8(), 16));
                if let Some(shape) = simd_shape(self, elem_ty, count) {
                    let sop = match name {
                        sym::simd_and => Some(SimdBinaryOp::V128And),
                        sym::simd_or => Some(SimdBinaryOp::V128Or),
                        sym::simd_xor => Some(SimdBinaryOp::V128Xor),
                        sym::simd_add => Some(SimdBinaryOp::Add(shape)),
                        sym::simd_sub => Some(SimdBinaryOp::Sub(shape)),
                        sym::simd_mul if shape != SimdLaneShape::I8x16 => Some(SimdBinaryOp::Mul(shape)),
                        _ => None,
                    };
                    if let Some(op) = sop {
                        let ae = self.val_to_expr_as(a, NjTy::V128);
                        let be = self.val_to_expr_as(b, NjTy::V128);
                        let res = self.new_scalar_val(vty, NjTy::V128, Expr::SimdBinary { op, lhs: Box::new(ae), rhs: Box::new(be) });
                        self.store(res, result_dest.val.llval, result_dest.val.align);
                        return Ok(());
                    }
                }
                let esz = self.cx.types.borrow().size_bytes(elem_ty);
                for i in 0..count {
                    let la = self.extract_element(a, self.cx.const_usize(i));
                    let lb = self.extract_element(b, self.cx.const_usize(i));
                    let rv = match name {
                        sym::simd_and => self.and(la, lb),
                        sym::simd_or => self.or(la, lb),
                        sym::simd_xor => self.xor(la, lb),
                        sym::simd_add => self.add(la, lb),
                        sym::simd_sub => self.sub(la, lb),
                        _ => self.mul(la, lb),
                    };
                    let dst_p = self.gep(Size::from_bytes(esz), result_dest.val.llval, self.cx.const_usize(i));
                    self.store(rv, dst_p, result_dest.val.align);
                }
                Ok(())
            }
            sym::simd_select => {
                let mask = args[0].immediate();
                let a = args[1].immediate();
                let b = args[2].immediate();
                let vty = self.cx.val_ty(a);
                let (elem_ty, count) = self.cx.vector_element_type_and_length(vty).unwrap_or((self.cx.type_i8(), 16));
                if simd_shape(self, elem_ty, count).is_some() {
                    let ae = self.val_to_expr_as(a, NjTy::V128);
                    let be = self.val_to_expr_as(b, NjTy::V128);
                    let me = self.val_to_expr_as(mask, NjTy::V128);
                    let res = self.new_scalar_val(vty, NjTy::V128, Expr::SimdTernary { op: SimdTernaryOp::V128Bitselect, a: Box::new(ae), b: Box::new(be), c: Box::new(me) });
                    self.store(res, result_dest.val.llval, result_dest.val.align);
                    return Ok(());
                }
                let esz = self.cx.types.borrow().size_bytes(elem_ty);
                let zero = self.cx.const_uint(elem_ty, 0);
                for i in 0..count {
                    let lm = self.extract_element(mask, self.cx.const_usize(i));
                    let la = self.extract_element(a, self.cx.const_usize(i));
                    let lb = self.extract_element(b, self.cx.const_usize(i));
                    let c = self.icmp(IntPredicate::IntNE, lm, zero);
                    let rv = self.select(c, la, lb);
                    let dst_p = self.gep(Size::from_bytes(esz), result_dest.val.llval, self.cx.const_usize(i));
                    self.store(rv, dst_p, result_dest.val.align);
                }
                Ok(())
            }
            sym::simd_extract => {
                let v = args[0].immediate();
                let idx = args[1].immediate();
                let r = self.extract_element(v, idx);
                self.store(r, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::simd_insert => {
                let v = args[0].immediate();
                let idx = args[1].immediate();
                let elt = args[2].immediate();
                let vty = self.cx.val_ty(v);
                let (elem_ty, _) = self.cx.vector_element_type_and_length(vty).unwrap_or((self.cx.val_ty(elt), 1));
                let esz = self.cx.types.borrow().size_bytes(elem_ty);
                self.store(v, result_dest.val.llval, result_dest.val.align);
                let dst_p = self.gep(Size::from_bytes(esz), result_dest.val.llval, idx);
                self.store(elt, dst_p, result_dest.val.align);
                Ok(())
            }
            sym::simd_reduce_any | sym::simd_reduce_all | sym::simd_reduce_or | sym::simd_reduce_and => {
                let v = args[0].immediate();
                let vty = self.cx.val_ty(v);
                let out_ty = self.backend_type(result_dest.layout);
                let (elem_ty, count) = self.cx.vector_element_type_and_length(vty).unwrap_or((self.cx.type_i8(), 16));
                let mut acc = self.extract_element(v, self.cx.const_usize(0));
                for i in 1..count {
                    let lane = self.extract_element(v, self.cx.const_usize(i));
                    acc = match name {
                        sym::simd_reduce_any | sym::simd_reduce_or => self.or(acc, lane),
                        _ => self.and(acc, lane),
                    };
                }
                let res = if matches!(name, sym::simd_reduce_any | sym::simd_reduce_all) {
                    let zero = self.cx.const_uint(elem_ty, 0);
                    let c = self.icmp(IntPredicate::IntNE, acc, zero);
                    self.intcast(c, out_ty, false)
                } else {
                    self.intcast(acc, out_ty, false)
                };
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::simd_shl | sym::simd_shr => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let vty = self.cx.val_ty(a);
                let (elem_ty, count) = self.cx.vector_element_type_and_length(vty).unwrap_or((self.cx.type_i8(), 16));
                let esz = self.cx.types.borrow().size_bytes(elem_ty);
                let signed = matches!(self.cx.types.borrow().get(elem_ty), crate::types::NjTypeKind::Int { signed: true, .. });
                for i in 0..count {
                    let la = self.extract_element(a, self.cx.const_usize(i));
                    let lb = self.extract_element(b, self.cx.const_usize(i));
                    let rv = if name == sym::simd_shl {
                        self.shl(la, lb)
                    } else if signed {
                        self.ashr(la, lb)
                    } else {
                        self.lshr(la, lb)
                    };
                    let dst_p = self.gep(Size::from_bytes(esz), result_dest.val.llval, self.cx.const_usize(i));
                    self.store(rv, dst_p, result_dest.val.align);
                }
                Ok(())
            }
            sym::simd_shuffle | sym::simd_shuffle_const_generic => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let src_ty = self.cx.val_ty(a);
                let dst_ty = self.backend_type(result_dest.layout);
                let (elem_ty, src_len) = self.cx.vector_element_type_and_length(src_ty).unwrap_or((self.cx.type_i8(), 1));
                let (_, dst_len) = self.cx.vector_element_type_and_length(dst_ty).unwrap_or((elem_ty, 1));
                let esz = self.cx.types.borrow().size_bytes(elem_ty);
                // Extract shuffle indices from const generic or 3rd arg
                let indices: Vec<u32> = if args.len() >= 3 {
                    let idx_v = args[2].immediate();
                    match self.cx.values.borrow().get(idx_v).kind.clone() {
                        ValKind::ConstAggregate(elts) => elts.iter().map(|&e| self.cx.values.borrow().as_u64(e).unwrap_or(0) as u32).collect(),
                        _ => (0..dst_len as u32).collect(),
                    }
                } else {
                    (0..dst_len as u32).collect()
                };
                for i in 0..dst_len {
                    let idx = *indices.get(i as usize).unwrap_or(&0) as u64;
                    let lane = if idx < src_len {
                        self.extract_element(a, self.cx.const_usize(idx))
                    } else {
                        self.extract_element(b, self.cx.const_usize(idx - src_len))
                    };
                    let dst_p = self.gep(Size::from_bytes(esz), result_dest.val.llval, self.cx.const_usize(i));
                    self.store(lane, dst_p, result_dest.val.align);
                }
                Ok(())
            }
            sym::unchecked_funnel_shl | sym::unchecked_funnel_shr => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let shift = args[2].immediate();
                let ty = self.cx.val_ty(a);
                let bits = self.cx.int_width(ty).unwrap_or(64);
                let mask = self.cx.const_uint(ty, bits - 1);
                let sh_c = self.intcast(shift, ty, false);
                let sh = self.and(sh_c, mask);
                let bw = self.cx.const_uint(ty, bits);
                let zero = self.cx.const_uint(ty, 0);
                let is_zero = self.icmp(IntPredicate::IntEQ, sh, zero);
                let inv = self.sub(bw, sh);
                let res = if name == sym::unchecked_funnel_shl {
                    let hi = self.shl(a, sh);
                    let lo = self.lshr(b, inv);
                    let comb = self.or(hi, lo);
                    self.select(is_zero, a, comb)
                } else {
                    let lo = self.lshr(b, sh);
                    let hi = self.shl(a, inv);
                    let comb = self.or(lo, hi);
                    self.select(is_zero, b, comb)
                };
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::carrying_mul_add => {
                // a * b + carry + addend -> (lo, hi)
                let a = args[0].immediate();
                let b = args[1].immediate();
                let c = args[2].immediate();
                let d = args[3].immediate();
                let tp_ty = instance.args.type_at(0);
                let ty = self.cx.val_ty(a);
                let bits = self.cx.int_width(ty).unwrap_or(64);
                let is_signed = tp_ty.is_signed();
                let wide_ty = self.cx.type_i128();
                let wa = self.intcast(a, wide_ty, is_signed);
                let wb = self.intcast(b, wide_ty, is_signed);
                let wc = self.intcast(c, wide_ty, is_signed);
                let wd = self.intcast(d, wide_ty, is_signed);
                let p = self.mul(wa, wb);
                let p1 = self.add(p, wc);
                let sum = self.add(p1, wd);
                let lo = self.intcast(sum, ty, false);
                let hi_shift = self.cx.const_u128(bits as u128);
                let hi_wide = if is_signed { self.ashr(sum, hi_shift) } else { self.lshr(sum, hi_shift) };
                let hi = self.intcast(hi_wide, ty, false);
                self.store(lo, result_dest.val.llval, result_dest.val.align);
                let hi_ptr = self.gep(Size::from_bytes(bits / 8), result_dest.val.llval, self.cx.const_usize(1));
                self.store(hi, hi_ptr, result_dest.val.align);
                Ok(())
            }
            sym::fma | sym::fmuladd => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let c = args[2].immediate();
                let p = self.fmul(a, b);
                let r = self.fadd(p, c);
                self.store(r, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::powf | sym::powi => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let ty = self.cx.val_ty(a);
                let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
                let is_f32 = sc == NjTy::F32;
                let abi = if is_f32 { AbiType::F32 } else { AbiType::F64 };
                let cfn = if is_f32 { "powf" } else { "pow" };
                let fidx = self.cx.module.borrow_mut().intern_extern_func(cfn, CallCSig { params: vec![abi, abi], ret: abi, fixed_args: None });
                let ae = self.val_to_expr_as(a, sc);
                let be = if name == sym::powi {
                    let b_fp = self.sitofp(b, ty);
                    self.val_to_expr_as(b_fp, sc)
                } else {
                    self.val_to_expr_as(b, sc)
                };
                let dst = self.alloc_local(sc);
                self.emit(Op::CallC { func_idx: fidx, sig_override: None, args: vec![ae, be], sret_dst: None, ret_local: Some(dst) });
                let res = self.cx.alloc_val(ValKind::Local { local_idx: dst, nj_ty: sc }, ty);
                self.store(res, result_dest.val.llval, result_dest.val.align);
                Ok(())
            }
            sym::simd_cast | sym::simd_as => {
                let v = args[0].immediate();
                let src_ty = self.cx.val_ty(v);
                let dst_ty = self.backend_type(result_dest.layout);
                let (src_e, count) = self.cx.vector_element_type_and_length(src_ty).unwrap_or((self.cx.type_i8(), 1));
                let (dst_e, _) = self.cx.vector_element_type_and_length(dst_ty).unwrap_or((src_e, count));
                let esz = self.cx.types.borrow().size_bytes(dst_e);
                let signed = matches!(self.cx.types.borrow().get(src_e), crate::types::NjTypeKind::Int { signed: true, .. });
                for i in 0..count {
                    let lane = self.extract_element(v, self.cx.const_usize(i));
                    let c = self.intcast(lane, dst_e, signed);
                    let dst_p = self.gep(Size::from_bytes(esz), result_dest.val.llval, self.cx.const_usize(i));
                    self.store(c, dst_p, result_dest.val.align);
                }
                Ok(())
            }
            _ if name.as_str() == "simd_saturating_add" || name.as_str() == "simd_saturating_sub" => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let vty = self.cx.val_ty(a);
                let (elem_ty, count) = self.cx.vector_element_type_and_length(vty).unwrap_or((self.cx.type_i8(), 16));
                let is_signed = matches!(self.cx.types.borrow().get(elem_ty), crate::types::NjTypeKind::Int { signed: true, .. });
                let is_add = name.as_str() == "simd_saturating_add";
                let esz = self.cx.types.borrow().size_bytes(elem_ty);
                let ebits = self.cx.int_width(elem_ty).unwrap_or(8);
                for i in 0..count {
                    let la = self.extract_element(a, self.cx.const_usize(i));
                    let lb = self.extract_element(b, self.cx.const_usize(i));
                    let rv = if is_add {
                        let sum = self.add(la, lb);
                        if !is_signed {
                            let ov = self.icmp(IntPredicate::IntULT, sum, la);
                            let max_v = self.cx.const_uint(elem_ty, u64::MAX >> (64 - ebits));
                            self.select(ov, max_v, sum)
                        } else {
                            sum
                        }
                    } else {
                        let diff = self.sub(la, lb);
                        if !is_signed {
                            let ov = self.icmp(IntPredicate::IntULT, la, lb);
                            let zero = self.cx.const_uint(elem_ty, 0);
                            self.select(ov, zero, diff)
                        } else {
                            diff
                        }
                    };
                    let dst_p = self.gep(Size::from_bytes(esz), result_dest.val.llval, self.cx.const_usize(i));
                    self.store(rv, dst_p, result_dest.val.align);
                }
                Ok(())
            }
            _ if name.as_str().starts_with("simd_") => {
                let sz = result_dest.layout.size.bytes();
                let d = self.val_to_expr_as(result_dest.val.llval, NjTy::Ptr);
                self.emit_zero_bytes(d, sz);
                Ok(())
            }
            _ => {
                match name.as_str() {
                    "sqrtf32" | "sqrtf64" | "floorf32" | "floorf64" | "ceilf32" | "ceilf64" | "truncf32" | "truncf64" => {
                        let v = args[0].immediate();
                        let ty = self.cx.val_ty(v);
                        let sc = self.cx.types.borrow().to_njvm_scalar(ty).unwrap_or(NjTy::F64);
                        let uop = if name.as_str().starts_with("sqrt") { UnaryOp::Sqrt }
                            else if name.as_str().starts_with("floor") { UnaryOp::Floor }
                            else if name.as_str().starts_with("ceil") { UnaryOp::Ceil }
                            else { UnaryOp::Trunc };
                        let e = self.val_to_expr_as(v, sc);
                        let res = self.new_scalar_val(ty, sc, Expr::unary(uop, e, sc));
                        self.store(res, result_dest.val.llval, result_dest.val.align);
                        Ok(())
                    }
                    _ => {
                        let _ = span;
                        Err(instance)
                    }
                }
            }
        }
    }
}

impl<'a, 'tcx> CoverageInfoBuilderMethods<'tcx> for Builder<'a, 'tcx> {
    fn add_coverage(&mut self, _instance: Instance<'tcx>, _kind: &mir::coverage::CoverageKind) {}
}

impl<'a, 'tcx> DebugInfoBuilderMethods<'tcx> for Builder<'a, 'tcx> {
    fn dbg_scope_fn(&mut self, _instance: Instance<'tcx>, _fn_abi: &FnAbi<'tcx, ty::Ty<'tcx>>, _maybe_definition_llfn: Option<ValueRef>) -> DebugScope { DebugScope }
    fn dbg_create_lexical_block(&mut self, _pos: BytePos, _parent_scope: DebugScope) -> DebugScope { DebugScope }
    fn dbg_location_clone_with_discriminator(&mut self, loc: DebugLoc, _disc: u32) -> Option<DebugLoc> { Some(loc) }
    fn dbg_loc(&mut self, _scope: DebugScope, _inlined_at: Option<DebugLoc>, _span: Span) -> DebugLoc { DebugLoc }
    fn extend_scope_to_file(&mut self, _scope_metadata: DebugScope, _file: &SourceFile) -> DebugScope { DebugScope }
    fn create_dbg_var(&mut self, _variable_name: Symbol, _variable_type: ty::Ty<'tcx>, _scope_metadata: DebugScope, _variable_kind: rustc_codegen_ssa::mir::debuginfo::VariableKind, _span: Span) -> DebugVar { DebugVar }
    fn dbg_var_addr(&mut self, _dbg_var: DebugVar, _dbg_loc: DebugLoc, _variable_alloca: ValueRef, _direct_offset: Size, _indirect_offsets: &[Size], _fragment: &Option<std::ops::Range<Size>>) {}
    fn dbg_var_value(&mut self, _dbg_var: DebugVar, _dbg_loc: DebugLoc, _value: ValueRef, _direct_offset: Size, _indirect_offsets: &[Size], _fragment: &Option<std::ops::Range<Size>>) {}
    fn set_dbg_loc(&mut self, _dbg_loc: DebugLoc) {}
    fn clear_dbg_loc(&mut self) {}
    fn insert_reference_to_gdb_debug_scripts_section_global(&mut self) {}
    fn set_var_name(&mut self, _value: ValueRef, _name: &str) {}
}

impl<'a, 'tcx> AsmBuilderMethods<'tcx> for Builder<'a, 'tcx> {
    fn codegen_inline_asm(
        &mut self,
        template: &[rustc_ast::InlineAsmTemplatePiece],
        operands: &[InlineAsmOperandRef<'tcx, Self>],
        options: rustc_ast::InlineAsmOptions,
        _line_spans: &[Span],
        _instance: Instance<'_>,
        dest: Option<BasicBlockId>,
        _catch_funclet: Option<(BasicBlockId, Option<&crate::context::NjFunclet>)>,
    ) {
        // Reconstruct trimmed assembly template text (keeping .nir 100% portable: no raw machine asm in IR)
        let mut text = String::new();
        for piece in template {
            if let rustc_ast::InlineAsmTemplatePiece::String(s) = piece {
                text.push_str(s);
            }
        }
        let tokens: Vec<String> = text
            .split(|c: char| c == ';' || c == '\n')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();

        let is_syscall = tokens.first().is_some_and(|t| t == "syscall" || t == "svc #0" || t == "svc 0");
        if is_syscall {
            // Map explicit register operands into (nr=0, a0..a5=1..6) using exact typed register enum
            let reg_slot = |r: rustc_target::asm::InlineAsmRegOrRegClass| -> Option<usize> {
                use rustc_target::asm::{AArch64InlineAsmReg as A64, InlineAsmReg as Reg, InlineAsmRegOrRegClass as RC, X86InlineAsmReg as X86};
                match r {
                    RC::Reg(Reg::X86(X86::ax)) | RC::Reg(Reg::AArch64(A64::x8)) => Some(0),
                    RC::Reg(Reg::X86(X86::di)) | RC::Reg(Reg::AArch64(A64::x0)) => Some(1),
                    RC::Reg(Reg::X86(X86::si)) | RC::Reg(Reg::AArch64(A64::x1)) => Some(2),
                    RC::Reg(Reg::X86(X86::dx)) | RC::Reg(Reg::AArch64(A64::x2)) => Some(3),
                    RC::Reg(Reg::X86(X86::r10)) | RC::Reg(Reg::AArch64(A64::x3)) => Some(4),
                    RC::Reg(Reg::X86(X86::r8)) | RC::Reg(Reg::AArch64(A64::x4)) => Some(5),
                    RC::Reg(Reg::X86(X86::r9)) | RC::Reg(Reg::AArch64(A64::x5)) => Some(6),
                    _ => None,
                }
            };
            let is_ret_reg = |r: rustc_target::asm::InlineAsmRegOrRegClass| -> bool {
                use rustc_target::asm::{AArch64InlineAsmReg as A64, InlineAsmReg as Reg, InlineAsmRegOrRegClass as RC, X86InlineAsmReg as X86};
                matches!(r, RC::Reg(Reg::X86(X86::ax)) | RC::Reg(Reg::AArch64(A64::x0)))
            };

            let mut in_slots: [Option<Expr>; 7] = [None, None, None, None, None, None, None];
            let mut out_place: Option<PlaceRef<'tcx, ValueRef>> = None;

            for op in operands {
                match op {
                    InlineAsmOperandRef::In { reg, value } => {
                        if let Some(slot) = reg_slot(*reg) {
                            in_slots[slot] = Some(self.val_to_expr_as(value.immediate(), NjTy::I64));
                        }
                    }
                    InlineAsmOperandRef::InOut { reg, in_value, out_place: op_out, .. } => {
                        if let Some(slot) = reg_slot(*reg) {
                            in_slots[slot] = Some(self.val_to_expr_as(in_value.immediate(), NjTy::I64));
                        }
                        if op_out.is_some() && is_ret_reg(*reg) {
                            out_place = *op_out;
                        }
                    }
                    InlineAsmOperandRef::Out { reg, place, .. } => {
                        if place.is_some() && is_ret_reg(*reg) {
                            out_place = *place;
                        }
                    }
                    _ => {}
                }
            }

            let nr_expr = in_slots[0]
                .take()
                .unwrap_or(Expr::Const { ty: NjTy::I64, val: ConstVal::I64(0) });
            let mut max_arg = 0usize;
            for i in 1..7 {
                if in_slots[i].is_some() {
                    max_arg = i;
                }
            }
            let mut sc_args = Vec::with_capacity(max_arg);
            for i in 1..=max_arg {
                sc_args.push(
                    in_slots[i]
                        .take()
                        .unwrap_or(Expr::Const { ty: NjTy::I64, val: ConstVal::I64(0) }),
                );
            }

            let ret_l = out_place.map(|_| self.alloc_local(NjTy::I64));
            self.emit(Op::Syscall {
                nr: nr_expr,
                args: sc_args,
                dest: ret_l,
            });
            if let (Some(place), Some(rl)) = (out_place, ret_l) {
                let dst_ty = self.backend_type(place.layout);
                let dst_sc = self.cx.types.borrow().to_njvm_scalar(dst_ty).unwrap_or(NjTy::I64);
                let v = self.new_scalar_val(dst_ty, dst_sc, coerce_njvm_expr(Expr::LocalGet(rl), NjTy::I64, dst_sc));
                self.store(v, place.val.llval, place.val.align);
            }
            if options.contains(rustc_ast::InlineAsmOptions::NORETURN) || tokens.iter().any(|t| t == "ud2") {
                self.terminate(Op::Unreachable);
            } else if let Some(d) = dest {
                self.br(d);
            }
            return;
        }

        // Portable primitive patterns: pause / yield / fences / ud2 / empty compiler barrier
        if tokens.iter().any(|t| t == "ud2" || t.starts_with("brk")) {
            self.terminate(Op::Unreachable);
            return;
        }
        if tokens.iter().any(|t| {
            t == "pause" || t == "yield" || t == "mfence" || t == "lfence" || t == "sfence" || t.starts_with("dmb") || t == "isb"
        }) {
            self.emit(Op::Atomic {
                op: njvm_ir::AtomicOp::Fence,
                width: 0,
                offset: 0,
                ptr: None,
                val: None,
                replacement: None,
                dest: None,
            });
        }

        if options.contains(rustc_ast::InlineAsmOptions::NORETURN) {
            self.terminate(Op::Unreachable);
        } else if let Some(d) = dest {
            self.br(d);
        }
    }
}

fn simd_shape(bx: &Builder<'_, '_>, elem_ty: crate::types::TypeRef, count: u64) -> Option<SimdLaneShape> {
    match (bx.cx.types.borrow().get(elem_ty), count) {
        (crate::types::NjTypeKind::Int { bits: 8, .. }, 16) => Some(SimdLaneShape::I8x16),
        (crate::types::NjTypeKind::Int { bits: 16, .. }, 8) => Some(SimdLaneShape::I16x8),
        (crate::types::NjTypeKind::Int { bits: 32, .. }, 4) => Some(SimdLaneShape::I32x4),
        (crate::types::NjTypeKind::Int { bits: 64, .. }, 2) => Some(SimdLaneShape::I64x2),
        (crate::types::NjTypeKind::Float { bits: 32 }, 4) => Some(SimdLaneShape::F32x4),
        (crate::types::NjTypeKind::Float { bits: 64 }, 2) => Some(SimdLaneShape::F64x2),
        _ => None,
    }
}

fn lane_scalar_njvm(shape: SimdLaneShape) -> NjTy {
    match shape {
        SimdLaneShape::I8x16 | SimdLaneShape::I16x8 | SimdLaneShape::I32x4 => NjTy::I32,
        SimdLaneShape::I64x2 => NjTy::I64,
        SimdLaneShape::F32x4 => NjTy::F32,
        SimdLaneShape::F64x2 => NjTy::F64,
    }
}
