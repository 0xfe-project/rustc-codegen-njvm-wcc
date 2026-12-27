use std::collections::HashMap;

use njvm_ir::{AbiType, BinaryOp, ConstVal, Expr, MemType, Op, Type, UnaryOp};
use rustc_middle::mir::{
    BinOp, Body, ConstOperand, ConstValue, Local, Operand, Place,
    ProjectionElem, Rvalue, StatementKind, TerminatorKind, UnOp,
};
use rustc_middle::mir::interpret::Scalar;
use rustc_middle::ty::{self, Instance, IntTy, Ty, TyCtxt, TypingEnv, UintTy};

use crate::module::NjvmModule;

pub fn ty_to_njvm<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Type> {
    match ty.kind() {
        ty::Bool => Some(Type::I32),
        ty::Char => Some(Type::U32),
        ty::Int(IntTy::I8) => Some(Type::I8),
        ty::Int(IntTy::I16) => Some(Type::I16),
        ty::Int(IntTy::I32) => Some(Type::I32),
        ty::Int(IntTy::I64 | IntTy::Isize) => Some(Type::I64),
        ty::Uint(UintTy::U8) => Some(Type::U8),
        ty::Uint(UintTy::U16) => Some(Type::U16),
        ty::Uint(UintTy::U32) => Some(Type::U32),
        ty::Uint(UintTy::U64 | UintTy::Usize) => Some(Type::U64),
        ty::Float(ty::FloatTy::F32) => Some(Type::F32),
        ty::Float(ty::FloatTy::F64) => Some(Type::F64),
        ty::RawPtr(_, _) | ty::Ref(_, _, _) | ty::FnPtr(_, _) => Some(Type::Ptr),
        ty::Never => None,
        ty::Tuple(fields) if fields.is_empty() => None,
        _ => {
            let layout = tcx.layout_of(TypingEnv::fully_monomorphized().as_query_input(ty)).ok()?;
            if layout.is_zst() {
                None
            } else {
                Some(Type::Ptr)
            }
        }
    }
}

pub fn ty_to_abi<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> AbiType {
    match ty_to_njvm(tcx, ty) {
        None => AbiType::Void,
        Some(Type::I8) => AbiType::I8,
        Some(Type::U8) => AbiType::U8,
        Some(Type::I16) => AbiType::I16,
        Some(Type::U16) => AbiType::U16,
        Some(Type::I32) => AbiType::I32,
        Some(Type::U32) => AbiType::U32,
        Some(Type::I64) => AbiType::I64,
        Some(Type::U64) => AbiType::U64,
        Some(Type::F32) => AbiType::F32,
        Some(Type::F64) => AbiType::F64,
        Some(Type::Ptr) => AbiType::Ptr,
        Some(Type::V128) => AbiType::V128,
    }
}

fn ty_to_mem(ty: Type) -> MemType {
    match ty {
        Type::I8 => MemType::I8,
        Type::U8 => MemType::U8,
        Type::I16 => MemType::I16,
        Type::U16 => MemType::U16,
        Type::I32 | Type::U32 => MemType::I32,
        Type::I64 | Type::U64 => MemType::I64,
        Type::F32 => MemType::F32,
        Type::F64 => MemType::F64,
        Type::Ptr => MemType::Ptr,
        Type::V128 => MemType::V128,
    }
}

fn zero_expr(ty: Type) -> Expr {
    let val = match ty {
        Type::I8 | Type::U8 | Type::I16 | Type::U16 | Type::I32 | Type::U32 => ConstVal::I32(0),
        Type::I64 | Type::U64 | Type::Ptr => ConstVal::I64(0),
        Type::F32 => ConstVal::F32(0),
        Type::F64 => ConstVal::F64(0),
        Type::V128 => ConstVal::V128([0; 16]),
    };
    Expr::Const { ty, val }
}

fn coerce_expr(e: Expr, from: Type, to: Type) -> Expr {
    if from == to {
        return e;
    }
    Expr::Convert { from, to, val: Box::new(e) }
}

fn int_const(ty: Type, bits: u128) -> Expr {
    let val = match ty {
        Type::I8 => ConstVal::I32((bits as i8) as i32),
        Type::U8 => ConstVal::I32((bits as u8) as i32),
        Type::I16 => ConstVal::I32((bits as i16) as i32),
        Type::U16 => ConstVal::I32((bits as u16) as i32),
        Type::I32 | Type::U32 => ConstVal::I32(bits as i32),
        Type::I64 | Type::U64 | Type::Ptr => ConstVal::I64(bits as i64),
        Type::F32 => ConstVal::F32(bits as u32),
        Type::F64 => ConstVal::F64(bits as u64),
        Type::V128 => ConstVal::V128((bits as u128).to_le_bytes()),
    };
    Expr::Const { ty, val }
}

/// Declare an instance in `module` and return its local function index.
pub fn predefine_fn<'tcx>(
    tcx: TyCtxt<'tcx>,
    module: &mut NjvmModule,
    instance: Instance<'tcx>,
) -> u32 {
    let sym_name = tcx.symbol_name(instance).name.to_string();
    let fn_abi = tcx.fn_abi_of_instance(TypingEnv::fully_monomorphized().as_query_input((instance, ty::List::empty()))).unwrap();
    let params: Vec<Type> = fn_abi.args.iter().filter_map(|a| ty_to_njvm(tcx, a.layout.ty)).collect();
    let results: Vec<Type> = ty_to_njvm(tcx, fn_abi.ret.layout.ty).into_iter().collect();
    module.declare_func(&sym_name, params, results, true)
}

/// Lower one monomorphized Rust MIR function directly into `module.ir.functions[fn_idx]`.
pub fn lower_fn<'tcx>(
    tcx: TyCtxt<'tcx>,
    module: &mut NjvmModule,
    instance: Instance<'tcx>,
) {
    let sym_name = tcx.symbol_name(instance).name.to_string();
    let fn_idx = predefine_fn(tcx, module, instance);
    let mir: &Body<'tcx> = tcx.instance_mir(instance.def);
    let typing_env = TypingEnv::fully_monomorphized();
    let subst = |t: Ty<'tcx>| tcx.instantiate_and_normalize_erasing_regions(instance.args, typing_env, ty::EarlyBinder::bind(tcx, t));

    // Build local index mapping: params first (NJVM locals 0..param_count), then body locals.
    let mut mir_to_njvm: HashMap<Local, (u32, Type)> = HashMap::new();
    let mut params = Vec::new();
    let mut locals = Vec::new();
    let mut next_local = 0u32;

    // MIR args are Local(1..=arg_count).
    for arg_i in 1..=mir.arg_count {
        let local = Local::from_usize(arg_i);
        let ty = subst(mir.local_decls[local].ty);
        if let Some(nt) = ty_to_njvm(tcx, ty) {
            params.push(nt);
            mir_to_njvm.insert(local, (next_local, nt));
            next_local += 1;
        }
    }

    // Return place Local(0) and remaining locals.
    let ret_ty = subst(mir.local_decls[Local::from_usize(0)].ty);
    let results: Vec<Type> = ty_to_njvm(tcx, ret_ty).into_iter().collect();
    for (local, decl) in mir.local_decls.iter_enumerated() {
        if mir_to_njvm.contains_key(&local) {
            continue;
        }
        let ty = subst(decl.ty);
        // Handle checked-binary-op result tuples `(T, bool)` by mapping the value slot directly.
        let mapped = match ty.kind() {
            ty::Tuple(fields) if fields.len() == 2 && fields[1].is_bool() => ty_to_njvm(tcx, fields[0]),
            _ => ty_to_njvm(tcx, ty),
        };
        if let Some(nt) = mapped {
            locals.push(nt);
            mir_to_njvm.insert(local, (next_local, nt));
            next_local += 1;
        }
    }

    let mut body_ops: Vec<Op> = Vec::new();

    let lower_const = |c: &ConstOperand<'tcx>, module: &mut NjvmModule| -> Option<(Expr, Type)> {
        let cv = c.const_.eval(tcx, typing_env, c.span).ok()?;
        let ty = subst(c.const_.ty());
        match cv {
            ConstValue::Scalar(Scalar::Int(si)) => {
                let nt = ty_to_njvm(tcx, ty)?;
                let bits = si.to_bits(si.size());
                Some((int_const(nt, bits), nt))
            }
            ConstValue::Scalar(Scalar::Ptr(ptr, _)) => {
                let alloc_id = ptr.provenance.alloc_id();
                if let Some(rustc_middle::mir::interpret::GlobalAlloc::Memory(alloc)) = tcx.try_get_global_alloc(alloc_id) {
                    let bytes = alloc.inner().inspect_with_uninit_and_ptr_outside_interpreter(0..alloc.inner().len());
                    let off = module.intern_data(bytes);
                    let addr = Expr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(Expr::GlobalGet(1)),
                        rhs: Box::new(Expr::Const { ty: Type::Ptr, val: ConstVal::I64(off as i64) }),
                        ty: Type::Ptr,
                    };
                    Some((addr, Type::Ptr))
                } else {
                    None
                }
            }
            ConstValue::Slice { alloc_id, meta } => {
                let alloc = tcx.global_alloc(alloc_id).unwrap_memory();
                let len = meta as usize;
                let bytes = alloc.inner().inspect_with_uninit_and_ptr_outside_interpreter(0..len);
                let off = module.intern_data(bytes);
                let addr = Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(Expr::GlobalGet(1)),
                    rhs: Box::new(Expr::Const { ty: Type::Ptr, val: ConstVal::I64(off as i64) }),
                    ty: Type::Ptr,
                };
                Some((addr, Type::Ptr))
            }
            ConstValue::ZeroSized => None,
            _ => None,
        }
    };

    let lower_place_read = |p: &Place<'tcx>| -> Option<(Expr, Type)> {
        let &(idx, nt) = mir_to_njvm.get(&p.local)?;
        let mut expr = Expr::LocalGet(idx);
        let mut cur_ty = nt;
        for proj in p.projection {
            match proj {
                ProjectionElem::Field(f, fty) => {
                    let fty = subst(fty);
                    if f.as_usize() == 1 && fty.is_bool() {
                        // Second field of CheckedBinaryOp `(T, bool)` -> assume no overflow in M1
                        return Some((Expr::Const { ty: Type::I32, val: ConstVal::I32(0) }, Type::I32));
                    }
                    if let Some(ft) = ty_to_njvm(tcx, fty) {
                        cur_ty = ft;
                    }
                }
                ProjectionElem::Deref => {
                    let pty = subst(p.ty(&mir.local_decls, tcx).ty);
                    let dst_t = ty_to_njvm(tcx, pty)?;
                    expr = Expr::Load { ty: ty_to_mem(dst_t), ptr: Box::new(expr), offset: 0, align: 0 };
                    cur_ty = dst_t;
                }
                _ => {}
            }
        }
        Some((expr, cur_ty))
    };

    let lower_operand = |op: &Operand<'tcx>, module: &mut NjvmModule| -> Option<(Expr, Type)> {
        match op {
            Operand::Copy(p) | Operand::Move(p) => lower_place_read(p),
            Operand::Constant(c) => lower_const(c, module),
            Operand::RuntimeChecks(_) => Some((Expr::Const { ty: Type::I32, val: ConstVal::I32(0) }, Type::I32)),
        }
    };

    for (bb, bb_data) in mir.basic_blocks.iter_enumerated() {
        body_ops.push(Op::Label { id: bb.as_u32(), params: Vec::new() });
        for stmt in &bb_data.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                let (place, rvalue) = assign.as_ref();
                let val_opt: Option<(Expr, Type)> = match rvalue {
                    Rvalue::Use(op, _) => lower_operand(op, module),
                    Rvalue::CopyForDeref(p) => lower_place_read(p),
                    Rvalue::BinaryOp(binop, ops) => {
                        let (lhs_op, rhs_op) = ops.as_ref();
                        if let (Some((le, lt)), Some((re, rt))) = (lower_operand(lhs_op, module), lower_operand(rhs_op, module)) {
                            let re = coerce_expr(re, rt, lt);
                            let (op, res_ty) = match binop {
                                BinOp::Add | BinOp::AddUnchecked | BinOp::AddWithOverflow => (BinaryOp::Add, lt),
                                BinOp::Sub | BinOp::SubUnchecked | BinOp::SubWithOverflow => (BinaryOp::Sub, lt),
                                BinOp::Mul | BinOp::MulUnchecked | BinOp::MulWithOverflow => (BinaryOp::Mul, lt),
                                BinOp::Div => (BinaryOp::Div, lt),
                                BinOp::Rem => (BinaryOp::Rem, lt),
                                BinOp::BitXor => (BinaryOp::Xor, lt),
                                BinOp::BitAnd => (BinaryOp::And, lt),
                                BinOp::BitOr => (BinaryOp::Or, lt),
                                BinOp::Shl | BinOp::ShlUnchecked => (BinaryOp::Shl, lt),
                                BinOp::Shr | BinOp::ShrUnchecked => (BinaryOp::Shr, lt),
                                BinOp::Eq => (BinaryOp::Eq, Type::I32),
                                BinOp::Lt => (BinaryOp::Lt, Type::I32),
                                BinOp::Le => (BinaryOp::Le, Type::I32),
                                BinOp::Ne => (BinaryOp::Ne, Type::I32),
                                BinOp::Ge => (BinaryOp::Ge, Type::I32),
                                BinOp::Gt => (BinaryOp::Gt, Type::I32),
                                BinOp::Offset => (BinaryOp::Add, Type::Ptr),
                                BinOp::Cmp => (BinaryOp::Sub, Type::I32),
                            };
                            Some((Expr::Binary { op, lhs: Box::new(le), rhs: Box::new(re), ty: lt }, res_ty))
                        } else {
                            None
                        }
                    }
                    Rvalue::UnaryOp(unop, op) => {
                        lower_operand(op, module).map(|(e, t)| {
                            let u = match unop {
                                UnOp::Neg => UnaryOp::Neg,
                                UnOp::Not => UnaryOp::Not,
                                UnOp::PtrMetadata => return (Expr::Const { ty: Type::U64, val: ConstVal::I64(0) }, Type::U64),
                            };
                            (Expr::Unary { op: u, val: Box::new(e), ty: t }, t)
                        })
                    }
                    Rvalue::Cast(_kind, op, dst_ty) => {
                        let dst_ty = subst(*dst_ty);
                        if let (Some((e, from_t)), Some(to_t)) = (lower_operand(op, module), ty_to_njvm(tcx, dst_ty)) {
                            Some((coerce_expr(e, from_t, to_t), to_t))
                        } else {
                            None
                        }
                    }
                    Rvalue::Ref(_, _, p) | Rvalue::RawPtr(_, p) => {
                        // Taking address of `(*ptr)` cancels the Deref and yields `ptr` directly.
                        if p.projection.len() == 1 && matches!(p.projection[0], ProjectionElem::Deref) {
                            mir_to_njvm.get(&p.local).map(|&(idx, _)| (Expr::LocalGet(idx), Type::Ptr))
                        } else {
                            lower_place_read(p)
                        }
                    }
                    _ => None,
                };

                if let Some((expr, expr_ty)) = val_opt {
                    if place.projection.len() == 1 && matches!(place.projection[0], ProjectionElem::Deref) {
                        if let Some(&(ptr_idx, _)) = mir_to_njvm.get(&place.local) {
                            body_ops.push(Op::Store {
                                ty: ty_to_mem(expr_ty),
                                ptr: Expr::LocalGet(ptr_idx),
                                val: expr,
                                offset: 0,
                                align: 0,
                            });
                        }
                    } else if let Some(&(dst_idx, dst_ty)) = mir_to_njvm.get(&place.local) {
                        let val = coerce_expr(expr, expr_ty, dst_ty);
                        body_ops.push(Op::LocalSet { idx: dst_idx, val });
                    }
                }
            }
        }

        let term = bb_data.terminator();
        match &term.kind {
            TerminatorKind::Return => {
                if let Some(&(ret_idx, _)) = mir_to_njvm.get(&Local::from_usize(0)) {
                    body_ops.push(Op::Return { vals: vec![Expr::LocalGet(ret_idx)] });
                } else {
                    body_ops.push(Op::Return { vals: Vec::new() });
                }
            }
            TerminatorKind::Goto { target, .. } => {
                body_ops.push(Op::Jmp { target: target.as_u32() });
            }
            TerminatorKind::SwitchInt { discr, targets } => {
                if let Some((de, dt)) = lower_operand(discr, module) {
                    for (val, target_bb) in targets.iter() {
                        let cond = Expr::Binary {
                            op: BinaryOp::Eq,
                            lhs: Box::new(de.clone()),
                            rhs: Box::new(int_const(dt, val)),
                            ty: dt,
                        };
                        body_ops.push(Op::JmpIf { cond, target: target_bb.as_u32() });
                    }
                    body_ops.push(Op::Jmp { target: targets.otherwise().as_u32() });
                } else {
                    body_ops.push(Op::Jmp { target: targets.otherwise().as_u32() });
                }
            }
            TerminatorKind::Assert { target, .. } | TerminatorKind::Drop { target, .. } => {
                body_ops.push(Op::Jmp { target: target.as_u32() });
            }
            TerminatorKind::Unreachable => {
                body_ops.push(Op::Unreachable);
            }
            TerminatorKind::Call { func, args, destination, target, .. } => {
                let mut lowered_args: Vec<(Expr, Type)> = Vec::new();
                for a in args {
                    if let Some(pair) = lower_operand(&a.node, module) {
                        lowered_args.push(pair);
                    }
                }
                let mut call_handled = false;
                if let Operand::Constant(c) = func {
                    let fty = subst(c.const_.ty());
                    if let ty::FnDef(def_id, fn_args) = *fty.kind() {
                        let fn_args = fn_args.skip_binder();
                        if tcx.is_foreign_item(def_id) {
                            let ext_name = tcx.item_name(def_id).as_str().to_string();
                            let fn_sig = tcx.fn_sig(def_id).instantiate(tcx, fn_args).skip_binder();
                            let fixed = if fn_sig.c_variadic() { Some(fn_sig.inputs().len() as u32) } else { None };
                            let mut abi_params: Vec<AbiType> = lowered_args.iter().map(|(_, t)| match t {
                                Type::I8 => AbiType::I8, Type::U8 => AbiType::U8,
                                Type::I16 => AbiType::I16, Type::U16 => AbiType::U16,
                                Type::I32 => AbiType::I32, Type::U32 => AbiType::U32,
                                Type::I64 => AbiType::I64, Type::U64 => AbiType::U64,
                                Type::F32 => AbiType::F32, Type::F64 => AbiType::F64,
                                Type::Ptr => AbiType::Ptr, Type::V128 => AbiType::V128,
                            }).collect();
                            // For variadic calls, C default promotions promote I8/U8/I16/U16 -> I32 and F32 -> F64
                            let call_args: Vec<Expr> = lowered_args.into_iter().enumerate().map(|(i, (e, t))| {
                                if fixed.is_some_and(|n| i >= n as usize) {
                                    match t {
                                        Type::I8 | Type::I16 => { abi_params[i] = AbiType::I32; coerce_expr(e, t, Type::I32) }
                                        Type::U8 | Type::U16 => { abi_params[i] = AbiType::U32; coerce_expr(e, t, Type::U32) }
                                        Type::F32 => { abi_params[i] = AbiType::F64; coerce_expr(e, t, Type::F64) }
                                        _ => e,
                                    }
                                } else {
                                    e
                                }
                            }).collect();
                            let ret_abi = ty_to_abi(tcx, subst(fn_sig.output()));
                            let ext_idx = module.intern_extern_func(&ext_name, abi_params.clone(), ret_abi, fixed);
                            let sig_override = if fixed.is_some() {
                                let s = module.ir.call_c_sigs.len() as u32;
                                module.ir.call_c_sigs.push(njvm_ir::CallCSig { params: abi_params, ret: ret_abi, fixed_args: fixed });
                                Some(s)
                            } else {
                                None
                            };
                            let ret_local = mir_to_njvm.get(&destination.local).map(|&(idx, _)| idx);
                            body_ops.push(Op::CallC {
                                func_idx: ext_idx,
                                sig_override,
                                args: call_args,
                                sret_dst: None,
                                ret_local,
                            });
                            call_handled = true;
                        } else if let Ok(Some(callee_inst)) = Instance::try_resolve(tcx, typing_env, def_id, fn_args) {
                            let callee_idx = predefine_fn(tcx, module, callee_inst);
                            let callee_params = module.ir.functions[callee_idx as usize].params.clone();
                            let callee_results = module.ir.functions[callee_idx as usize].results.clone();
                            let call_args: Vec<Expr> = lowered_args.into_iter().zip(callee_params.iter()).map(|((e, from_t), &to_t)| coerce_expr(e, from_t, to_t)).collect();
                            if let (Some(&(dst_idx, dst_ty)), Some(&res_ty)) = (mir_to_njvm.get(&destination.local), callee_results.first()) {
                                let call_expr = Expr::Call { func_idx: callee_idx, args: call_args };
                                body_ops.push(Op::LocalSet { idx: dst_idx, val: coerce_expr(call_expr, res_ty, dst_ty) });
                            } else {
                                body_ops.push(Op::Call { func_idx: callee_idx, args: call_args });
                            }
                            call_handled = true;
                        }
                    }
                }
                let _ = call_handled;
                if let Some(next_bb) = target {
                    body_ops.push(Op::Jmp { target: next_bb.as_u32() });
                } else {
                    body_ops.push(Op::Unreachable);
                }
            }
            _ => {
                body_ops.push(Op::Unreachable);
            }
        }
    }

    // Ensure function ends cleanly if empty
    if body_ops.is_empty() {
        if let Some(&rt) = results.first() {
            body_ops.push(Op::Return { vals: vec![zero_expr(rt)] });
        } else {
            body_ops.push(Op::Return { vals: Vec::new() });
        }
    }

    let f = &mut module.ir.functions[fn_idx as usize];
    f.params = params;
    f.results = results;
    f.locals = locals;
    f.body = body_ops;
    let _ = sym_name;
}