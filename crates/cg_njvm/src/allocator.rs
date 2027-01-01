use njvm_ir::{
    AbiType, BinaryOp, CallCSig, ConstVal, Export, ExportKind, Expr, Function, MemType, Op,
    Type as NjTy,
};
use rustc_ast::expand::allocator::{AllocatorMethod, NO_ALLOC_SHIM_IS_UNSTABLE, global_fn_name};
use rustc_middle::ty::TyCtxt;
use rustc_symbol_mangling::mangle_internal_symbol;

use crate::module::NjvmModule;

/// Generate Rust global allocator shim functions directly in NJVM IR (zero C compiler).
pub(crate) fn codegen(
    tcx: TyCtxt<'_>,
    module: &mut NjvmModule,
    methods: &[AllocatorMethod],
) {
    let malloc_fn = module.intern_extern_func(
        "malloc",
        CallCSig { params: vec![AbiType::U64], ret: AbiType::Ptr, fixed_args: None },
    );
    let calloc_fn = module.intern_extern_func(
        "calloc",
        CallCSig { params: vec![AbiType::U64, AbiType::U64], ret: AbiType::Ptr, fixed_args: None },
    );
    let free_fn = module.intern_extern_func(
        "free",
        CallCSig { params: vec![AbiType::Ptr], ret: AbiType::Void, fixed_args: None },
    );
    let posix_memalign_fn = module.intern_extern_func(
        "posix_memalign",
        CallCSig {
            params: vec![AbiType::Ptr, AbiType::U64, AbiType::U64],
            ret: AbiType::I32,
            fixed_args: None,
        },
    );
    let memcpy_fn = module.intern_extern_func(
        "memcpy",
        CallCSig {
            params: vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64],
            ret: AbiType::Ptr,
            fixed_args: None,
        },
    );
    let memset_fn = module.intern_extern_func(
        "memset",
        CallCSig {
            params: vec![AbiType::Ptr, AbiType::I32, AbiType::U64],
            ret: AbiType::Ptr,
            fixed_args: None,
        },
    );
    let abort_fn = module.intern_extern_func(
        "abort",
        CallCSig { params: vec![], ret: AbiType::Void, fixed_args: None },
    );
    module.set_extern_func_noreturn(abort_fn);

    // Helper: emit aligned alloc into an exported/internal NJVM function
    let emit_alloc_body = |module: &mut NjvmModule, zeroed: bool| -> Function {
        // params: 0=size: U64, 1=align: U64 -> Ptr
        // locals: 2=frame: Ptr, 3=ret: Ptr, 4=eff_align: U64, 5=rc: I32
        let frame_gid = module.intern_frame_global(16);
        let mut body = vec![
            Op::LocalSet { idx: 2, val: Expr::ExternGlobalAddr(frame_gid) },
            // if align <= 16 -> use malloc / calloc directly
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Gt,
                    lhs: Box::new(Expr::LocalGet(1)),
                    rhs: Box::new(Expr::Const { ty: NjTy::U64, val: ConstVal::I64(16) }),
                    ty: NjTy::U64,
                },
                target: 1,
            },
        ];
        if zeroed {
            body.push(Op::CallC {
                func_idx: calloc_fn,
                sig_override: None,
                args: vec![
                    Expr::Const { ty: NjTy::U64, val: ConstVal::I64(1) },
                    Expr::LocalGet(0),
                ],
                sret_dst: None,
                ret_local: Some(3),
            });
        } else {
            body.push(Op::CallC {
                func_idx: malloc_fn,
                sig_override: None,
                args: vec![Expr::LocalGet(0)],
                sret_dst: None,
                ret_local: Some(3),
            });
        }
        body.push(Op::Return { vals: vec![Expr::LocalGet(3)] });
        // Label 1: posix_memalign(&out, align, size)
        body.push(Op::Label { id: 1, params: vec![] });
        body.push(Op::Store {
            ty: MemType::Ptr,
            ptr: Expr::LocalGet(2),
            val: Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(0) },
            offset: 0,
            align: 8,
        });
        body.push(Op::CallC {
            func_idx: posix_memalign_fn,
            sig_override: None,
            args: vec![Expr::LocalGet(2), Expr::LocalGet(1), Expr::LocalGet(0)],
            sret_dst: None,
            ret_local: Some(5),
        });
        body.push(Op::JmpIf {
            cond: Expr::Binary {
                op: BinaryOp::Ne,
                lhs: Box::new(Expr::LocalGet(5)),
                rhs: Box::new(Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) }),
                ty: NjTy::I32,
            },
            target: 2,
        });
        body.push(Op::LocalSet {
            idx: 3,
            val: Expr::Load {
                ty: MemType::Ptr,
                ptr: Box::new(Expr::LocalGet(2)),
                offset: 0,
                align: 8,
            },
        });
        if zeroed {
            body.push(Op::CallC {
                func_idx: memset_fn,
                sig_override: None,
                args: vec![
                    Expr::LocalGet(3),
                    Expr::Const { ty: NjTy::I32, val: ConstVal::I32(0) },
                    Expr::LocalGet(0),
                ],
                sret_dst: None,
                ret_local: None,
            });
        }
        body.push(Op::Return { vals: vec![Expr::LocalGet(3)] });
        body.push(Op::Label { id: 2, params: vec![] });
        body.push(Op::Return {
            vals: vec![Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(0) }],
        });
        Function {
            params: vec![NjTy::U64, NjTy::U64],
            results: vec![NjTy::Ptr],
            locals: vec![NjTy::Ptr, NjTy::Ptr, NjTy::U64, NjTy::I32],
            body,
        }
    };

    let mut alloc_func_idx: Option<u32> = None;

    for method in methods {
        let name = mangle_internal_symbol(tcx, &global_fn_name(method.name));
        let func = match method.name.as_str() {
            "alloc" => {
                let idx = module.ir.functions.len() as u32;
                alloc_func_idx = Some(idx);
                emit_alloc_body(module, false)
            }
            "alloc_zeroed" => emit_alloc_body(module, true),
            "dealloc" => Function {
                params: vec![NjTy::Ptr, NjTy::U64, NjTy::U64],
                results: vec![],
                locals: vec![],
                body: vec![
                    Op::CallC {
                        func_idx: free_fn,
                        sig_override: None,
                        args: vec![Expr::LocalGet(0)],
                        sret_dst: None,
                        ret_local: None,
                    },
                    Op::Return { vals: vec![] },
                ],
            },
            "realloc" => {
                // params: 0=ptr, 1=old_size, 2=align, 3=new_size -> Ptr
                // locals: 4=new_ptr, 5=copy_len
                let a_idx = alloc_func_idx.unwrap_or(0);
                let copy_len = Expr::Select {
                    cond: Box::new(Expr::Binary {
                        op: BinaryOp::Lt,
                        lhs: Box::new(Expr::LocalGet(1)),
                        rhs: Box::new(Expr::LocalGet(3)),
                        ty: NjTy::U64,
                    }),
                    then_val: Box::new(Expr::LocalGet(1)),
                    else_val: Box::new(Expr::LocalGet(3)),
                };
                Function {
                    params: vec![NjTy::Ptr, NjTy::U64, NjTy::U64, NjTy::U64],
                    results: vec![NjTy::Ptr],
                    locals: vec![NjTy::Ptr, NjTy::U64],
                    body: vec![
                        Op::LocalSet {
                            idx: 4,
                            val: Expr::Call {
                                func_idx: a_idx,
                                args: vec![Expr::LocalGet(3), Expr::LocalGet(2)],
                            },
                        },
                        Op::JmpIf {
                            cond: Expr::Binary {
                                op: BinaryOp::Eq,
                                lhs: Box::new(Expr::LocalGet(4)),
                                rhs: Box::new(Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(0) }),
                                ty: NjTy::Ptr,
                            },
                            target: 1,
                        },
                        Op::LocalSet { idx: 5, val: copy_len },
                        Op::CallC {
                            func_idx: memcpy_fn,
                            sig_override: None,
                            args: vec![Expr::LocalGet(4), Expr::LocalGet(0), Expr::LocalGet(5)],
                            sret_dst: None,
                            ret_local: None,
                        },
                        Op::CallC {
                            func_idx: free_fn,
                            sig_override: None,
                            args: vec![Expr::LocalGet(0)],
                            sret_dst: None,
                            ret_local: None,
                        },
                        Op::Label { id: 1, params: vec![] },
                        Op::Return { vals: vec![Expr::LocalGet(4)] },
                    ],
                }
            }
            "alloc_error_handler" => Function {
                params: vec![NjTy::U64, NjTy::U64],
                results: vec![],
                locals: vec![],
                body: vec![
                    Op::CallC {
                        func_idx: abort_fn,
                        sig_override: None,
                        args: vec![],
                        sret_dst: None,
                        ret_local: None,
                    },
                    Op::Unreachable,
                ],
            },
            _ => continue,
        };
        let idx = module.ir.functions.len() as u32;
        module.ir.functions.push(func);
        module.local_funcs.insert(name.clone(), idx);
        module.ir.exports.push(Export {
            name,
            kind: ExportKind::Function,
            index: idx,
        });
    }

    // Emit __rust_no_alloc_shim_is_unstable_v2
    let shim_name = mangle_internal_symbol(tcx, NO_ALLOC_SHIM_IS_UNSTABLE);
    let idx = module.ir.functions.len() as u32;
    module.ir.functions.push(Function {
        params: vec![],
        results: vec![],
        locals: vec![],
        body: vec![Op::Return { vals: vec![] }],
    });
    module.local_funcs.insert(shim_name.clone(), idx);
    module.ir.exports.push(Export {
        name: shim_name,
        kind: ExportKind::Function,
        index: idx,
    });

    // Emit Plan A (setjmp/longjmp + TLS chain) unwind runtime once per linked binary
    crate::unwind::emit_unwind_runtime(module);
}
