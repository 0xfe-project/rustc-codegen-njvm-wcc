use njvm_ir::{
    AbiType, BinaryOp, CallCSig, ConstVal, Export, ExportKind, Expr, Function, MemType, Op,
    Type as NjTy,
};

use crate::module::{NjvmModule, StaticObject};

/// Unwind frame layout allocated on the function's NJVM stack frame:
///   offset 0..8:    prev (*mut UnwindFrame)
///   offset 8..264:  jmp_buf (256 bytes, >= glibc 200B / musl / macOS / Windows)
pub const UNWIND_FRAME_SIZE: u32 = 272;
pub const UNWIND_FRAME_ALIGN: u32 = 16;
pub const UNWIND_FRAME_JMPBUF_OFF: u32 = 8;

pub const TLS_HEAD_SYM: &str = "__cg_njvm_unwind_head";
pub const TLS_EXC_SYM: &str = "__cg_njvm_unwind_exc";

/// Emit the portable NJVM-IR setjmp/longjmp + TLS unwind runtime (Plan A) once per binary
/// (inside the allocator shim module). Zero native inline asm; 100% portable NJVM IR.
///
/// Exported symbols:
/// - `__cg_njvm_unwind_head` (TLS Ptr, .tbss)
/// - `__cg_njvm_unwind_exc`  (TLS Ptr, .tbss)
/// - `__cg_njvm_unwind_raise(exc: Ptr) -> i32`
/// - `_Unwind_RaiseException(exc: Ptr) -> i32` (intercepts libpanic_unwind's raise)
/// - `_Unwind_Resume(exc: Ptr) -> !` (intercepts libstd/user cleanup resumes)
///
/// When `__cg_njvm_unwind_head` is NULL (no active cg_njvm frame on this thread, e.g.,
/// uncaught panic reaching precompiled libstd's DWARF catch_unwind in lang_start_internal),
/// `_Unwind_RaiseException` / `_Unwind_Resume` delegate cleanly via `dlsym(RTLD_NEXT, ...)`
/// to libgcc_s so std's default panic handler & exit code 101 work seamlessly.
pub(crate) fn emit_unwind_runtime(module: &mut NjvmModule) {
    // 1. Define TLS head & exception slots in .tbss (exported global STT_TLS)
    for &tls_name in &[TLS_HEAD_SYM, TLS_EXC_SYM] {
        if !module.static_by_name.contains_key(tls_name) {
            module.add_static_object(StaticObject {
                name: tls_name.to_string(),
                bind_name: tls_name.to_string(),
                bytes: vec![0u8; 8],
                align: 8,
                is_readonly: false,
                is_bss: true,
                is_tls: true,
                is_local: false,
                is_weak: false,
                relocs: Vec::new(),
            });
        }
    }

    let head_gid = module.intern_extern_global(TLS_HEAD_SYM, true, 8);
    let exc_gid = module.intern_extern_global(TLS_EXC_SYM, true, 8);

    // String constants for dlsym(RTLD_NEXT, "_Unwind_RaiseException" / "_Unwind_Resume")
    let str_raise = "__cg_njvm_str_uw_raise";
    let str_resume = "__cg_njvm_str_uw_resume";
    for &(sname, bytes) in &[
        (str_raise, b"_Unwind_RaiseException\0".as_slice()),
        (str_resume, b"_Unwind_Resume\0".as_slice()),
    ] {
        module.add_static_object(StaticObject {
            name: sname.to_string(),
            bind_name: sname.to_string(),
            bytes: bytes.to_vec(),
            align: 1,
            is_readonly: true,
            is_bss: false,
            is_tls: false,
            is_local: true,
            is_weak: false,
            relocs: Vec::new(),
        });
    }
    let str_raise_gid = module.intern_extern_global(str_raise, false, 24);
    let str_resume_gid = module.intern_extern_global(str_resume, false, 16);

    let dlsym_fn = module.intern_extern_func(
        "dlsym",
        CallCSig {
            params: vec![AbiType::Ptr, AbiType::Ptr],
            ret: AbiType::Ptr,
            fixed_args: None,
        },
    );
    let abort_fn = module.intern_extern_func(
        "abort",
        CallCSig {
            params: vec![],
            ret: AbiType::Void,
            fixed_args: None,
        },
    );
    let raise_sig = module.intern_call_c_sig(CallCSig {
        params: vec![AbiType::Ptr],
        ret: AbiType::I32,
        fixed_args: None,
    });
    let resume_sig = module.intern_call_c_sig(CallCSig {
        params: vec![AbiType::Ptr],
        ret: AbiType::Void,
        fixed_args: None,
    });

    // Helper: build body for raise (returns_i32=true) or resume (returns_i32=false)
    let build_fn = |returns_i32: bool, fallback_str_gid: u32| -> Function {
        // params: 0 = exc: Ptr
        // locals: 1 = frame: Ptr, 2 = prev: Ptr, 3 = next_fn: Ptr, 4 = rc: I32
        let mut body = vec![
            // frame = *TLS_HEAD
            Op::LocalSet {
                idx: 1,
                val: Expr::Load {
                    ty: MemType::Ptr,
                    ptr: Box::new(Expr::ExternGlobalAddr(head_gid)),
                    offset: 0,
                    align: 8,
                },
            },
            // if frame == NULL -> goto label 1 (fallback to libgcc_s via RTLD_NEXT)
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Eq,
                    lhs: Box::new(Expr::LocalGet(1)),
                    rhs: Box::new(Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(0) }),
                    ty: NjTy::Ptr,
                },
                target: 1,
            },
            // *TLS_EXC = exc
            Op::Store {
                ty: MemType::Ptr,
                ptr: Expr::ExternGlobalAddr(exc_gid),
                val: Expr::LocalGet(0),
                offset: 0,
                align: 8,
            },
            // prev = frame->prev
            Op::LocalSet {
                idx: 2,
                val: Expr::Load {
                    ty: MemType::Ptr,
                    ptr: Box::new(Expr::LocalGet(1)),
                    offset: 0,
                    align: 8,
                },
            },
            // *TLS_HEAD = prev
            Op::Store {
                ty: MemType::Ptr,
                ptr: Expr::ExternGlobalAddr(head_gid),
                val: Expr::LocalGet(2),
                offset: 0,
                align: 8,
            },
            // longjmp(frame + UNWIND_FRAME_JMPBUF_OFF, 1)
            Op::Longjmp {
                buf: Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(Expr::LocalGet(1)),
                    rhs: Box::new(Expr::Const {
                        ty: NjTy::Ptr,
                        val: ConstVal::I64(UNWIND_FRAME_JMPBUF_OFF as i64),
                    }),
                    ty: NjTy::Ptr,
                },
                val: Expr::Const { ty: NjTy::I32, val: ConstVal::I32(1) },
            },
            // label 1: fallback to dlsym(RTLD_NEXT = (void*)-1, name)
            Op::Label { id: 1, params: vec![] },
            Op::CallC {
                func_idx: dlsym_fn,
                sig_override: None,
                args: vec![
                    Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(-1) },
                    Expr::ExternGlobalAddr(fallback_str_gid),
                ],
                sret_dst: None,
                ret_local: Some(3),
            },
            // if next_fn == NULL -> goto label 2 (abort)
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Eq,
                    lhs: Box::new(Expr::LocalGet(3)),
                    rhs: Box::new(Expr::Const { ty: NjTy::Ptr, val: ConstVal::I64(0) }),
                    ty: NjTy::Ptr,
                },
                target: 2,
            },
        ];
        if returns_i32 {
            body.push(Op::CallCIndirect {
                callee: Expr::LocalGet(3),
                sig_idx: raise_sig,
                args: vec![Expr::LocalGet(0)],
                sret_dst: None,
                ret_local: Some(4),
            });
            body.push(Op::Return { vals: vec![Expr::LocalGet(4)] });
        } else {
            body.push(Op::CallCIndirect {
                callee: Expr::LocalGet(3),
                sig_idx: resume_sig,
                args: vec![Expr::LocalGet(0)],
                sret_dst: None,
                ret_local: None,
            });
            body.push(Op::Unreachable);
        }
        body.push(Op::Label { id: 2, params: vec![] });
        body.push(Op::CallC {
            func_idx: abort_fn,
            sig_override: None,
            args: vec![],
            sret_dst: None,
            ret_local: None,
        });
        body.push(Op::Unreachable);

        Function {
            params: vec![NjTy::Ptr],
            results: if returns_i32 { vec![NjTy::I32] } else { vec![] },
            locals: vec![NjTy::Ptr, NjTy::Ptr, NjTy::Ptr, NjTy::I32],
            body,
        }
    };

    for (name, returns_i32, str_gid) in [
        ("__cg_njvm_unwind_raise", true, str_raise_gid),
        ("_Unwind_RaiseException", true, str_raise_gid),
        ("_Unwind_Resume", false, str_resume_gid),
    ] {
        let f = build_fn(returns_i32, str_gid);
        let idx = module.ir.functions.len() as u32;
        module.ir.functions.push(f);
        module.local_funcs.insert(name.to_string(), idx);
        module.ir.exports.push(Export {
            name: name.to_string(),
            kind: ExportKind::Function,
            index: idx,
        });
    }
}
