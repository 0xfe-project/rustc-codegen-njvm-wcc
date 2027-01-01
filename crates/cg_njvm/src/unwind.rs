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

/// Itanium Unwind return code when no handler is found on the active unwind stack.
const URC_END_OF_STACK: i32 = 5;

/// Emit the portable NJVM-IR setjmp/longjmp + TLS unwind runtime (Plan A) once per binary
/// (inside the allocator shim module). Zero native inline asm, zero libgcc_s / dlsym dependency.
///
/// Exported symbols:
/// - `__cg_njvm_unwind_head` (TLS Ptr, .tbss)
/// - `__cg_njvm_unwind_exc`  (TLS Ptr, .tbss)
/// - `__cg_njvm_unwind_raise(exc: Ptr) -> i32`
/// - `_Unwind_RaiseException(exc: Ptr) -> i32` (intercepts libpanic_unwind's raise)
/// - `_Unwind_Resume(exc: Ptr) -> !` (intercepts cleanup resumes)
///
/// When `__cg_njvm_unwind_head` is NULL (uncaught panic with no active frame on this thread):
/// - `_Unwind_RaiseException` returns `_URC_END_OF_STACK` (5) so libstd reports the uncaught panic and exits.
/// - `_Unwind_Resume` calls `abort()`.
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

    let abort_fn = module.intern_extern_func(
        "abort",
        CallCSig {
            params: vec![],
            ret: AbiType::Void,
            fixed_args: None,
        },
    );
    module.set_extern_func_noreturn(abort_fn);

    let build_fn = |returns_i32: bool| -> Function {
        // params: 0 = exc: Ptr
        // locals: 1 = frame: Ptr, 2 = prev: Ptr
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
            // if frame == NULL -> goto label 1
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
            // label 1: no active unwind frame on this thread
            Op::Label { id: 1, params: vec![] },
        ];
        if returns_i32 {
            body.push(Op::Return {
                vals: vec![Expr::Const {
                    ty: NjTy::I32,
                    val: ConstVal::I32(URC_END_OF_STACK),
                }],
            });
        } else {
            body.push(Op::CallC {
                func_idx: abort_fn,
                sig_override: None,
                args: vec![],
                sret_dst: None,
                ret_local: None,
            });
            body.push(Op::Unreachable);
        }

        Function {
            params: vec![NjTy::Ptr],
            results: if returns_i32 { vec![NjTy::I32] } else { vec![] },
            locals: vec![NjTy::Ptr, NjTy::Ptr],
            body,
        }
    };

    for (name, returns_i32) in [
        ("__cg_njvm_unwind_raise", true),
        ("_Unwind_RaiseException", true),
        ("_Unwind_Resume", false),
    ] {
        let f = build_fn(returns_i32);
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
