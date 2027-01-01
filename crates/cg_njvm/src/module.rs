use std::collections::{BTreeMap, BTreeSet, HashMap};
use njvm_ir::{
    AbiType, BinaryOp, CallCSig, ConstVal, Export, ExportKind, Expr, ExternFunc, ExternGlobal,
    Function, GpuKernel, GpuSharedVar, MemType, Module, Op, TargetLayout, Type as NjTy,
};

use crate::types::{NjTypeKind, TypeRef, TypeStore};
use crate::values::OpenFunction;

#[derive(Clone, Debug)]
pub enum StaticRelocTarget {
    Symbol(String),
    LocalFunc(String),
}

#[derive(Clone, Debug)]
pub struct StaticReloc {
    pub offset: u64,
    pub target: StaticRelocTarget,
    pub addend: i64,
}

#[derive(Clone, Debug)]
pub struct StaticObject {
    pub name: String,
    pub bind_name: String,
    pub bytes: Vec<u8>,
    pub align: u32,
    pub is_readonly: bool,
    pub is_bss: bool,
    pub is_tls: bool,
    pub is_local: bool,
    pub is_weak: bool,
    pub relocs: Vec<StaticReloc>,
}

pub struct NjvmModule {
    pub name: String,
    pub ir: Module,
    pub local_funcs: HashMap<String, u32>,
    pub open_functions: BTreeMap<String, OpenFunction>,
    pub extern_func_map: HashMap<String, u32>,
    pub extern_global_map: HashMap<String, u32>,
    pub static_objects: Vec<StaticObject>,
    pub static_by_name: HashMap<String, usize>,
    pub anon_counter: u32,
    pub local_exports: BTreeSet<String>,
    pub gpu_shared_map: HashMap<String, u32>,
}

impl NjvmModule {
    pub fn new(name: String) -> Self {
        let mut ir = Module::new();
        ir.target_layout = TargetLayout::portable64();
        Self {
            name,
            ir,
            local_funcs: HashMap::new(),
            open_functions: BTreeMap::new(),
            extern_func_map: HashMap::new(),
            extern_global_map: HashMap::new(),
            static_objects: Vec::new(),
            static_by_name: HashMap::new(),
            anon_counter: 0,
            local_exports: BTreeSet::new(),
            gpu_shared_map: HashMap::new(),
        }
    }

    pub fn register_gpu_kernel(&mut self, func_idx: u32, name: &str, workgroup_size: [u32; 3]) {
        if let Some(existing) = self.ir.gpu_kernels.iter_mut().find(|k| k.func_idx == func_idx) {
            existing.workgroup_size = workgroup_size;
            return;
        }
        self.ir.gpu_kernels.push(GpuKernel {
            func_idx,
            name: name.to_string(),
            workgroup_size,
        });
    }

    pub fn register_gpu_shared_var(
        &mut self,
        name: &str,
        elem_ty: NjTy,
        elem_count: u32,
        align: u32,
    ) -> u32 {
        if let Some(&idx) = self.gpu_shared_map.get(name) {
            return idx;
        }
        let idx = self.ir.gpu_shared_vars.len() as u32;
        self.ir.gpu_shared_vars.push(GpuSharedVar {
            name: name.to_string(),
            elem_ty,
            elem_count: elem_count.max(1),
            align,
        });
        self.gpu_shared_map.insert(name.to_string(), idx);
        idx
    }

    pub fn build_gpu_nir_module(&self) -> Module {
        let mut m = self.ir.clone();
        m.target_layout = TargetLayout::gpu64();
        let gpu_funcs = collect_gpu_reachable_funcs(&m);
        for &fid in &gpu_funcs {
            if let Some(f) = m.functions.get_mut(fid as usize) {
                njvm_ir::overflow::expand_function(f);
            }
        }
        promote_gpu_frame_slots(&mut m, &gpu_funcs);
        m
    }

    /// Build a Host-only copy of `self.ir` by clearing `gpu_kernels` / `gpu_shared_vars`
    /// and stubbing device-only functions (kernels, functions using GPU ops, and local callers
    /// of device-only functions) with `Op::Unreachable`.
    /// Note: only local `Call`/`ReturnCall` edges are propagated (not `CallC`, which indexes
    /// `extern_funcs`).
    pub fn slice_host_module(&self, target_layout: TargetLayout) -> Module {
        let mut host = self.ir.clone();
        host.target_layout = target_layout;
        if host.gpu_kernels.is_empty() && host.gpu_shared_vars.is_empty() {
            return host;
        }
        let mut device_only: BTreeSet<u32> =
            host.gpu_kernels.iter().map(|k| k.func_idx).collect();
        let mut local_callees: Vec<Vec<u32>> = Vec::with_capacity(host.functions.len());
        for (idx, f) in host.functions.iter().enumerate() {
            let mut callees = Vec::new();
            if scan_ops_for_gpu_and_local_calls(&f.body, &mut callees, None) {
                device_only.insert(idx as u32);
            }
            local_callees.push(callees);
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (idx, callees) in local_callees.iter().enumerate() {
                let idx_u32 = idx as u32;
                if !device_only.contains(&idx_u32)
                    && callees.iter().any(|c| device_only.contains(c))
                {
                    device_only.insert(idx_u32);
                    changed = true;
                }
            }
        }
        host.gpu_kernels.clear();
        host.gpu_shared_vars.clear();
        for &fid in &device_only {
            if let Some(f) = host.functions.get_mut(fid as usize) {
                f.body.clear();
                f.body.push(Op::Unreachable);
            }
        }
        host
    }

    pub fn next_anon_name(&mut self, prefix: &str) -> String {
        let id = self.anon_counter;
        self.anon_counter += 1;
        format!("__cg_njvm_{prefix}_{id}")
    }

    pub fn intern_call_c_sig(&mut self, sig: CallCSig) -> u32 {
        if let Some(pos) = self.ir.call_c_sigs.iter().position(|s| s == &sig) {
            return pos as u32;
        }
        let idx = self.ir.call_c_sigs.len() as u32;
        self.ir.call_c_sigs.push(sig);
        idx
    }

    pub fn intern_extern_func(&mut self, name: &str, sig: CallCSig) -> u32 {
        if let Some(&idx) = self.extern_func_map.get(name) {
            return idx;
        }
        let sig_idx = self.intern_call_c_sig(sig);
        let idx = self.ir.extern_funcs.len() as u32;
        self.ir.extern_funcs.push(ExternFunc {
            name: name.to_string(),
            sig: sig_idx,
            noreturn: false,
        });
        self.extern_func_map.insert(name.to_string(), idx);
        idx
    }

    pub fn set_extern_func_noreturn(&mut self, idx: u32) {
        if let Some(f) = self.ir.extern_funcs.get_mut(idx as usize) {
            f.noreturn = true;
        }
    }

    pub fn intern_extern_global(&mut self, name: &str, is_tls: bool, size: u32) -> u32 {
        if let Some(&idx) = self.extern_global_map.get(name) {
            if is_tls && !self.ir.extern_tls_globals.contains(&idx) {
                self.ir.extern_tls_globals.push(idx);
            }
            return idx;
        }
        let idx = self.ir.extern_globals.len() as u32;
        self.ir.extern_globals.push(ExternGlobal {
            name: name.to_string(),
            ty: NjTy::Ptr,
            mutable: true,
            size,
            align: 8,
        });
        if is_tls {
            self.ir.extern_tls_globals.push(idx);
        }
        self.extern_global_map.insert(name.to_string(), idx);
        idx
    }

    pub fn intern_frame_global(&mut self, size: u32) -> u32 {
        let aligned = ((size.max(16) + 15) & !15).min(1 << 20);
        let name = format!("__wcc_frame_{aligned}");
        if let Some(&idx) = self.extern_global_map.get(&name) {
            return idx;
        }
        let idx = self.ir.extern_globals.len() as u32;
        self.ir.extern_globals.push(ExternGlobal {
            name: name.clone(),
            ty: NjTy::Ptr,
            mutable: true,
            size: aligned,
            align: 16,
        });
        self.extern_global_map.insert(name, idx);
        idx
    }

    pub fn add_static_object(&mut self, obj: StaticObject) -> usize {
        if let Some(&idx) = self.static_by_name.get(&obj.name) {
            self.static_objects[idx] = obj;
            return idx;
        }
        let idx = self.static_objects.len();
        self.static_by_name.insert(obj.name.clone(), idx);
        self.static_objects.push(obj);
        idx
    }

    pub fn declare_local_fn(
        &mut self,
        name: &str,
        sig: TypeRef,
        types: &TypeStore,
        is_local: bool,
        is_weak: bool,
    ) -> u32 {
        if let Some(&idx) = self.local_funcs.get(name) {
            return idx;
        }
        let (ret_ty, param_types, is_variadic) = match types.get(sig) {
            NjTypeKind::Func { ret, args, variadic } => (*ret, args.clone(), *variadic),
            _ => (TypeRef(0), Vec::new(), false),
        };

        let has_agg_ret = types.is_aggregate(ret_ty);
        let mut agg_param_indices = BTreeSet::new();
        let mut ir_params = Vec::new();
        let mut abi_params = Vec::new();

        let abi_ret = types.to_abi_type(ret_ty, &mut self.ir.abi_structs);
        if has_agg_ret {
            ir_params.push(NjTy::Ptr);
        }
        for (i, &pty) in param_types.iter().enumerate() {
            let at = types.to_abi_type(pty, &mut self.ir.abi_structs);
            if at == AbiType::Void {
                continue;
            }
            abi_params.push(at);
            if let Some(sc) = types.to_njvm_scalar(pty) {
                ir_params.push(sc);
            } else {
                agg_param_indices.insert(i);
                ir_params.push(NjTy::Ptr);
            }
        }
        let ir_results = if has_agg_ret {
            Vec::new()
        } else {
            types.to_njvm_scalar(ret_ty).into_iter().collect()
        };

        let func_idx = self.ir.functions.len() as u32;
        self.ir.functions.push(Function {
            params: ir_params.clone(),
            results: ir_results.clone(),
            locals: Vec::new(),
            body: Vec::new(),
        });
        self.local_funcs.insert(name.to_string(), func_idx);

        if has_agg_ret || !agg_param_indices.is_empty() {
            let sig_idx = self.intern_call_c_sig(CallCSig {
                params: abi_params,
                ret: abi_ret,
                fixed_args: None,
            });
            self.ir.func_c_abi_sigs.push((func_idx, sig_idx));
        }

        if !is_local {
            self.ir.exports.push(Export {
                name: name.to_string(),
                kind: ExportKind::Function,
                index: func_idx,
            });
            if is_weak {
                self.ir.weak_exports.push(name.to_string());
            }
        } else {
            self.local_exports.insert(name.to_string());
        }

        let open = OpenFunction {
            name: name.to_string(),
            func_idx,
            sig,
            ret_ty,
            param_types,
            has_agg_ret,
            agg_param_indices,
            ir_params,
            ir_results,
            ir_locals: Vec::new(),
            frame_local: None,
            frame_bytes: 0,
            blocks: BTreeMap::new(),
            next_bb: 0,
            is_variadic,
            is_weak,
            is_local,
        };
        self.open_functions.insert(name.to_string(), open);
        func_idx
    }

    pub fn finalize_all_functions(&mut self) {
        let open_map = std::mem::take(&mut self.open_functions);
        for (_name, open) in open_map {
            let mut body = Vec::new();
            if let Some(frame_loc) = open.frame_local {
                let frame_gid = self.intern_frame_global(open.frame_bytes);
                body.push(Op::LocalSet {
                    idx: frame_loc,
                    val: Expr::ExternGlobalAddr(frame_gid),
                });
            }
            for (_bb_id, bb) in open.blocks {
                body.push(Op::Label {
                    id: bb.label_id,
                    params: Vec::new(),
                });
                body.extend(bb.ops);
                if !bb.terminated {
                    body.push(Op::Unreachable);
                }
            }
            if body.is_empty() {
                if let Some(&rt) = open.ir_results.first() {
                    let z = zero_const_expr(rt);
                    body.push(Op::Return { vals: vec![z] });
                } else {
                    body.push(Op::Return { vals: Vec::new() });
                }
            }
            let f = &mut self.ir.functions[open.func_idx as usize];
            f.params = open.ir_params;
            f.results = open.ir_results;
            f.locals = open.ir_locals;
            f.body = body;
        }
    }


}

pub fn zero_const_expr(ty: NjTy) -> Expr {
    let val = match ty {
        NjTy::I8 | NjTy::U8 | NjTy::I16 | NjTy::U16 | NjTy::I32 | NjTy::U32 => ConstVal::I32(0),
        NjTy::I64 | NjTy::U64 | NjTy::Ptr => ConstVal::I64(0),
        NjTy::F32 => ConstVal::F32(0),
        NjTy::F64 => ConstVal::F64(0),
        NjTy::V128 => ConstVal::V128([0; 16]),
    };
    Expr::Const { ty, val }
}

fn mem_type_to_nj_ty(m: MemType) -> NjTy {
    match m {
        MemType::I8 => NjTy::I8,
        MemType::U8 => NjTy::U8,
        MemType::I16 => NjTy::I16,
        MemType::U16 => NjTy::U16,
        MemType::I32 => NjTy::I32,
        MemType::I64 => NjTy::I64,
        MemType::F32 => NjTy::F32,
        MemType::F64 => NjTy::F64,
        MemType::Ptr => NjTy::Ptr,
        MemType::V128 => NjTy::V128,
    }
}

fn infer_expr_ty(e: &Expr, params: &[NjTy], locals: &[NjTy], m: &Module) -> Option<NjTy> {
    match e {
        Expr::Const { ty, .. } => Some(*ty),
        Expr::Binary { op, ty, .. } => {
            if matches!(
                op,
                BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
            ) {
                Some(NjTy::I32)
            } else {
                Some(*ty)
            }
        }
        Expr::Unary { ty, .. } => Some(*ty),
        Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => Some(*to),
        Expr::Select { then_val, .. } => infer_expr_ty(then_val, params, locals, m),
        Expr::Load { ty, .. } => Some(mem_type_to_nj_ty(*ty)),
        Expr::LocalGet(idx) => {
            let i = *idx as usize;
            if i < params.len() {
                Some(params[i])
            } else {
                locals.get(i - params.len()).copied()
            }
        }
        Expr::LocalTee { idx, .. } => {
            let i = *idx as usize;
            if i < params.len() {
                Some(params[i])
            } else {
                locals.get(i - params.len()).copied()
            }
        }
        Expr::GlobalGet(idx) => m.globals.get(*idx as usize).map(|g| g.ty.ty),
        Expr::Call { func_idx, .. } => m
            .functions
            .get(*func_idx as usize)
            .and_then(|f| f.results.first().copied()),
        Expr::ExternGlobalAddr(_) | Expr::FuncAddr(_) | Expr::GpuSharedAddr(_) | Expr::LabelAddr(_) => {
            Some(NjTy::Ptr)
        }
        Expr::GpuBuiltin(_) => Some(NjTy::U32),
        _ => None,
    }
}

fn coerce_slot_expr(val: Expr, from: NjTy, to: NjTy) -> Expr {
    if from == to {
        return val;
    }
    let same_bits_float_int = matches!(
        (from, to),
        (NjTy::F32, NjTy::I32 | NjTy::U32)
            | (NjTy::I32 | NjTy::U32, NjTy::F32)
            | (NjTy::F64, NjTy::I64 | NjTy::U64 | NjTy::Ptr)
            | (NjTy::I64 | NjTy::U64 | NjTy::Ptr, NjTy::F64)
    );
    if same_bits_float_int {
        Expr::Bitcast {
            from,
            to,
            val: Box::new(val),
        }
    } else {
        Expr::Convert {
            from,
            to,
            val: Box::new(val),
        }
    }
}

fn expr_const_i64(e: &Expr) -> Option<i64> {
    match e {
        Expr::Const { val: ConstVal::I32(v), .. } => Some(*v as i64),
        Expr::Const { val: ConstVal::I64(v), .. } => Some(*v),
        Expr::Convert { val, .. } | Expr::Bitcast { val, .. } => expr_const_i64(val),
        _ => None,
    }
}

fn expr_frame_offset(e: &Expr, offsets: &HashMap<u32, i64>) -> Option<i64> {
    match e {
        Expr::LocalGet(idx) => offsets.get(idx).copied(),
        Expr::Binary { op: BinaryOp::Add, lhs, rhs, .. } => {
            if let (Some(base), Some(c)) = (expr_frame_offset(lhs, offsets), expr_const_i64(rhs)) {
                Some(base + c)
            } else if let (Some(c), Some(base)) = (expr_const_i64(lhs), expr_frame_offset(rhs, offsets)) {
                Some(base + c)
            } else {
                None
            }
        }
        Expr::Binary { op: BinaryOp::Sub, lhs, rhs, .. } => {
            if let (Some(base), Some(c)) = (expr_frame_offset(lhs, offsets), expr_const_i64(rhs)) {
                Some(base - c)
            } else {
                None
            }
        }
        Expr::Convert { val, .. } | Expr::Bitcast { val, .. } => expr_frame_offset(val, offsets),
        _ => None,
    }
}

fn scan_expr_for_gpu_and_local_calls(
    expr: &Expr,
    local_callees: &mut Vec<u32>,
    mut func_addrs: Option<&mut Vec<u32>>,
) -> bool {
    match expr {
        Expr::GpuBuiltin(_) | Expr::GpuSharedAddr(_) => true,
        Expr::FuncAddr(fid) => {
            if let Some(addrs) = func_addrs.as_deref_mut() {
                addrs.push(*fid);
            }
            false
        }
        Expr::Const { .. }
        | Expr::LocalGet(_)
        | Expr::GlobalGet(_)
        | Expr::MemorySize
        | Expr::LabelAddr(_)
        | Expr::ExternGlobalAddr(_) => false,
        Expr::Unary { val, .. }
        | Expr::Convert { val, .. }
        | Expr::Bitcast { val, .. }
        | Expr::Load { ptr: val, .. }
        | Expr::LocalTee { val, .. }
        | Expr::MemoryGrow { delta: val }
        | Expr::SimdUnary { val, .. }
        | Expr::SimdSplat { val, .. }
        | Expr::SimdExtractLane { vec: val, .. }
        | Expr::SimdLoadExt { ptr: val, .. } => {
            scan_expr_for_gpu_and_local_calls(val, local_callees, func_addrs)
        }
        Expr::Binary { lhs, rhs, .. }
        | Expr::SimdBinary { lhs, rhs, .. }
        | Expr::SimdShift { vec: lhs, shift: rhs, .. }
        | Expr::SimdReplaceLane { vec: lhs, val: rhs, .. }
        | Expr::SimdShuffle { lhs, rhs, .. }
        | Expr::SimdLoadLane { ptr: lhs, vec: rhs, .. } => {
            let a = scan_expr_for_gpu_and_local_calls(lhs, local_callees, func_addrs.as_deref_mut());
            let b = scan_expr_for_gpu_and_local_calls(rhs, local_callees, func_addrs);
            a | b
        }
        Expr::Select { cond: a, then_val: b, else_val: c }
        | Expr::SimdTernary { a, b, c, .. } => {
            let ha = scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
            let hb = scan_expr_for_gpu_and_local_calls(b, local_callees, func_addrs.as_deref_mut());
            let hc = scan_expr_for_gpu_and_local_calls(c, local_callees, func_addrs);
            ha | hb | hc
        }
        Expr::Call { func_idx, args } => {
            local_callees.push(*func_idx);
            let mut hit = false;
            for a in args {
                hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
            }
            hit
        }
        Expr::CallC { args, .. } => {
            let mut hit = false;
            for a in args {
                hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
            }
            hit
        }
        Expr::CallIndirect { callee, args, .. } | Expr::CallCIndirect { callee, args, .. } => {
            let mut hit =
                scan_expr_for_gpu_and_local_calls(callee, local_callees, func_addrs.as_deref_mut());
            for a in args {
                hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
            }
            hit
        }
    }
}

fn scan_ops_for_gpu_and_local_calls(
    ops: &[Op],
    local_callees: &mut Vec<u32>,
    mut func_addrs: Option<&mut Vec<u32>>,
) -> bool {
    let mut hit = false;
    for op in ops {
        match op {
            Op::GpuBarrier { .. } => hit = true,
            Op::Label { .. }
            | Op::Jmp { .. }
            | Op::StackSave { .. }
            | Op::Unreachable
            | Op::DataDrop { .. }
            | Op::MemorySize
            | Op::Const { .. }
            | Op::Nop => {}
            Op::JmpIf { cond: val, .. }
            | Op::BrTable { index: val, .. }
            | Op::GotoIndirect { target: val }
            | Op::VolatileLoad { ptr: val, .. }
            | Op::Alloca { size: val, .. }
            | Op::StackRestore { ptr: val }
            | Op::Setjmp { buf: val, .. }
            | Op::Yield { val }
            | Op::LocalSet { val, .. }
            | Op::GlobalSet { val, .. }
            | Op::MemoryGrow { delta: val }
            | Op::Drop { val } => {
                hit |= scan_expr_for_gpu_and_local_calls(val, local_callees, func_addrs.as_deref_mut());
            }
            Op::Store { ptr: a, val: b, .. }
            | Op::VolatileStore { ptr: a, val: b, .. }
            | Op::SimdStoreLane { ptr: a, vec: b, .. }
            | Op::OverflowArith { lhs: a, rhs: b, .. }
            | Op::Longjmp { buf: a, val: b } => {
                hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
                hit |= scan_expr_for_gpu_and_local_calls(b, local_callees, func_addrs.as_deref_mut());
            }
            Op::MemoryCopy { dest: a, src: b, len: c }
            | Op::MemoryFill { dest: a, val: b, len: c }
            | Op::MemoryInit { dest: a, src: b, len: c, .. } => {
                hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
                hit |= scan_expr_for_gpu_and_local_calls(b, local_callees, func_addrs.as_deref_mut());
                hit |= scan_expr_for_gpu_and_local_calls(c, local_callees, func_addrs.as_deref_mut());
            }
            Op::Block { body } | Op::Loop { body } | Op::TryTable { body, .. } => {
                hit |= scan_ops_for_gpu_and_local_calls(body, local_callees, func_addrs.as_deref_mut());
            }
            Op::If { cond, then_body, else_body } => {
                hit |= scan_expr_for_gpu_and_local_calls(cond, local_callees, func_addrs.as_deref_mut());
                hit |= scan_ops_for_gpu_and_local_calls(then_body, local_callees, func_addrs.as_deref_mut());
                hit |= scan_ops_for_gpu_and_local_calls(else_body, local_callees, func_addrs.as_deref_mut());
            }
            Op::Switch { scrutinee, cases, default } => {
                hit |= scan_expr_for_gpu_and_local_calls(scrutinee, local_callees, func_addrs.as_deref_mut());
                for (_, body) in cases {
                    hit |= scan_ops_for_gpu_and_local_calls(body, local_callees, func_addrs.as_deref_mut());
                }
                hit |= scan_ops_for_gpu_and_local_calls(default, local_callees, func_addrs.as_deref_mut());
            }
            Op::TypeSwitch { scrutinee, cases } => {
                hit |= scan_expr_for_gpu_and_local_calls(scrutinee, local_callees, func_addrs.as_deref_mut());
                for (_, body) in cases {
                    hit |= scan_ops_for_gpu_and_local_calls(body, local_callees, func_addrs.as_deref_mut());
                }
            }
            Op::Await { channel, fallback } => {
                hit |= scan_expr_for_gpu_and_local_calls(channel, local_callees, func_addrs.as_deref_mut());
                hit |= scan_ops_for_gpu_and_local_calls(fallback, local_callees, func_addrs.as_deref_mut());
            }
            Op::Return { vals } | Op::Throw { args: vals, .. } => {
                for v in vals {
                    hit |= scan_expr_for_gpu_and_local_calls(v, local_callees, func_addrs.as_deref_mut());
                }
            }
            Op::Call { func_idx, args } | Op::ReturnCall { func_idx, args } => {
                local_callees.push(*func_idx);
                for a in args {
                    hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
                }
            }
            Op::ReturnCallC { args, .. } => {
                for a in args {
                    hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
                }
            }
            Op::CallC { args, sret_dst, .. } => {
                for a in args {
                    hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
                }
                if let Some(s) = sret_dst {
                    hit |= scan_expr_for_gpu_and_local_calls(s, local_callees, func_addrs.as_deref_mut());
                }
            }
            Op::CallIndirect { callee, args, .. } | Op::ReturnCallCIndirect { callee, args, .. } => {
                hit |= scan_expr_for_gpu_and_local_calls(callee, local_callees, func_addrs.as_deref_mut());
                for a in args {
                    hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
                }
            }
            Op::CallCIndirect { callee, args, sret_dst, .. } => {
                hit |= scan_expr_for_gpu_and_local_calls(callee, local_callees, func_addrs.as_deref_mut());
                for a in args {
                    hit |= scan_expr_for_gpu_and_local_calls(a, local_callees, func_addrs.as_deref_mut());
                }
                if let Some(s) = sret_dst {
                    hit |= scan_expr_for_gpu_and_local_calls(s, local_callees, func_addrs.as_deref_mut());
                }
            }
            Op::Atomic { ptr, val, replacement, .. } => {
                if let Some(e) = ptr {
                    hit |= scan_expr_for_gpu_and_local_calls(e, local_callees, func_addrs.as_deref_mut());
                }
                if let Some(e) = val {
                    hit |= scan_expr_for_gpu_and_local_calls(e, local_callees, func_addrs.as_deref_mut());
                }
                if let Some(e) = replacement {
                    hit |= scan_expr_for_gpu_and_local_calls(e, local_callees, func_addrs.as_deref_mut());
                }
            }
        }
    }
    hit
}

fn collect_gpu_reachable_funcs(m: &Module) -> BTreeSet<u32> {
    let mut visited = BTreeSet::new();
    let mut queue: Vec<u32> = m.gpu_kernels.iter().map(|k| k.func_idx).collect();
    while let Some(fid) = queue.pop() {
        if !visited.insert(fid) {
            continue;
        }
        let Some(f) = m.functions.get(fid as usize) else {
            continue;
        };
        let mut callees = Vec::new();
        let mut addrs = Vec::new();
        scan_ops_for_gpu_and_local_calls(&f.body, &mut callees, Some(&mut addrs));
        for next in callees.into_iter().chain(addrs) {
            if (next as usize) < m.functions.len() && !visited.contains(&next) {
                queue.push(next);
            }
        }
    }
    visited
}

/// Promote non-escaping `__wcc_frame_*` stack-alloca slots into NJVM-IR locals so GPU
/// kernels never dereference a host-side `ExternGlobalAddr` frame buffer (and recursive
/// device functions automatically save/restore promoted locals on the Shady call stack).
fn promote_gpu_frame_slots(m: &mut Module, gpu_funcs: &BTreeSet<u32>) {
    let frame_gids: BTreeSet<u32> = m
        .extern_globals
        .iter()
        .enumerate()
        .filter(|(_, g)| g.name.starts_with("__wcc_frame_"))
        .map(|(i, _)| i as u32)
        .collect();
    if frame_gids.is_empty() {
        return;
    }

    let m_snapshot = m.clone();
    for (fid_usize, func) in m.functions.iter_mut().enumerate() {
        if !gpu_funcs.contains(&(fid_usize as u32)) {
            continue;
        }
        let frame_loc = match func.body.first() {
            Some(Op::LocalSet {
                idx,
                val: Expr::ExternGlobalAddr(gid),
            }) if frame_gids.contains(gid) => *idx,
            _ => continue,
        };

        // 1. Fixed-point discovery of locals that always hold a constant offset from frame_loc.
        let mut assign_counts: HashMap<u32, usize> = HashMap::new();
        for op in &func.body {
            if let Op::LocalSet { idx, .. } = op {
                *assign_counts.entry(*idx).or_insert(0) += 1;
            }
        }
        let mut offsets: HashMap<u32, i64> = HashMap::new();
        offsets.insert(frame_loc, 0);
        for _ in 0..8 {
            let mut changed = false;
            for op in &func.body {
                if let Op::LocalSet { idx, val } = op {
                    if *idx == frame_loc || assign_counts.get(idx).copied().unwrap_or(0) != 1 {
                        continue;
                    }
                    if !offsets.contains_key(idx) {
                        if let Some(off) = expr_frame_offset(val, &offsets) {
                            offsets.insert(*idx, off);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // 2. Allocate one NJVM-IR local per accessed constant frame byte offset.
        let mut slot_locals: HashMap<i64, (u32, NjTy)> = HashMap::new();
        let param_count = func.params.len() as u32;
        let alloc_slot = |off: i64, ty: NjTy, locals: &mut Vec<NjTy>, map: &mut HashMap<i64, (u32, NjTy)>| -> (u32, NjTy) {
            if let Some(&existing) = map.get(&off) {
                return existing;
            }
            let idx = param_count + (locals.len() as u32);
            locals.push(ty);
            map.insert(off, (idx, ty));
            (idx, ty)
        };

        fn rewrite_expr_loads(
            e: &mut Expr,
            offsets: &HashMap<u32, i64>,
            locals: &mut Vec<NjTy>,
            slot_locals: &mut HashMap<i64, (u32, NjTy)>,
            param_count: u32,
        ) {
            if let Expr::Load { ty, ptr, offset, .. } = e {
                if let Some(base_off) = expr_frame_offset(ptr, offsets) {
                    let eff_off = base_off + (*offset as i64);
                    let load_ty = mem_type_to_nj_ty(*ty);
                    let (slot_idx, slot_ty) = if let Some(&existing) = slot_locals.get(&eff_off) {
                        existing
                    } else {
                        let idx = param_count + (locals.len() as u32);
                        locals.push(load_ty);
                        slot_locals.insert(eff_off, (idx, load_ty));
                        (idx, load_ty)
                    };
                    *e = coerce_slot_expr(Expr::LocalGet(slot_idx), slot_ty, load_ty);
                    return;
                }
            }
            e.visit_operands_mut(&mut |child| {
                rewrite_expr_loads(child, offsets, locals, slot_locals, param_count);
            });
        }

        // Pre-scan all frame-slot offsets and types accessed by Store/Load so MemoryCopy
        // copies exact field offsets (avoiding skipping 4-byte fields packed inside 8-byte spans).
        let mut known_field_tys: HashMap<i64, NjTy> = HashMap::new();
        fn collect_load_offsets(e: &Expr, offsets: &HashMap<u32, i64>, known: &mut HashMap<i64, NjTy>) {
            if let Expr::Load { ty, ptr, offset, .. } = e {
                if let Some(base_off) = expr_frame_offset(ptr, offsets) {
                    known.entry(base_off + (*offset as i64)).or_insert_with(|| mem_type_to_nj_ty(*ty));
                }
            }
            let mut cloned = e.clone();
            cloned.visit_operands_mut(&mut |child| collect_load_offsets(child, offsets, known));
        }
        for op in &func.body {
            if let Op::Store { ty, ptr, offset, .. } = op {
                if let Some(base_off) = expr_frame_offset(ptr, &offsets) {
                    known_field_tys.entry(base_off + (*offset as i64)).or_insert_with(|| mem_type_to_nj_ty(*ty));
                }
            }
            njvm_ir::computed_goto::for_each_expr_mut(&mut op.clone(), &mut |e| {
                collect_load_offsets(e, &offsets, &mut known_field_tys);
            });
        }
        // Propagate known field offsets across MemoryCopy edges (fixed point) for chained copies.
        for _ in 0..4 {
            let mut changed = false;
            for op in &func.body {
                if let Op::MemoryCopy { dest, src, len } = op {
                    if let (Some(d_off), Some(s_off), Some(nbytes)) = (
                        expr_frame_offset(dest, &offsets),
                        expr_frame_offset(src, &offsets),
                        expr_const_i64(len),
                    ) {
                        if nbytes > 0 && nbytes <= 256 {
                            let snapshot: Vec<(i64, NjTy)> = known_field_tys.iter().map(|(&k, &v)| (k, v)).collect();
                            for (k, ty) in snapshot {
                                if k >= s_off && k < s_off + nbytes {
                                    let rel = k - s_off;
                                    if known_field_tys.entry(d_off + rel).or_insert(ty) == &ty {
                                        // already present or inserted
                                    }
                                    if !known_field_tys.contains_key(&(d_off + rel)) {
                                        known_field_tys.insert(d_off + rel, ty);
                                        changed = true;
                                    }
                                }
                                if k >= d_off && k < d_off + nbytes {
                                    let rel = k - d_off;
                                    if !known_field_tys.contains_key(&(s_off + rel)) {
                                        known_field_tys.insert(s_off + rel, ty);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // First pass: rewrite all Store and Load operations targeting known frame offsets.
        let mut new_body = Vec::with_capacity(func.body.len());
        for (i, mut op) in func.body.drain(..).enumerate() {
            if i == 0 {
                // Drop the initial frame_loc = ExternGlobalAddr(__wcc_frame_*)
                continue;
            }
            if let Op::LocalSet { idx, .. } = &op {
                if *idx != frame_loc && offsets.contains_key(idx) {
                    // Derived frame-pointer local; drop its definition (all uses rewritten below).
                    continue;
                }
            }
            if let Op::MemoryCopy { dest, src, len } = &op {
                if let (Some(d_off), Some(s_off), Some(nbytes)) = (
                    expr_frame_offset(dest, &offsets),
                    expr_frame_offset(src, &offsets),
                    expr_const_i64(len),
                ) {
                    if nbytes >= 0 && nbytes <= 256 {
                        let mut rels: Vec<(i64, NjTy)> = Vec::new();
                        for (&k, &ty) in &known_field_tys {
                            if k >= s_off && k < s_off + nbytes {
                                rels.push((k - s_off, ty));
                            } else if k >= d_off && k < d_off + nbytes {
                                rels.push((k - d_off, ty));
                            }
                        }
                        rels.sort_by_key(|&(r, _)| r);
                        rels.dedup_by_key(|(r, _)| *r);
                        if rels.is_empty() {
                            let mut off = 0i64;
                            while off < nbytes {
                                let step = if off + 8 <= nbytes { 8 } else if off + 4 <= nbytes { 4 } else { 1 };
                                let ty = match step { 8 => NjTy::I64, 4 => NjTy::I32, _ => NjTy::U8 };
                                rels.push((off, ty));
                                off += step;
                            }
                        }
                        for (rel, ty) in rels {
                            let (src_idx, src_ty) = alloc_slot(s_off + rel, ty, &mut func.locals, &mut slot_locals);
                            let (dst_idx, dst_ty) = alloc_slot(d_off + rel, src_ty, &mut func.locals, &mut slot_locals);
                            new_body.push(Op::LocalSet {
                                idx: dst_idx,
                                val: coerce_slot_expr(Expr::LocalGet(src_idx), src_ty, dst_ty),
                            });
                        }
                        continue;
                    }
                }
            }
            if let Op::Store { ty, ptr, mut val, offset, align } = op {
                rewrite_expr_loads(&mut val, &offsets, &mut func.locals, &mut slot_locals, param_count);
                if let Some(base_off) = expr_frame_offset(&ptr, &offsets) {
                    let eff_off = base_off + (offset as i64);
                    let store_ty = mem_type_to_nj_ty(ty);
                    let val_ty = infer_expr_ty(&val, &func.params, &func.locals, &m_snapshot)
                        .unwrap_or(store_ty);
                    let (slot_idx, slot_ty) = alloc_slot(eff_off, store_ty, &mut func.locals, &mut slot_locals);
                    new_body.push(Op::LocalSet {
                        idx: slot_idx,
                        val: coerce_slot_expr(val, val_ty, slot_ty),
                    });
                } else {
                    let mut ptr_mut = ptr;
                    rewrite_expr_loads(&mut ptr_mut, &offsets, &mut func.locals, &mut slot_locals, param_count);
                    new_body.push(Op::Store { ty, ptr: ptr_mut, val, offset, align });
                }
                continue;
            }
            njvm_ir::computed_goto::for_each_expr_mut(&mut op, &mut |e| {
                rewrite_expr_loads(e, &offsets, &mut func.locals, &mut slot_locals, param_count);
            });
            new_body.push(op);
        }
        // Guard against escaping frame pointers (e.g. taking &mut of a local stack slot and
        // passing it to a non-inlined GPU callee), which would otherwise read a zeroed local.
        let mut escaped_frame_local = None;
        fn check_escaped(e: &mut Expr, offsets: &HashMap<u32, i64>, out: &mut Option<u32>) {
            if out.is_some() {
                return;
            }
            if let Expr::LocalGet(idx) | Expr::LocalTee { idx, .. } = e {
                if offsets.contains_key(idx) {
                    *out = Some(*idx);
                    return;
                }
            }
            e.visit_operands_mut(&mut |child| check_escaped(child, offsets, out));
        }
        for op in &new_body {
            njvm_ir::computed_goto::for_each_expr_mut(&mut op.clone(), &mut |e| {
                check_escaped(e, &offsets, &mut escaped_frame_local);
            });
            if let Some(bad_idx) = escaped_frame_local {
                panic!(
                    "cg_njvm: escaping stack/frame pointer (local {bad_idx}) in GPU function; pass values/Buffer/BufferMut by value or inline the callee"
                );
            }
        }
        func.body = new_body;
    }
}
