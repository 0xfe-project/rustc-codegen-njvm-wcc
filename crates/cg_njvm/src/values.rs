use std::collections::{BTreeMap, BTreeSet};
use njvm_ir::{Op, Type as NjTy};
use crate::types::TypeRef;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueRef(pub u32);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BasicBlockId {
    pub func_idx: u32,
    pub label_id: u32,
}

#[derive(Clone, Debug)]
pub enum ValKind {
    Local { local_idx: u32, nj_ty: NjTy },
    FramePtr { frame_offset: u32 },
    FrameAgg { frame_offset: u32, size: u32 },
    IntConst(u128),
    FloatConst(f64),
    Zero,
    SymbolAddr { name: String, offset: i64, is_tls: bool },
    FuncRef { name: String, sig: TypeRef, is_local: bool },
    ConstBytes(Vec<u8>),
    ConstAggregate(Vec<ValueRef>),
}

#[derive(Clone, Debug)]
pub struct ValInfo {
    pub kind: ValKind,
    pub ty: TypeRef,
}

#[derive(Debug, Default)]
pub struct ValStore {
    vals: Vec<ValInfo>,
}

impl ValStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alloc(&mut self, kind: ValKind, ty: TypeRef) -> ValueRef {
        let id = ValueRef(self.vals.len() as u32);
        self.vals.push(ValInfo { kind, ty });
        id
    }

    pub fn get(&self, v: ValueRef) -> &ValInfo {
        &self.vals[v.0 as usize]
    }

    pub fn ty(&self, v: ValueRef) -> TypeRef {
        self.vals[v.0 as usize].ty
    }

    pub fn as_u64(&self, v: ValueRef) -> Option<u64> {
        match &self.vals[v.0 as usize].kind {
            ValKind::IntConst(x) => Some(*x as u64),
            ValKind::Zero => Some(0),
            _ => None,
        }
    }

    pub fn as_u128(&self, v: ValueRef, _sign_ext: bool) -> Option<u128> {
        match &self.vals[v.0 as usize].kind {
            ValKind::IntConst(x) => Some(*x),
            ValKind::Zero => Some(0),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct OpenBlock {
    pub label_id: u32,
    pub ops: Vec<Op>,
    pub terminated: bool,
}

#[derive(Debug)]
pub struct OpenFunction {
    pub name: String,
    pub func_idx: u32,
    pub sig: TypeRef,
    pub ret_ty: TypeRef,
    pub param_types: Vec<TypeRef>,
    pub has_agg_ret: bool,
    pub agg_param_indices: BTreeSet<usize>,
    pub ir_params: Vec<NjTy>,
    pub ir_results: Vec<NjTy>,
    pub ir_locals: Vec<NjTy>,
    pub frame_local: Option<u32>,
    pub frame_bytes: u32,
    pub blocks: BTreeMap<u32, OpenBlock>,
    pub next_bb: u32,
    pub is_variadic: bool,
    pub is_weak: bool,
    pub is_local: bool,
}

impl OpenFunction {
    pub fn alloc_local(&mut self, ty: NjTy) -> u32 {
        let idx = (self.ir_params.len() + self.ir_locals.len()) as u32;
        self.ir_locals.push(ty);
        idx
    }

    pub fn ensure_frame_local(&mut self) -> u32 {
        if let Some(idx) = self.frame_local {
            return idx;
        }
        let idx = self.alloc_local(NjTy::Ptr);
        self.frame_local = Some(idx);
        idx
    }

    pub fn alloc_frame(&mut self, size: u32, align: u32) -> (u32, u32) {
        let fl = self.ensure_frame_local();
        let a = align.max(1).next_power_of_two();
        let off = (self.frame_bytes + a - 1) & !(a - 1);
        let alloc_sz = size.max(1);
        self.frame_bytes = off + alloc_sz;
        (fl, off)
    }

    pub fn append_block(&mut self) -> BasicBlockId {
        let id = self.next_bb;
        self.next_bb += 1;
        self.blocks.insert(id, OpenBlock {
            label_id: id,
            ops: Vec::new(),
            terminated: false,
        });
        BasicBlockId { func_idx: self.func_idx, label_id: id }
    }

    pub fn emit(&mut self, bb: BasicBlockId, op: Op) {
        if let Some(b) = self.blocks.get_mut(&bb.label_id) {
            if !b.terminated {
                b.ops.push(op);
            }
        }
    }

    pub fn terminate(&mut self, bb: BasicBlockId, op: Op) {
        if let Some(b) = self.blocks.get_mut(&bb.label_id) {
            if !b.terminated {
                b.ops.push(op);
                b.terminated = true;
            }
        }
    }
}
