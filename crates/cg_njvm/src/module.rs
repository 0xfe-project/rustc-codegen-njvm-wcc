use std::collections::HashMap;
use njvm_ir::{
    AbiType, CallCSig, ConstVal, DataSegment, Export, ExportKind, ExternFunc, Function, Global,
    GlobalType, InitExpr, MemoryType, Module, SegmentMode, TargetLayout, Type,
};

/// In-memory NJVM module accumulated for one Rust codegen unit.
pub struct NjvmModule {
    pub name: String,
    pub ir: Module,
    pub func_map: HashMap<String, u32>,
    pub extern_func_map: HashMap<String, u32>,
    pub rodata_bytes: Vec<u8>,
    pub has_image_memory: bool,
}

pub const IMAGE_STACK_TOP: u32 = 65536;
pub const IMAGE_DATA_BASE: u32 = 65536;

impl NjvmModule {
    pub fn new(name: String, portable: bool) -> Self {
        let mut ir = Module::new();
        ir.target_layout = if portable {
            TargetLayout::portable64()
        } else {
            TargetLayout::linux_x86_64()
        };
        Self {
            name,
            ir,
            func_map: HashMap::new(),
            extern_func_map: HashMap::new(),
            rodata_bytes: Vec::new(),
            has_image_memory: false,
        }
    }

    pub fn ensure_image(&mut self) {
        if self.has_image_memory {
            return;
        }
        self.has_image_memory = true;
        self.ir.globals.push(Global {
            ty: GlobalType { ty: Type::Ptr, mutable: true },
            init: InitExpr::Const(ConstVal::I64(IMAGE_STACK_TOP as i64)),
        });
        self.ir.globals.push(Global {
            ty: GlobalType { ty: Type::Ptr, mutable: false },
            init: InitExpr::Const(ConstVal::I64(0)),
        });
        self.ir.stack_pointer = Some(0);
    }

    pub fn intern_data(&mut self, bytes: &[u8]) -> u32 {
        self.ensure_image();
        let align = 8usize;
        let pad = (align - (self.rodata_bytes.len() % align)) % align;
        self.rodata_bytes.resize(self.rodata_bytes.len() + pad, 0);
        let off = IMAGE_DATA_BASE + self.rodata_bytes.len() as u32;
        self.rodata_bytes.extend_from_slice(bytes);
        off
    }

    pub fn intern_extern_func(
        &mut self,
        name: &str,
        params: Vec<AbiType>,
        ret: AbiType,
        fixed_args: Option<u32>,
    ) -> u32 {
        if let Some(&idx) = self.extern_func_map.get(name) {
            return idx;
        }
        let sig_idx = self.ir.call_c_sigs.len() as u32;
        self.ir.call_c_sigs.push(CallCSig { params, ret, fixed_args });
        let ext_idx = self.ir.extern_funcs.len() as u32;
        self.ir.extern_funcs.push(ExternFunc { name: name.to_string(), sig: sig_idx });
        self.extern_func_map.insert(name.to_string(), ext_idx);
        ext_idx
    }

    pub fn declare_func(&mut self, name: &str, params: Vec<Type>, results: Vec<Type>, export: bool) -> u32 {
        if let Some(&idx) = self.func_map.get(name) {
            return idx;
        }
        let idx = self.ir.functions.len() as u32;
        self.ir.functions.push(Function {
            params,
            results,
            locals: Vec::new(),
            body: Vec::new(),
        });
        self.func_map.insert(name.to_string(), idx);
        if export {
            self.ir.exports.push(Export {
                name: name.to_string(),
                kind: ExportKind::Function,
                index: idx,
            });
        }
        idx
    }

    pub fn finalize_image(&mut self) {
        if !self.has_image_memory {
            return;
        }
        let total = IMAGE_DATA_BASE as usize + self.rodata_bytes.len();
        let pages = ((total + 65535) / 65536).max(2) as u32;
        self.ir.memories.push(MemoryType { min: pages, max: Some(pages), shared: false });
        if !self.rodata_bytes.is_empty() {
            self.ir.data.push(DataSegment {
                mode: SegmentMode::Active {
                    index: 0,
                    offset: InitExpr::Const(ConstVal::I32(IMAGE_DATA_BASE as i32)),
                },
                bytes: std::mem::take(&mut self.rodata_bytes),
            });
        }
    }
}

pub struct NjvmModuleBuffer(pub Vec<u8>);

impl rustc_codegen_ssa::traits::ModuleBufferMethods for NjvmModuleBuffer {
    fn data(&self) -> &[u8] { &self.0 }
}