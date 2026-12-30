use std::cell::RefCell;

use njvm_ir::{AbiType, CallCSig, Type as NjTy};
use rustc_codegen_ssa::traits::*;
use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::mono::{CodegenUnit, Visibility};
use rustc_middle::ty::layout::{
    FnAbiError, FnAbiOfHelpers, FnAbiRequest, HasTypingEnv, LayoutError, LayoutOfHelpers,
};
use rustc_middle::ty::{self, ExistentialTraitRef, Instance, Ty, TyCtxt};
use rustc_session::Session;
use rustc_span::Span;

use crate::module::NjvmModule;
use crate::types::{NjTypeKind, TypeRef, TypeStore};
use crate::values::{BasicBlockId, ValKind, ValStore, ValueRef};

#[derive(Clone, Debug)]
pub struct NjFunclet;

#[derive(Copy, Clone, Debug)]
pub struct DebugLoc;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DebugScope;

#[derive(Copy, Clone, Debug)]
pub struct DebugVar;

pub(crate) struct CodegenCx<'tcx> {
    pub tcx: TyCtxt<'tcx>,
    pub codegen_unit: &'tcx CodegenUnit<'tcx>,
    pub types: RefCell<TypeStore>,
    pub values: RefCell<ValStore>,
    pub module: RefCell<NjvmModule>,
    pub instances: RefCell<FxHashMap<Instance<'tcx>, ValueRef>>,
    pub vtables_cache: RefCell<FxHashMap<(Ty<'tcx>, Option<ExistentialTraitRef<'tcx>>), ValueRef>>,
    pub statics_cache: RefCell<FxHashMap<DefId, ValueRef>>,
    pub eh_personality: RefCell<Option<ValueRef>>,
}

impl<'tcx> CodegenCx<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>, codegen_unit: &'tcx CodegenUnit<'tcx>, name: &str, portable: bool) -> Self {
        Self {
            tcx,
            codegen_unit,
            types: RefCell::new(TypeStore::new()),
            values: RefCell::new(ValStore::new()),
            module: RefCell::new(NjvmModule::new(name.to_string(), portable)),
            instances: RefCell::new(FxHashMap::default()),
            vtables_cache: RefCell::new(FxHashMap::default()),
            statics_cache: RefCell::new(FxHashMap::default()),
            eh_personality: RefCell::new(None),
        }
    }

    pub fn intern_type(&self, kind: NjTypeKind) -> TypeRef {
        self.types.borrow_mut().intern(kind)
    }

    pub fn alloc_val(&self, kind: ValKind, ty: TypeRef) -> ValueRef {
        self.values.borrow_mut().alloc(kind, ty)
    }

    /// Parse `.njvm.gpu.kernel.XxYxZ` link_section into `[x, y, z]`.
    pub fn parse_gpu_kernel_section(sec: &str) -> Option<[u32; 3]> {
        let rest = sec.strip_prefix(".njvm.gpu.kernel.")?;
        let mut parts = rest.split('x');
        let x: u32 = parts.next()?.parse().ok()?;
        let y: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
        let z: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
        Some([x.max(1), y.max(1), z.max(1)])
    }

    /// Check if a static has `.njvm.gpu.shared` link_section and register it as a GpuSharedVar.
    pub fn maybe_register_gpu_shared_static(&self, def_id: DefId, symbol_name: &str) -> bool {
        let attrs = self.tcx.codegen_fn_attrs(def_id);
        let Some(sec) = attrs.link_section else {
            return false;
        };
        if !sec.as_str().starts_with(".njvm.gpu.shared") {
            return false;
        }
        if self.module.borrow().gpu_shared_map.contains_key(symbol_name) {
            return true;
        }
        let mut ty = self.tcx.normalize_erasing_regions(
            self.typing_env(),
            self.tcx.type_of(def_id).instantiate_identity(),
        );
        let total_layout = self.tcx.layout_of(self.typing_env().as_query_input(ty)).ok();
        let align = total_layout.map_or(4, |l| l.align.bytes() as u32).max(1);
        let total_bytes = total_layout.map_or(4, |l| l.size.bytes() as u32).max(1);

        // Peel wrapper ADTs (SharedArray -> UnsafeCell -> MaybeUninit -> ManuallyDrop -> [T; N]).
        for _ in 0..8 {
            match ty.kind() {
                ty::Adt(adt_def, args) => {
                    let mut next_ty = None;
                    for field in adt_def.all_fields() {
                        let fty = self.tcx.normalize_erasing_regions(
                            self.typing_env(),
                            field.ty(self.tcx, *args),
                        );
                        let is_zst = self
                            .tcx
                            .layout_of(self.typing_env().as_query_input(fty))
                            .map(|l| l.is_zst())
                            .unwrap_or(false);
                        if !is_zst {
                            next_ty = Some(fty);
                            break;
                        }
                    }
                    if let Some(nt) = next_ty {
                        ty = nt;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }

        let (elem_ty, elem_count) = match ty.kind() {
            ty::Array(elem, len_const) => {
                let count = len_const.try_to_target_usize(self.tcx).unwrap_or(1) as u32;
                let et = rust_scalar_to_njvm_ty(*elem).unwrap_or(NjTy::U32);
                (et, count.max(1))
            }
            _ => {
                if let Some(et) = rust_scalar_to_njvm_ty(ty) {
                    (et, 1)
                } else {
                    (NjTy::U32, total_bytes.div_ceil(4).max(1))
                }
            }
        };

        self.module
            .borrow_mut()
            .register_gpu_shared_var(symbol_name, elem_ty, elem_count, align);
        true
    }

    pub fn call_c_sig_from_fn_ty(&self, fn_ty: TypeRef, fixed_args: Option<u32>) -> CallCSig {
        let types = self.types.borrow();
        let mut module = self.module.borrow_mut();
        match types.get(fn_ty) {
            NjTypeKind::Func { ret, args, variadic } => {
                let abi_ret = types.to_abi_type(*ret, &mut module.ir.abi_structs);
                let abi_params: Vec<AbiType> = args
                    .iter()
                    .filter_map(|&a| {
                        let at = types.to_abi_type(a, &mut module.ir.abi_structs);
                        if at == AbiType::Void { None } else { Some(at) }
                    })
                    .collect();
                let fa = fixed_args.or_else(|| if *variadic { Some(abi_params.len() as u32) } else { None });
                CallCSig { params: abi_params, ret: abi_ret, fixed_args: fa }
            }
            _ => CallCSig { params: vec![], ret: AbiType::Void, fixed_args: None },
        }
    }
}

impl<'tcx> BackendTypes for CodegenCx<'tcx> {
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

impl<'tcx> rustc_middle::ty::layout::HasTyCtxt<'tcx> for CodegenCx<'tcx> {
    fn tcx(&self) -> TyCtxt<'tcx> {
        self.tcx
    }
}

impl<'tcx> HasTypingEnv<'tcx> for CodegenCx<'tcx> {
    fn typing_env(&self) -> ty::TypingEnv<'tcx> {
        ty::TypingEnv::fully_monomorphized()
    }
}

impl<'tcx> rustc_abi::HasDataLayout for CodegenCx<'tcx> {
    fn data_layout(&self) -> &rustc_abi::TargetDataLayout {
        &self.tcx.data_layout
    }
}

impl<'tcx> LayoutOfHelpers<'tcx> for CodegenCx<'tcx> {
    fn handle_layout_err(&self, err: LayoutError<'tcx>, span: Span, ty: Ty<'tcx>) -> ! {
        self.tcx.dcx().span_fatal(span, format!("layout_of failed for {ty}: {err:?}"))
    }
}

impl<'tcx> FnAbiOfHelpers<'tcx> for CodegenCx<'tcx> {
    fn handle_fn_abi_err(
        &self,
        err: FnAbiError<'tcx>,
        span: Span,
        fn_abi_request: FnAbiRequest<'tcx>,
    ) -> ! {
        self.tcx.dcx().span_fatal(span, format!("fn_abi_of failed for {fn_abi_request:?}: {err:?}"))
    }
}

impl<'tcx> MiscCodegenMethods<'tcx> for CodegenCx<'tcx> {
    fn vtables(&self) -> &RefCell<FxHashMap<(Ty<'tcx>, Option<ExistentialTraitRef<'tcx>>), ValueRef>> {
        &self.vtables_cache
    }

    fn get_fn(&self, instance: Instance<'tcx>) -> ValueRef {
        if let Some(&v) = self.instances.borrow().get(&instance) {
            return v;
        }
        let sym = self.tcx.symbol_name(instance).name.to_string();
        let fn_abi = self.fn_abi_of_instance(instance, ty::List::empty());
        let fn_ty = crate::types::fn_abi_to_type(self, fn_abi);
        let is_local = self.module.borrow().local_funcs.contains_key(&sym);
        let ptr_ty = self.type_ptr();
        let val = self.alloc_val(ValKind::FuncRef { name: sym, sig: fn_ty, is_local }, ptr_ty);
        self.instances.borrow_mut().insert(instance, val);
        val
    }

    fn get_fn_addr(&self, instance: Instance<'tcx>, _schema: Option<&rustc_session::PointerAuthSchema>) -> ValueRef {
        self.get_fn(instance)
    }

    fn eh_personality(&self) -> ValueRef {
        if let Some(v) = *self.eh_personality.borrow() {
            return v;
        }
        let sig = self.type_func(&[], self.type_i32());
        let v = self.alloc_val(
            ValKind::FuncRef {
                name: "rust_eh_personality".to_string(),
                sig,
                is_local: false,
            },
            self.type_ptr(),
        );
        *self.eh_personality.borrow_mut() = Some(v);
        v
    }

    fn sess(&self) -> &Session {
        self.tcx.sess
    }

    fn set_frame_pointer_type(&self, _llfn: ValueRef) {}
    fn apply_target_cpu_attr(&self, _llfn: ValueRef) {}

    fn declare_c_main(&self, _fn_type: TypeRef) -> Option<ValueRef> {
        let i32_ty = self.intern_type(NjTypeKind::Int { bits: 32, signed: true });
        let ptr_ty = self.type_ptr();
        let sig = self.intern_type(NjTypeKind::Func {
            ret: i32_ty,
            args: vec![i32_ty, ptr_ty],
            variadic: false,
        });
        {
            let types = self.types.borrow();
            self.module.borrow_mut().declare_local_fn("main", sig, &types, false, false);
        }
        Some(self.alloc_val(
            ValKind::FuncRef { name: "main".to_string(), sig, is_local: true },
            ptr_ty,
        ))
    }

    fn intrinsic_call_expects_place_always(&self, _name: rustc_span::Symbol) -> bool {
        true
    }
}

impl<'tcx> PreDefineCodegenMethods<'tcx> for CodegenCx<'tcx> {
    fn predefine_static(
        &mut self,
        def_id: DefId,
        _linkage: rustc_attr_ir::Linkage,
        _visibility: Visibility,
        symbol_name: &str,
    ) {
        self.maybe_register_gpu_shared_static(def_id, symbol_name);
        let is_tls = self.tcx.is_thread_local_static(def_id);
        let v = self.alloc_val(
            ValKind::SymbolAddr {
                name: symbol_name.to_string(),
                offset: 0,
                is_tls,
            },
            self.type_ptr(),
        );
        self.statics_cache.borrow_mut().insert(def_id, v);
    }

    fn predefine_fn(
        &mut self,
        instance: Instance<'tcx>,
        linkage: rustc_attr_ir::Linkage,
        _visibility: Visibility,
        symbol_name: &str,
    ) {
        let fn_abi = self.fn_abi_of_instance(instance, ty::List::empty());
        let fn_ty = crate::types::fn_abi_to_type(self, fn_abi);
        let is_local = matches!(linkage, rustc_attr_ir::Linkage::Internal);
        let is_weak = matches!(
            linkage,
            rustc_attr_ir::Linkage::LinkOnceAny
                | rustc_attr_ir::Linkage::LinkOnceODR
                | rustc_attr_ir::Linkage::WeakAny
                | rustc_attr_ir::Linkage::WeakODR
        );
        let func_idx = {
            let types = self.types.borrow();
            self.module
                .borrow_mut()
                .declare_local_fn(symbol_name, fn_ty, &types, is_local, is_weak)
        };
        if let Some(sec) = self.tcx.codegen_fn_attrs(instance.def_id()).link_section {
            if let Some(wg) = Self::parse_gpu_kernel_section(sec.as_str()) {
                self.module
                    .borrow_mut()
                    .register_gpu_kernel(func_idx, symbol_name, wg);
            }
        }
        let val = self.alloc_val(
            ValKind::FuncRef {
                name: symbol_name.to_string(),
                sig: fn_ty,
                is_local: true,
            },
            self.type_ptr(),
        );
        self.instances.borrow_mut().insert(instance, val);
    }
}

impl<'tcx> DebugInfoCodegenMethods<'tcx> for CodegenCx<'tcx> {
    fn create_vtable_debuginfo(
        &self,
        _ty: Ty<'tcx>,
        _trait_ref: Option<ExistentialTraitRef<'tcx>>,
        _vtable: ValueRef,
    ) {
    }
}

impl<'tcx> AsmCodegenMethods<'tcx> for CodegenCx<'tcx> {
    fn codegen_global_asm(
        &mut self,
        _template: &[rustc_ast::InlineAsmTemplatePiece],
        _operands: &[GlobalAsmOperandRef<'tcx>],
        _options: rustc_ast::InlineAsmOptions,
        _line_spans: &[Span],
        _extra_rust_target_features: &[String],
    ) {
        self.tcx.dcx().warn("global_asm! is not yet supported by cg_njvm");
    }

    fn mangled_name(&self, instance: Instance<'tcx>) -> String {
        self.tcx.symbol_name(instance).name.to_string()
    }
}

fn rust_scalar_to_njvm_ty<'tcx>(ty: Ty<'tcx>) -> Option<NjTy> {
    match ty.kind() {
        ty::Bool => Some(NjTy::U8),
        ty::Int(i) => Some(match i {
            ty::IntTy::I8 => NjTy::I8,
            ty::IntTy::I16 => NjTy::I16,
            ty::IntTy::I32 => NjTy::I32,
            ty::IntTy::I64 | ty::IntTy::Isize => NjTy::I64,
            ty::IntTy::I128 => return None,
        }),
        ty::Uint(u) => Some(match u {
            ty::UintTy::U8 => NjTy::U8,
            ty::UintTy::U16 => NjTy::U16,
            ty::UintTy::U32 => NjTy::U32,
            ty::UintTy::U64 | ty::UintTy::Usize => NjTy::U64,
            ty::UintTy::U128 => return None,
        }),
        ty::Float(f) => Some(match f {
            ty::FloatTy::F32 => NjTy::F32,
            ty::FloatTy::F64 => NjTy::F64,
            _ => return None,
        }),
        ty::RawPtr(..) | ty::Ref(..) | ty::FnPtr(..) => Some(NjTy::Ptr),
        _ => None,
    }
}
