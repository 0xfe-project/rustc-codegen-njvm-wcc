use std::cell::RefCell;

use njvm_ir::{AbiType, CallCSig};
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
        {
            let types = self.types.borrow();
            self.module
                .borrow_mut()
                .declare_local_fn(symbol_name, fn_ty, &types, is_local, is_weak);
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
