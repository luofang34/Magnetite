//! Calls of functions that are not named where they are called: through a function pointer,
//! or through the vtable of a trait object.
//!
//! A `MiniIR v2` call names its callee. So a function whose address is taken gets a number,
//! which is what a pointer to it holds, and a call through a pointer is a call of a
//! generated function that compares the number with that of each function of the module
//! the call could mean, and calls the one that matches. A number none of them has is a trap.
//!
//! A vtable gets a number the same way and has no bytes: a call through slot `n` of the
//! vtables of a trait compares the number with that of each of them. The function in a slot
//! no call in the module reads is never called, need not be supported, and is not part of
//! the module.

use std::collections::{HashMap, HashSet};

use magnetite_ir_v2::{BinOpV2, BlockV2, FunctionV2, InstrV2, IntTy, MemWidth, TermV2};
use rustc_hir::def_id::DefId;
use rustc_middle::mir::interpret::{AllocId, GlobalAlloc, Scalar};
use rustc_middle::mir::visit::Visitor;
use rustc_middle::mir::{ConstOperand, ConstValue, Location};
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::{self, Instance, Ty, TyCtxt, TyKind};

use super::{mono_in, param_leaf_count};

/// What a function body does with functions besides calling them by name.
#[derive(Default)]
pub(super) struct Indirect<'tcx> {
    /// The functions whose address it takes.
    pub taken: Vec<Instance<'tcx>>,
    /// The vtables it mentions, each with the trait of its trait object.
    pub vtables: Vec<(AllocId, Option<DefId>)>,
    /// What those vtables hold: the vtable, the slot, the function.
    pub slots: Vec<(AllocId, usize, Instance<'tcx>)>,
    /// The vtable slots it calls: the trait of the trait object, the slot.
    pub called: Vec<(Option<DefId>, usize)>,
    /// Whether it calls through a pointer or a vtable.
    pub calls: bool,
    seen: HashSet<AllocId>,
}

/// The trait a trait object type is named after, if `ty` is one: `None` inside for a trait
/// object of marker traits alone.
pub(super) fn dyn_trait(ty: Ty<'_>) -> Option<Option<DefId>> {
    match ty.kind() {
        TyKind::Dynamic(preds, ..) => Some(preds.principal_def_id()),
        _ => None,
    }
}

/// The function a pointer made from a value of type `from` points to.
pub(super) fn reified<'tcx>(
    tcx: TyCtxt<'tcx>,
    coercion: PointerCoercion,
    from: Ty<'tcx>,
) -> Option<Instance<'tcx>> {
    let typing_env = ty::TypingEnv::fully_monomorphized();
    match (coercion, *from.kind()) {
        (PointerCoercion::ReifyFnPointer(_), TyKind::FnDef(def_id, args)) => {
            Instance::resolve_for_fn_ptr(tcx, typing_env, def_id, args.no_bound_vars()?)
        }
        (PointerCoercion::ClosureFnPointer(_), TyKind::Closure(def_id, args)) => Some(
            Instance::resolve_closure(tcx, def_id, args, ty::ClosureKind::FnOnce),
        ),
        _ => None,
    }
}

/// The vtable a pointer to a `from` gets when it becomes a pointer to the trait object
/// `to`, and the trait of `to`.
pub(super) fn vtable_for<'tcx>(
    tcx: TyCtxt<'tcx>,
    from: Ty<'tcx>,
    to: Ty<'tcx>,
) -> Option<(AllocId, Option<DefId>)> {
    let TyKind::Dynamic(preds, ..) = to.kind() else {
        return None;
    };
    if !from.is_sized(tcx, ty::TypingEnv::fully_monomorphized()) {
        return None;
    }
    let principal = preds
        .principal()
        .map(|p| tcx.instantiate_bound_regions_with_erased(p));
    Some((
        tcx.vtable_allocation((from, principal)),
        preds.principal_def_id(),
    ))
}

/// The allocation a pointer to vtable `id` stands for, and the trait of its trait object.
pub(super) fn vtable_alloc(tcx: TyCtxt<'_>, id: AllocId) -> Option<(AllocId, Option<DefId>)> {
    let GlobalAlloc::VTable(ty, preds) = tcx.global_alloc(id) else {
        return None;
    };
    let principal = preds
        .principal()
        .map(|p| tcx.instantiate_bound_regions_with_erased(p));
    Some((
        tcx.vtable_allocation((ty, principal)),
        preds.principal_def_id(),
    ))
}

impl<'tcx> Indirect<'tcx> {
    /// Take in a vtable of trait `of`.
    pub fn vtable(&mut self, tcx: TyCtxt<'tcx>, id: AllocId, of: Option<DefId>) {
        if !self.seen.insert(id) {
            return;
        }
        self.vtables.push((id, of));
        let GlobalAlloc::Memory(alloc) = tcx.global_alloc(id) else {
            return;
        };
        for &(at, prov) in alloc.inner().provenance().ptrs().iter() {
            // Whatever else a slot points to is the vtable of a supertrait, which only a
            // cast between trait objects reaches.
            if let GlobalAlloc::Function { instance } = tcx.global_alloc(prov.alloc_id()) {
                self.slots.push((id, at.bytes() as usize / 4, instance));
            }
        }
    }

    /// Take in allocation `id` and all it points to.
    pub fn alloc(&mut self, tcx: TyCtxt<'tcx>, id: AllocId) {
        if self.seen.contains(&id) {
            return;
        }
        let alloc = match tcx.global_alloc(id) {
            GlobalAlloc::Memory(alloc) => alloc,
            GlobalAlloc::Static(def_id) => {
                // A static that can change is refused where it is used.
                match tcx.eval_static_initializer(def_id) {
                    Ok(alloc) if !tcx.is_mutable_static(def_id) => alloc,
                    _ => return,
                }
            }
            GlobalAlloc::Function { instance } => {
                self.seen.insert(id);
                self.taken.push(instance);
                return;
            }
            GlobalAlloc::VTable(..) => {
                let (vtable, of) = vtable_alloc(tcx, id).expect("a vtable");
                self.vtable(tcx, vtable, of);
                return;
            }
            GlobalAlloc::TypeId { .. } => return,
        };
        self.seen.insert(id);
        for &(_, prov) in alloc.inner().provenance().ptrs().iter() {
            self.alloc(tcx, prov.alloc_id());
        }
    }
}

/// Takes in the allocations the constants of a body point to.
pub(super) struct ConstAllocs<'a, 'tcx> {
    pub tcx: TyCtxt<'tcx>,
    pub instance: Instance<'tcx>,
    pub found: &'a mut Indirect<'tcx>,
}

impl<'tcx> Visitor<'tcx> for ConstAllocs<'_, 'tcx> {
    fn visit_const_operand(&mut self, constant: &ConstOperand<'tcx>, _: Location) {
        let konst = mono_in(self.tcx, self.instance, constant.const_);
        let typing_env = ty::TypingEnv::fully_monomorphized();
        // One that cannot be evaluated is reported where it is used.
        match konst.eval(self.tcx, typing_env, constant.span) {
            Ok(ConstValue::Scalar(Scalar::Ptr(ptr, _))) => {
                self.found
                    .alloc(self.tcx, ptr.prov_and_relative_offset().0.alloc_id());
            }
            Ok(ConstValue::Slice { alloc_id, .. } | ConstValue::Indirect { alloc_id, .. }) => {
                self.found.alloc(self.tcx, alloc_id);
            }
            _ => {}
        }
    }
}

/// What a call through a pointer and the function it reaches have to agree on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CallShape {
    /// Whether the caller passes the address the result goes to.
    pub ret_addr: bool,
    pub ret_ty: IntTy,
    /// The scalars of the arguments.
    pub args: Vec<IntTy>,
}

/// A function a call through a pointer may reach: one that takes the stack pointer.
pub(super) struct Candidate {
    /// What the pointer holds to mean it.
    pub number: u32,
    pub callee: u32,
}

/// Candidates a dispatcher compares the number with one after the other; with more, it
/// halves them first.
const MAX_CHAIN: usize = 3;

fn name_of(ty: IntTy) -> &'static str {
    match ty {
        IntTy::U8 => "u8",
        IntTy::I8 => "i8",
        IntTy::U16 => "u16",
        IntTy::I16 => "i16",
        IntTy::U32 => "u32",
        IntTy::I32 => "i32",
        IntTy::U64 => "u64",
        IntTy::I64 => "i64",
    }
}

/// A dispatcher being built: every block takes the parameters of the function, then the
/// number if no parameter carries it.
struct Dispatch<'a> {
    shape: &'a CallShape,
    param_tys: Vec<IntTy>,
    /// Values a block takes.
    carried: u32,
    value_types: Vec<IntTy>,
    blocks: Vec<Option<BlockV2>>,
}

impl Dispatch<'_> {
    fn value(&mut self, ty: IntTy) -> u32 {
        self.value_types.push(ty);
        self.value_types.len() as u32 - 1
    }

    /// The parameters of a new block, the first `width` of what blocks take.
    fn open(&mut self, width: u32) -> Vec<u32> {
        let first = self.value_types.len() as u32;
        let tys = self
            .param_tys
            .iter()
            .copied()
            .chain(std::iter::repeat(IntTy::U32));
        self.value_types.extend(tys.take(width as usize));
        (first..first + width).collect()
    }

    /// A block that branches on the number compared with `bound` by `op`; its index.
    fn test(&mut self, op: BinOpV2, bound: u32, then: u32, otherwise: u32) -> u32 {
        let params = self.open(self.carried);
        let number = self.value(IntTy::U32);
        let cond = self.value(IntTy::U32);
        let instrs = vec![
            InstrV2::Const {
                dst: number,
                ty: IntTy::U32,
                val: u64::from(bound),
            },
            InstrV2::Binary {
                dst: cond,
                op,
                op_ty: IntTy::U32,
                lhs: params[self.carried as usize - 1],
                rhs: number,
            },
        ];
        self.blocks.push(Some(BlockV2 {
            params: params.clone(),
            instrs,
            term: TermV2::BrIf {
                cond,
                then_target: then,
                then_args: params.clone(),
                else_target: otherwise,
                else_args: params,
            },
        }));
        self.blocks.len() as u32 - 1
    }

    /// The blocks that call the one of `candidates`, in the order of their numbers, that
    /// the number names, and go to block `trap` for any other; the index of the first.
    fn choose(&mut self, candidates: &[Candidate], trap: u32) -> u32 {
        if candidates.len() > MAX_CHAIN {
            let (low, high) = candidates.split_at(candidates.len() / 2);
            let low = self.choose(low, trap);
            let bound = high[0].number;
            let high = self.choose(high, trap);
            return self.test(BinOpV2::LtU, bound, low, high);
        }
        let mut next = trap;
        for candidate in candidates.iter().rev() {
            let params = self.open(self.carried);
            // The stack pointer, the address of the result and the arguments, as they came.
            let passed = 1 + usize::from(self.shape.ret_addr) + self.shape.args.len();
            let args = params[..passed.min(self.param_tys.len())].to_vec();
            let result = self.value(self.shape.ret_ty);
            self.blocks.push(Some(BlockV2 {
                params,
                instrs: vec![InstrV2::Call {
                    dst: result,
                    callee: candidate.callee,
                    args,
                }],
                term: TermV2::Return { val: result },
            }));
            let call = self.blocks.len() as u32 - 1;
            next = self.test(BinOpV2::Eq, candidate.number, call, next);
        }
        next
    }
}

impl CallShape {
    /// The name of the function that makes calls of this shape, of kind `kind`.
    pub fn name(&self, kind: &str) -> String {
        let args: Vec<&str> = self.args.iter().map(|&ty| name_of(ty)).collect();
        let ret = if self.ret_addr {
            "mem"
        } else {
            name_of(self.ret_ty)
        };
        format!("magnetite.internal.{kind}.{}.{ret}", args.join("."))
    }

    /// The parameters of the function `dispatcher` builds: the stack pointer, the address
    /// of the result if one is passed, the arguments, then the number of the function
    /// meant, as far as parameters carry them.
    pub fn param_tys(&self) -> Vec<IntTy> {
        let mut tys = vec![IntTy::U32; self.fixed() as usize];
        let passed = self.passed();
        tys.extend(&passed[..param_leaf_count(self.fixed(), &passed)]);
        tys
    }

    fn fixed(&self) -> u32 {
        1 + u32::from(self.ret_addr)
    }

    /// The scalars a caller passes after the fixed ones.
    fn passed(&self) -> Vec<IntTy> {
        let mut passed = self.args.clone();
        passed.push(IntTy::U32);
        passed
    }

    /// The function a call of this shape through a pointer calls: it passes its arguments
    /// on to the one of `candidates` the number names. Each takes what the function does
    /// but the number, so the arguments that came in the caller's frame stay where the
    /// candidate looks for them.
    pub fn dispatcher(&self, name: &str, mut candidates: Vec<Candidate>) -> FunctionV2 {
        let passed = self.passed();
        let in_params = param_leaf_count(self.fixed(), &passed);
        let param_tys = self.param_tys();
        let count = param_tys.len() as u32;
        let mut dispatch = Dispatch {
            shape: self,
            param_tys,
            carried: count + u32::from(in_params < passed.len()),
            value_types: Vec::new(),
            blocks: vec![None],
        };
        // Block 0 fetches the number if it came in memory, 8 bytes a scalar from the
        // stack pointer up.
        let params = dispatch.open(count);
        let mut instrs = Vec::new();
        let mut args = params.clone();
        if in_params < passed.len() {
            let offset = dispatch.value(IntTy::U32);
            let addr = dispatch.value(IntTy::U32);
            let number = dispatch.value(IntTy::U32);
            instrs.extend([
                InstrV2::Const {
                    dst: offset,
                    ty: IntTy::U32,
                    val: 8 * (passed.len() - 1 - in_params) as u64,
                },
                InstrV2::Binary {
                    dst: addr,
                    op: BinOpV2::Add,
                    op_ty: IntTy::U32,
                    lhs: params[0],
                    rhs: offset,
                },
                InstrV2::Load {
                    dst: number,
                    width: MemWidth::Word,
                    signed: false,
                    dst_ty: IntTy::U32,
                    addr,
                },
            ]);
            args.push(number);
        }
        let trap = dispatch.open(dispatch.carried);
        dispatch.blocks.push(Some(BlockV2 {
            params: trap,
            instrs: Vec::new(),
            term: TermV2::Trap,
        }));
        candidates.sort_by_key(|c| c.number);
        let first = dispatch.choose(&candidates, 1);
        dispatch.blocks[0] = Some(BlockV2 {
            params,
            instrs,
            term: TermV2::Jump {
                target: first,
                args,
            },
        });
        FunctionV2 {
            name: name.as_bytes().to_vec(),
            value_types: dispatch.value_types,
            param_count: count,
            ret_ty: self.ret_ty,
            blocks: dispatch.blocks.into_iter().flatten().collect(),
        }
    }
}

/// A vtable of the module.
pub(super) struct Vtable<'tcx> {
    /// The trait of its trait object.
    pub of: Option<DefId>,
    /// The function in each slot that a call of the module reads.
    pub slots: HashMap<usize, Instance<'tcx>>,
}

/// What pointers to the functions and vtables of the module hold.
#[derive(Default)]
pub(super) struct FnNumbers<'tcx> {
    /// The number of each function whose address is taken, its place in `order` from 1.
    pub numbers: HashMap<Instance<'tcx>, u32>,
    pub order: Vec<Instance<'tcx>>,
    /// The number of each vtable, its place in `vtables` from 1.
    pub vtable_numbers: HashMap<AllocId, u32>,
    pub vtables: Vec<Vtable<'tcx>>,
}

impl<'tcx> FnNumbers<'tcx> {
    /// Give `instance` a number, if it has none.
    pub fn add(&mut self, instance: Instance<'tcx>) {
        if !self.numbers.contains_key(&instance) {
            self.order.push(instance);
            self.numbers.insert(instance, self.order.len() as u32);
        }
    }

    /// Give vtable `id` of trait `of` a number, if it has none.
    pub fn add_vtable(&mut self, id: AllocId, of: Option<DefId>) {
        if !self.vtable_numbers.contains_key(&id) {
            let slots = HashMap::new();
            self.vtables.push(Vtable { of, slots });
            self.vtable_numbers.insert(id, self.vtables.len() as u32);
        }
    }

    pub fn vtable_mut(&mut self, id: AllocId) -> &mut Vtable<'tcx> {
        &mut self.vtables[self.vtable_numbers[&id] as usize - 1]
    }

    /// What a pointer to allocation `id` holds if that is a function or a vtable: its
    /// number.
    pub fn number_of(&self, tcx: TyCtxt<'tcx>, id: AllocId) -> Option<Result<u32, String>> {
        let number = match tcx.global_alloc(id) {
            GlobalAlloc::Function { instance } => self.numbers.get(&instance),
            GlobalAlloc::VTable(..) => self.vtable_numbers.get(&vtable_alloc(tcx, id)?.0),
            _ => return None,
        };
        let missed = || "internal error: a function or vtable in a constant was not collected";
        Some(number.copied().ok_or_else(|| missed().to_string()))
    }
}
