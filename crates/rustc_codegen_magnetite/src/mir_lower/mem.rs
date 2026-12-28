//! Values in linear memory: which locals of a function live in its stack frame, where the
//! scalars of a type sit in memory, and the loads, stores and copies through an address.
//!
//! The stack is the top of linear memory and grows down. A function that has a frame, or
//! calls one that has, takes the stack pointer as its first `MiniIR v2` parameter: the lowest
//! address its caller uses. Memory layouts are rustc's, so sizes and offsets the MIR
//! computes hold.

use super::indirect::{ConstAllocs, Indirect};
use super::*;
use rustc_abi::{Primitive, TagEncoding, VariantIdx, Variants};
use rustc_middle::mir::interpret::AllocId;
use rustc_middle::mir::visit::{NonMutatingUseContext, PlaceContext, Visitor};
use rustc_middle::mir::Location;
use rustc_middle::ty::layout::{LayoutCx, TyAndLayout};

/// Loads and stores one constant or array initializer may expand to.
const MAX_INLINE_CHUNKS: u64 = 256;

/// Chunks a copy moves with loads and stores of its own; a longer one calls the copy helper.
const INLINE_COPY_CHUNKS: u64 = 8;

pub(super) fn layout_of<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
) -> Result<TyAndLayout<'tcx>, String> {
    if let TyKind::Adt(def, _) = *ty.kind() {
        if def.repr().packed() {
            return Err(format!("packed type `{ty}` is not supported"));
        }
    }
    tcx.layout_of(ty::TypingEnv::fully_monomorphized().as_query_input(ty))
        .map_err(|e| format!("no layout for `{ty}`: {e:?}"))
}

fn mem_width(bytes: u64) -> Result<MemWidth, String> {
    match bytes {
        1 => Ok(MemWidth::Byte),
        2 => Ok(MemWidth::Half),
        4 => Ok(MemWidth::Word),
        8 => Ok(MemWidth::DWord),
        n => Err(format!("a {n}-byte scalar in linear memory")),
    }
}

fn signed_for(ty: IntTy) -> IntTy {
    match ty.bit_width() {
        8 => IntTy::I8,
        16 => IntTy::I16,
        32 => IntTy::I32,
        _ => IntTy::I64,
    }
}

fn width_ty(width: MemWidth) -> IntTy {
    match width {
        MemWidth::Byte => IntTy::U8,
        MemWidth::Half => IntTy::U16,
        MemWidth::Word => IntTy::U32,
        MemWidth::DWord => IntTy::U64,
    }
}

/// The types of the fields `lower_shape` gives struct-like `ty`, in its order; those of a
/// union, which all start at its first byte.
fn struct_field_tys<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Vec<Ty<'tcx>> {
    let typing_env = ty::TypingEnv::fully_monomorphized();
    match ty.kind() {
        TyKind::Tuple(fields) => fields.iter().collect(),
        TyKind::Closure(_, args) => args.as_closure().upvar_tys().iter().collect(),
        TyKind::Adt(def, args) if def.is_struct() || def.is_union() => def
            .non_enum_variant()
            .fields
            .iter()
            .map(|f| tcx.normalize_erasing_regions(typing_env, f.ty(tcx, *args)))
            .collect(),
        _ => Vec::new(),
    }
}

/// Whether a `ty` crosses a call as the address of its bytes: it holds an array, or a union
/// of more than its scalars, so it has no scalars to pass.
pub(super) fn passed_in_memory<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    fn storable<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
        match *ty.kind() {
            TyKind::Array(elem, _) => storable(tcx, elem),
            TyKind::Tuple(_) | TyKind::Closure(..) => struct_field_tys(tcx, ty)
                .into_iter()
                .all(|f| storable(tcx, f)),
            TyKind::Adt(def, _) if def.is_struct() || def.is_union() => struct_field_tys(tcx, ty)
                .into_iter()
                .all(|f| storable(tcx, f)),
            TyKind::Adt(def, args) if def.is_enum() => {
                let typing_env = ty::TypingEnv::fully_monomorphized();
                enum_tag(tcx, ty).is_ok()
                    && def.all_fields().all(|f| {
                        storable(
                            tcx,
                            tcx.normalize_erasing_regions(typing_env, f.ty(tcx, args)),
                        )
                    })
            }
            _ => lower_shape(tcx, ty).is_ok(),
        }
    }
    lower_shape(tcx, ty).is_err()
        && storable(tcx, ty)
        && layout_of(tcx, ty).is_ok_and(|l| l.is_sized() && l.align.bytes() <= 8)
}

/// An address in linear memory: `base`, a `U32` value, plus a constant.
#[derive(Clone, Copy, Debug)]
pub(super) struct MemAddr {
    pub base: u32,
    pub offset: u32,
}

impl MemAddr {
    pub fn at(self, bytes: u64) -> MemAddr {
        MemAddr {
            base: self.base,
            offset: self.offset.wrapping_add(bytes as u32),
        }
    }
}

/// How the tag of an enum that has none of its own is read from the scalar in its slot:
/// the values from `start` up, at the width of the slot, stand for the variants `first` to
/// `last`, and any other value is a field of variant `untagged`.
#[derive(Clone, Copy)]
struct Niche {
    start: u64,
    first: u64,
    last: u64,
    untagged: u64,
}

/// Where one leaf of a type's `Shape` sits in a value of that type in memory.
struct MemLeaf {
    /// Offset, width and whether a load sign-extends; `None` for a leaf memory does not
    /// hold, whose value is `fixed` (the tag of an enum laid out as its only variant).
    slot: Option<(u32, MemWidth, bool)>,
    fixed: u64,
    /// For a tag that the slot holds in this encoding instead of as itself.
    niche: Option<Niche>,
    info: ScalarInfo,
    /// The enum variants around the leaf whose fields share their bytes with another
    /// variant's: the index of each enum's tag leaf, and the variant's discriminant.
    guards: Vec<(usize, u64)>,
}

/// A local kept in the frame instead of in SSA values.
#[derive(Clone, Copy)]
pub(super) struct MemLocal<'tcx> {
    /// Offset in the frame; `None` for a zero-sized local, which has no bytes.
    pub offset: Option<u32>,
    pub ty: Ty<'tcx>,
    /// The return place of a function whose result is `RetAbi::Memory`: it lives at the
    /// address the caller passed, not in the frame.
    pub at_ret: bool,
    /// The allocation and offset of the constant a local is, when that is all it ever is:
    /// it lives in the static data, not in the frame.
    pub in_data: Option<(AllocId, u64)>,
}

/// What is decided about one function before any function is lowered.
pub(super) struct FramePlan<'tcx> {
    pub reachable: Vec<BasicBlock>,
    pub doomed: BTreeSet<BasicBlock>,
    /// Statements, by block and index, that assign a local nothing reads.
    pub dead: BTreeSet<(BasicBlock, usize)>,
    /// The locals those statements assign.
    pub dead_locals: BTreeSet<Local>,
    pub mem_locals: HashMap<Local, MemLocal<'tcx>>,
    /// Bytes of the frame, a multiple of 8.
    pub frame_size: u32,
    /// Set if the frame layout or scratch/ret buffers overflow `i32::MAX`.
    pub frame_overflow: bool,
    /// Locals whose address is taken (or passed to drop glue) in live blocks.
    pub address_taken: BTreeSet<Local>,
    /// The functions of the module that live blocks call.
    pub callees: Vec<Instance<'tcx>>,
    /// The functions and vtables that live blocks take the address of, and their calls
    /// through pointers.
    pub indirect: Indirect<'tcx>,
    /// Offset of the bytes a transmute between differently laid out types goes through.
    pub scratch: Option<u32>,
    /// Size in bytes reserved at `scratch`.
    pub scratch_size: u32,
    /// Offset of the area callees return aggregates of more than 64 bits into.
    pub ret_area: Option<u32>,
    /// Offset and size of each run of bytes of the frame that is one thing: a local, the
    /// arguments callees find at their stack pointer, the scratch bytes, the result area.
    pub slots: Vec<(u32, u32)>,
}

/// Bytes of scratch memory a transmute of `from` to `to` may need: none when their plain
/// scalars sit at the same offsets and widths, both are transparent scalar wrappers, or one of
/// the two is not held in SSA values to begin with.
fn transmute_scratch<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> u64 {
    let (Ok(from_shape), Ok(to_shape)) = (lower_shape(tcx, from), lower_shape(tcx, to)) else {
        return 0;
    };
    if same_plain_leaves(tcx, from, to)
        || (from_shape.transparent_scalar().is_some()
            && to_shape.transparent_scalar().is_some())
    {
        return 0;
    }
    let from_size = layout_of(tcx, from).map_or(0, |l| l.size.bytes());
    let to_size = layout_of(tcx, to).map_or(0, |l| l.size.bytes());
    from_size.max(to_size)
}

struct LocalsIn(Vec<Local>);

impl<'tcx> Visitor<'tcx> for LocalsIn {
    fn visit_local(&mut self, local: Local, context: PlaceContext, _: Location) {
        // Storage markers and debug info mention a local without reading it.
        if !matches!(context, PlaceContext::NonUse(_)) {
            self.0.push(local);
        }
    }
}

/// How the locals of a body are written: which are assigned a constant as a whole, how
/// often, and which may be written any other way.
#[derive(Default)]
struct Writes<'tcx> {
    constants: HashMap<Local, Vec<mir::ConstOperand<'tcx>>>,
    other: BTreeSet<Local>,
}

impl<'tcx> Visitor<'tcx> for Writes<'tcx> {
    fn visit_assign(&mut self, place: &Place<'tcx>, rv: &Rvalue<'tcx>, location: Location) {
        match rv {
            Rvalue::Use(Operand::Constant(c), _) if place.projection.is_empty() => {
                self.constants.entry(place.local).or_default().push(**c);
            }
            _ => self.super_assign(place, rv, location),
        }
    }

    fn visit_place(&mut self, place: &Place<'tcx>, context: PlaceContext, _: Location) {
        // A store through a pointer the local holds does not write the local; a raw
        // pointer may be written through whatever it is declared as, and a shared borrow
        // gives the local an observable address that distinct locals must not share.
        let writes = matches!(
            context,
            PlaceContext::MutatingUse(_)
                | PlaceContext::NonMutatingUse(
                    NonMutatingUseContext::RawBorrow | NonMutatingUseContext::SharedBorrow
                )
        );
        if writes && !place.is_indirect() {
            self.other.insert(place.local);
        }
    }
}

/// The locals an assignment to `place` reads, and the local it assigns when it is not a
/// store through a pointer.
fn place_def<'tcx>(place: &Place<'tcx>, reads: &mut Vec<Local>) -> Option<Local> {
    for elem in place.projection.iter() {
        if let ProjectionElem::Index(index) = elem {
            reads.push(index);
        }
    }
    if place.is_indirect() {
        reads.push(place.local);
        None
    } else {
        Some(place.local)
    }
}

fn stmt_reads_def<'tcx>(stmt: &mir::Statement<'tcx>) -> (Vec<Local>, Option<Local>) {
    let mut reads = LocalsIn(Vec::new());
    let def = match &stmt.kind {
        StatementKind::Assign(assign) => {
            let (place, rv) = assign.as_ref();
            reads.visit_rvalue(rv, Location::START);
            place_def(place, &mut reads.0)
        }
        StatementKind::SetDiscriminant { place, .. } => place_def(place, &mut reads.0),
        // Whatever else a statement mentions, it may read.
        _ => {
            reads.visit_statement(stmt, Location::START);
            None
        }
    };
    (reads.0, def)
}

fn term_reads_def<'tcx>(term: &mir::Terminator<'tcx>) -> (Vec<Local>, Option<Local>) {
    let mut reads = LocalsIn(Vec::new());
    let mut def = None;
    match &term.kind {
        TerminatorKind::Return => reads.0.push(RETURN_PLACE),
        TerminatorKind::SwitchInt { discr, .. } => reads.visit_operand(discr, Location::START),
        TerminatorKind::Assert { cond, .. } => reads.visit_operand(cond, Location::START),
        TerminatorKind::Call {
            func,
            args,
            destination,
            ..
        } => {
            reads.visit_operand(func, Location::START);
            for arg in args.iter() {
                reads.visit_operand(&arg.node, Location::START);
            }
            def = place_def(destination, &mut reads.0);
        }
        // Whatever else a terminator mentions, it may read.
        _ => reads.visit_terminator(term, Location::START),
    }
    (reads.0, def)
}

impl<'tcx> FramePlan<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>, body: &'tcx Body<'tcx>) -> Self {
        let (reachable, doomed) = plan_blocks(tcx, instance, body);
        let live: Vec<BasicBlock> = reachable
            .iter()
            .copied()
            .filter(|bb| !doomed.contains(bb))
            .collect();

        // Dropping an assignment may leave what it read unread in turn.
        let mut dead: BTreeSet<(BasicBlock, usize)> = BTreeSet::new();
        let mut read: BTreeSet<Local>;
        loop {
            read = BTreeSet::from([RETURN_PLACE]);
            for &bb in &live {
                let data = &body.basic_blocks[bb];
                for (i, stmt) in data.statements.iter().enumerate() {
                    if !dead.contains(&(bb, i)) {
                        read.extend(stmt_reads_def(stmt).0);
                    }
                }
                read.extend(term_reads_def(data.terminator()).0);
            }
            let before = dead.len();
            for &bb in &live {
                for (i, stmt) in body.basic_blocks[bb].statements.iter().enumerate() {
                    if matches!(stmt_reads_def(stmt).1, Some(def) if !read.contains(&def)) {
                        dead.insert((bb, i));
                    }
                }
            }
            if dead.len() == before {
                break;
            }
        }

        let dead_locals = dead
            .iter()
            .filter_map(|&(bb, i)| stmt_reads_def(&body.basic_blocks[bb].statements[i]).1)
            .collect();
        let mut used = read;
        let mut address_taken: BTreeSet<Local> = BTreeSet::new();
        let mut callees = Vec::new();
        let mut found = Indirect::default();
        let mut scratch_size = 0u64;
        let mut ret_leaves = 0u64;
        let mut out_args = 0u64;
        for &bb in &live {
            let data = &body.basic_blocks[bb];
            for (i, stmt) in data.statements.iter().enumerate() {
                if dead.contains(&(bb, i)) {
                    continue;
                }
                used.extend(stmt_reads_def(stmt).1);
                ConstAllocs {
                    tcx,
                    instance,
                    found: &mut found,
                }
                .visit_statement(stmt, Location::START);
                if let StatementKind::Assign(assign) = &stmt.kind {
                    if let Rvalue::Cast(CastKind::PointerCoercion(coercion, _), op, to) = &assign.1
                    {
                        let from = mono_in(tcx, instance, op.ty(body, tcx));
                        let to = mono_in(tcx, instance, *to);
                        found.taken.extend(indirect::reified(tcx, *coercion, from));
                        let pointees = from.builtin_deref(true).zip(to.builtin_deref(true));
                        if let (PointerCoercion::Unsize, Some((from, to))) = (coercion, pointees) {
                            let (from, to) = tcx.struct_lockstep_tails_for_codegen(
                                from,
                                to,
                                ty::TypingEnv::fully_monomorphized(),
                            );
                            if let Some((vtable, of)) = indirect::vtable_for(tcx, from, to) {
                                found.vtable(tcx, vtable, of);
                            }
                        }
                    }
                    if let Rvalue::Ref(_, _, place) | Rvalue::RawPtr(_, place) = &assign.1 {
                        if !place.is_indirect() {
                            address_taken.insert(place.local);
                        }
                    }
                    if let Rvalue::Cast(CastKind::Transmute, op, to) = &assign.1 {
                        let from = mono_in(tcx, instance, op.ty(body, tcx));
                        let to = mono_in(tcx, instance, *to);
                        scratch_size = scratch_size.max(transmute_scratch(tcx, from, to));
                    }
                }
            }
            let term = data.terminator();
            used.extend(term_reads_def(term).1);
            ConstAllocs {
                tcx,
                instance,
                found: &mut found,
            }
            .visit_terminator(term, Location::START);
            if let TerminatorKind::Drop { place, .. } = &term.kind {
                let typing_env = ty::TypingEnv::fully_monomorphized();
                let ty = mono_in(tcx, instance, place.ty(body, tcx).ty);
                let tail = tcx.struct_tail_for_codegen(ty, typing_env);
                if !matches!(tail.kind(), TyKind::Dynamic(..)) && ty.needs_drop(tcx, typing_env) {
                    // The drop glue is handed the address of the value.
                    callees.push(Instance::resolve_drop_glue(tcx, ty));
                    if !place.is_indirect() {
                        address_taken.insert(place.local);
                    }
                }
            }
            if let TerminatorKind::Call {
                func,
                args,
                target,
                destination,
                ..
            } = &term.kind
            {
                let func_ty = mono_in(tcx, instance, func.ty(body, tcx));
                // Whether the call passes the number of a function, and whether that
                // comes out of the vtable of the first argument.
                let (numbered, of_vtable) = match classify_callee(tcx, func_ty, target.is_none()) {
                    Ok(Callee::Function(callee)) => {
                        callees.push(callee);
                        (false, false)
                    }
                    Ok(Callee::Pointer) => (true, false),
                    Ok(Callee::Virtual { of, slot }) => {
                        found.called.push((of, slot));
                        (true, true)
                    }
                    _ => continue,
                };
                found.calls |= numbered;
                {
                    // A constant passed in memory is written to scratch bytes first.
                    let mut const_args = 0u64;
                    for arg in args {
                        let ty = mono_in(tcx, instance, arg.node.ty(body, tcx));
                        if arg.node.constant().is_some() && passed_in_memory(tcx, ty) {
                            let aligned = layout_of(tcx, ty)
                                .ok()
                                .and_then(|l| l.size.bytes().checked_next_multiple_of(8));
                            match aligned.and_then(|a| const_args.checked_add(a)) {
                                Some(next) => const_args = next,
                                None => const_args = (i32::MAX as u64) + 1,
                            }
                        }
                    }
                    scratch_size = scratch_size.max(const_args);
                    // Sized as if the callee takes the stack pointer, which is not known yet.
                    let ret_ty = mono_in(tcx, instance, destination.ty(body, tcx).ty);
                    let fixed = 1 + u32::from(
                        RetAbi::of_ty(tcx, ret_ty).is_ok_and(|abi| abi.takes_address()),
                    );
                    let arg_tys = args
                        .iter()
                        .map(|arg| mono_in(tcx, instance, arg.node.ty(body, tcx)));
                    let arg_tys = spread_arg_tys(arg_tys.collect(), spreads_last_arg(tcx, func_ty));
                    let mut tys = arg_leaf_tys(tcx, arg_tys.into_iter());
                    if of_vtable && tys.len() > 1 {
                        tys.remove(1);
                    }
                    if numbered {
                        tys.push(IntTy::U32);
                    }
                    let on_stack = (tys.len() - param_leaf_count(fixed, &tys)) as u64;
                    out_args = out_args.max(on_stack.saturating_mul(8));
                    let ret_ty = mono_in(tcx, instance, destination.ty(body, tcx).ty);
                    if let Ok(shape) = lower_shape(tcx, ret_ty) {
                        if let RetAbi::Indirect(leaves) = RetAbi::of(shape.leaves()) {
                            ret_leaves = ret_leaves.max(leaves.len() as u64);
                        }
                    }
                }
            }
        }

        // Now that `address_taken` is complete, size `ret_area` for any `RetAbi::Memory`
        // call whose destination may alias an argument or caller-visible memory.
        let mut ret_mem_size = 0u64;
        for &bb in &live {
            let TerminatorKind::Call {
                func,
                args,
                target,
                destination,
                ..
            } = &body.basic_blocks[bb].terminator().kind
            else {
                continue;
            };
            let func_ty = mono_in(tcx, instance, func.ty(body, tcx));
            if !matches!(
                classify_callee(tcx, func_ty, target.is_none()),
                Ok(Callee::Function(_) | Callee::Pointer | Callee::Virtual { .. })
            ) {
                continue;
            }
            let ret_ty = mono_in(tcx, instance, destination.ty(body, tcx).ty);
            if matches!(RetAbi::of_ty(tcx, ret_ty), Ok(RetAbi::Memory)) {
                let ops: Vec<&Operand<'tcx>> = args.iter().map(|a| &a.node).collect();
                if mem_ret_may_alias(body, &address_taken, destination, &ops) {
                    let size = layout_of(tcx, ret_ty).map_or(0, |l| l.size.bytes());
                    ret_mem_size = ret_mem_size.max(size);
                }
            }
        }

        // A local that is one constant, whatever reads it, is that constant in the static
        // data: nothing is written to make it.
        let mut writes = Writes::default();
        for &bb in &live {
            let data = &body.basic_blocks[bb];
            for (i, stmt) in data.statements.iter().enumerate() {
                if !dead.contains(&(bb, i)) {
                    writes.visit_statement(stmt, Location::START);
                }
            }
            writes.visit_terminator(data.terminator(), Location::START);
        }
        let typing_env = ty::TypingEnv::fully_monomorphized();
        let constant_of = |local: Local| -> Option<(AllocId, u64)> {
            let [c] = writes.constants.get(&local)?[..] else {
                return None;
            };
            let ty = mono_in(tcx, instance, body.local_decls[local].ty);
            let fixed = local.as_usize() > body.arg_count
                && !writes.other.contains(&local)
                && ty.is_freeze(tcx, typing_env);
            match mono_in(tcx, instance, c.const_).eval(tcx, typing_env, c.span) {
                Ok(ConstValue::Indirect { alloc_id, offset }) if fixed => {
                    Some((alloc_id, offset.bytes()))
                }
                _ => None,
            }
        };

        let mut mem_locals = HashMap::new();
        let max_frame = i32::MAX as u64;
        let mut frame_overflow = out_args > max_frame;
        // The arguments callees find at their stack pointer are at the bottom of the frame.
        let mut frame_size = out_args;
        let mut slots: Vec<(u32, u32)> = Vec::new();
        if out_args > 0 && !frame_overflow {
            slots.push((0, out_args as u32));
        }
        for local in body.local_decls.indices() {
            if !used.contains(&local) {
                continue;
            }
            let ty = mono_in(tcx, instance, body.local_decls[local].ty);
            // A value with an array in it has no leaves to keep in SSA values.
            if !address_taken.contains(&local) && lower_shape(tcx, ty).is_ok() {
                continue;
            }
            if local == RETURN_PLACE && passed_in_memory(tcx, ty) {
                let at_ret = MemLocal {
                    offset: None,
                    ty,
                    at_ret: true,
                    in_data: None,
                };
                mem_locals.insert(local, at_ret);
                continue;
            }
            let Ok(layout) = layout_of(tcx, ty) else {
                continue;
            };
            let (size, align) = (layout.size.bytes(), layout.align.bytes());
            if !layout.is_sized() || align > 8 || size > u64::from(u32::MAX / 2) {
                continue;
            }
            let in_data = constant_of(local).filter(|_| size > 0);
            let offset = if size == 0 || in_data.is_some() {
                None
            } else {
                let at = frame_size.checked_next_multiple_of(align);
                let next = at.and_then(|a| a.checked_add(size));
                match (at, next) {
                    (Some(at), Some(next)) if next <= max_frame => {
                        frame_size = next;
                        slots.push((at as u32, size as u32));
                        Some(at as u32)
                    }
                    _ => {
                        frame_overflow = true;
                        None
                    }
                }
            };
            let at_ret = false;
            let in_frame = MemLocal {
                offset,
                ty,
                at_ret,
                in_data,
            };
            mem_locals.insert(local, in_frame);
        }

        let mut reserve = |bytes: u64| -> Option<u32> {
            if bytes == 0 {
                return None;
            }
            let at = frame_size.checked_next_multiple_of(8);
            let next = at.and_then(|a| a.checked_add(bytes));
            match (at, next) {
                (Some(at), Some(next)) if next <= max_frame => {
                    frame_size = next;
                    slots.push((at as u32, bytes as u32));
                    Some(at as u32)
                }
                _ => {
                    frame_overflow = true;
                    None
                }
            }
        };
        let scratch = reserve(scratch_size);
        let ret_bytes = ret_leaves.checked_mul(8).map(|b| b.max(ret_mem_size));
        let ret_area = reserve(ret_bytes.unwrap_or(0));
        let scratch_size = if scratch_size <= max_frame {
            scratch_size as u32
        } else {
            frame_overflow = true;
            0
        };
        if ret_bytes.is_none() {
            frame_overflow = true;
        }
        let frame_size = match frame_size.checked_next_multiple_of(8) {
            Some(s) if s <= max_frame => s as u32,
            _ => {
                frame_overflow = true;
                0
            }
        };

        FramePlan {
            reachable,
            doomed,
            dead,
            dead_locals,
            mem_locals,
            frame_size,
            frame_overflow,
            address_taken,
            callees,
            indirect: found,
            scratch,
            scratch_size,
            ret_area,
            slots,
        }
    }
}

/// Whether passing `destination` directly as the `RetAbi::Memory` output pointer of a call
/// with arguments `ops` could alias any argument or caller-visible memory.
pub(super) fn mem_ret_may_alias<'tcx>(
    body: &Body<'tcx>,
    address_taken: &BTreeSet<Local>,
    destination: &Place<'tcx>,
    ops: &[&Operand<'tcx>],
) -> bool {
    if destination.is_indirect()
        || address_taken.contains(&destination.local)
        || (destination.local != RETURN_PLACE && destination.local.as_usize() <= body.arg_count)
    {
        return true;
    }
    let mut reads = LocalsIn(Vec::new());
    for op in ops {
        reads.visit_operand(op, Location::START);
    }
    reads.0.contains(&destination.local)
}

/// Append where each leaf of `shape`, the shape of `ty`, sits in a `ty` at offset `base`.
fn mem_leaves_ty<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    shape: &Shape,
    base: u32,
    guards: &mut Vec<(usize, u64)>,
    out: &mut Vec<MemLeaf>,
) -> Result<(), String> {
    // A pattern type restricts the values of its base type, not its layout.
    let ty = match *ty.kind() {
        TyKind::Pat(base, _) => base,
        _ => ty,
    };
    let word = |offset: u32, info: ScalarInfo, guards: &[(usize, u64)]| MemLeaf {
        slot: Some((offset, MemWidth::Word, false)),
        fixed: 0,
        niche: None,
        info,
        guards: guards.to_vec(),
    };
    match shape {
        Shape::Scalar(info) => {
            let (width, signed) = if info.is_bool {
                (MemWidth::Byte, false)
            } else {
                let bytes = u64::from(info.ir_ty.bit_width() / 8);
                (mem_width(bytes)?, info.ir_ty.is_signed())
            };
            out.push(MemLeaf {
                slot: Some((base, width, signed)),
                fixed: 0,
                niche: None,
                info: *info,
                guards: guards.clone(),
            });
        }
        Shape::Struct(fields) if matches!(ty.kind(), TyKind::Ref(..) | TyKind::RawPtr(..)) => {
            // A wide pointer: the address, then the length.
            for (i, field) in fields.iter().enumerate() {
                let Shape::Scalar(info) = field else {
                    return Err(unsupported_ty(ty));
                };
                out.push(word(base + 4 * i as u32, *info, guards));
            }
        }
        Shape::Struct(fields) => {
            if fields.iter().all(|f| f.leaf_count() == 0) {
                return Ok(());
            }
            let layout = layout_of(tcx, ty)?;
            let tys = struct_field_tys(tcx, ty);
            if tys.len() != fields.len() {
                return Err(unsupported_ty(ty));
            }
            for (i, (field, field_ty)) in fields.iter().zip(tys).enumerate() {
                let at = base + layout.fields.offset(i).bytes() as u32;
                mem_leaves_ty(tcx, field_ty, field, at, guards, out)?;
            }
        }
        Shape::Enum { tag, variants } => {
            let TyKind::Adt(def, args) = ty.kind() else {
                return Err(unsupported_ty(ty));
            };
            let typing_env = ty::TypingEnv::fully_monomorphized();
            let cx = LayoutCx::new(tcx, typing_env);
            let layout = layout_of(tcx, ty)?;
            let tag_index = out.len();
            let field_tys = |v: usize| -> Vec<Ty<'tcx>> {
                def.variant(VariantIdx::from_usize(v))
                    .fields
                    .iter()
                    .map(|f| tcx.normalize_erasing_regions(typing_env, f.ty(tcx, *args)))
                    .collect()
            };
            let absent = |shapes: &[Shape], out: &mut Vec<MemLeaf>| {
                for info in shapes.iter().flat_map(Shape::leaves) {
                    out.push(MemLeaf {
                        slot: None,
                        fixed: 0,
                        niche: None,
                        info,
                        guards: Vec::new(),
                    });
                }
            };
            let discrs: Vec<u64> = variants.iter().map(|v| v.discr).collect();
            out.push(tag_leaf_ty(tcx, ty, *tag, &discrs, base, guards)?);
            match &layout.variants {
                Variants::Multiple { .. } => {
                    let with_data = variants
                        .iter()
                        .filter(|v| v.fields.iter().any(|f| f.leaf_count() > 0))
                        .count();
                    for (v, variant) in variants.iter().enumerate() {
                        let variant_layout = layout.for_variant(&cx, VariantIdx::from_usize(v));
                        if with_data > 1 {
                            guards.push((tag_index, variant.discr));
                        }
                        for (i, (field, field_ty)) in
                            variant.fields.iter().zip(field_tys(v)).enumerate()
                        {
                            let at = base + variant_layout.fields.offset(i).bytes() as u32;
                            mem_leaves_ty(tcx, field_ty, field, at, guards, out)?;
                        }
                        if with_data > 1 {
                            guards.pop();
                        }
                    }
                }
                Variants::Single { index } => {
                    let only = index.as_usize();
                    for (v, variant) in variants.iter().enumerate() {
                        if v != only {
                            absent(&variant.fields, out);
                            continue;
                        }
                        for (i, (field, field_ty)) in
                            variant.fields.iter().zip(field_tys(v)).enumerate()
                        {
                            let at = base + layout.fields.offset(i).bytes() as u32;
                            mem_leaves_ty(tcx, field_ty, field, at, guards, out)?;
                        }
                    }
                }
                Variants::Empty => {
                    for variant in variants {
                        absent(&variant.fields, out);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Where the tag of enum `ty` at offset `base`, which is held as a `tag` and is
/// `discrs[v]` for variant `v`, sits in memory.
fn tag_leaf_ty<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    tag: IntTy,
    discrs: &[u64],
    base: u32,
    guards: &[(usize, u64)],
) -> Result<MemLeaf, String> {
    let layout = layout_of(tcx, ty)?;
    let fixed = |discr: u64| MemLeaf {
        slot: None,
        fixed: discr,
        niche: None,
        info: int_scalar_info(tag),
        guards: Vec::new(),
    };
    match &layout.variants {
        Variants::Multiple {
            tag: tag_scalar,
            tag_encoding,
            tag_field,
            ..
        } => {
            let niche = match tag_encoding {
                TagEncoding::Direct => None,
                TagEncoding::Niche {
                    untagged_variant,
                    niche_variants,
                    niche_start,
                } => {
                    // The decoding counts variants, so they must be their own
                    // discriminants.
                    let counted = discrs.iter().zip(0u64..).all(|(d, i)| *d == i);
                    let start = u64::try_from(*niche_start).ok().filter(|_| counted);
                    Some(Niche {
                        start: start.ok_or_else(|| unsupported_ty(ty))?,
                        first: niche_variants.start.as_u32().into(),
                        last: niche_variants.last.as_u32().into(),
                        untagged: untagged_variant.as_u32().into(),
                    })
                }
            };
            // An integer, the `bool` that tells two variants apart, or the scalar a
            // niche is in.
            let signed =
                niche.is_none() && matches!(tag_scalar.primitive(), Primitive::Int(_, true));
            let width = mem_width(tag_scalar.size(&tcx).bytes())?;
            let at = base + layout.fields.offset(tag_field.as_usize()).bytes() as u32;
            Ok(MemLeaf {
                slot: Some((at, width, signed)),
                fixed: 0,
                niche,
                info: int_scalar_info(tag),
                guards: guards.to_vec(),
            })
        }
        Variants::Single { index } => {
            Ok(fixed(discrs.get(index.as_usize()).copied().unwrap_or(0)))
        }
        Variants::Empty => Ok(fixed(0)),
    }
}

fn leaves_of_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Result<Vec<MemLeaf>, String> {
    let shape = lower_shape(tcx, ty)?;
    let mut out = Vec::new();
    mem_leaves_ty(tcx, ty, &shape, 0, &mut Vec::new(), &mut out)?;
    if out.len() != shape.leaf_count() as usize {
        return Err(format!("internal error: memory layout of `{ty}`"));
    }
    Ok(out)
}

fn same_plain_leaves<'tcx>(tcx: TyCtxt<'tcx>, src_ty: Ty<'tcx>, dst_ty: Ty<'tcx>) -> bool {
    let (Ok(src), Ok(dst)) = (leaves_of_ty(tcx, src_ty), leaves_of_ty(tcx, dst_ty)) else {
        return false;
    };
    let plain = |leaf: &MemLeaf| {
        (leaf.niche.is_none() && leaf.guards.is_empty())
            .then_some(leaf.slot)
            .flatten()
    };
    src.len() == dst.len()
        && src
            .iter()
            .zip(&dst)
            .all(|(s, d)| match (plain(s), plain(d)) {
                (Some(s), Some(d)) => (s.0, s.1) == (d.0, d.1),
                _ => false,
            })
}

impl<'a, 'tcx> FnLowerCtx<'a, 'tcx> {
    pub(super) fn pointee_ty(&self, ptr: &Operand<'tcx>) -> Result<Ty<'tcx>, String> {
        let ty = self.mono(ptr.ty(self.body, self.tcx));
        ty.builtin_deref(true)
            .ok_or_else(|| format!("`{ty}` is not a pointer"))
    }

    pub(super) fn pointee_size(&self, ptr: &Operand<'tcx>) -> Result<u64, String> {
        Ok(layout_of(self.tcx, self.pointee_ty(ptr)?)?.size.bytes())
    }

    /// `val * factor` at `U32`.
    /// The bytes of a `ty` that ends in a slice of `len` elements.
    pub(super) fn unsized_size(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        ty: Ty<'tcx>,
        len: u32,
    ) -> Result<u32, String> {
        match *ty.kind() {
            TyKind::Slice(elem) => {
                let stride = layout_of(self.tcx, elem)?.size.bytes();
                Ok(self.mul_const(instrs, len, stride))
            }
            TyKind::Str => Ok(len),
            TyKind::Adt(..) | TyKind::Tuple(..) => {
                // Up to its last field, then that field, then the padding its alignment
                // asks for.
                let cx = LayoutCx::new(self.tcx, ty::TypingEnv::fully_monomorphized());
                let layout = layout_of(self.tcx, ty)?;
                let Some(last) = layout.fields.count().checked_sub(1) else {
                    return Err(format!("the size of a `{ty}`"));
                };
                let tail = self.unsized_size(instrs, layout.field(&cx, last).ty, len)?;
                let align = layout.align.bytes();
                let end = layout.fields.offset(last).bytes() + align - 1;
                let end = self.emit_binary_const(instrs, BinOpV2::Add, IntTy::U32, tail, end);
                let whole = !(align - 1) & u64::from(u32::MAX);
                Ok(self.emit_binary_const(instrs, BinOpV2::And, IntTy::U32, end, whole))
            }
            _ => Err(format!("the size of a `{ty}`")),
        }
    }

    pub(super) fn mul_const(&mut self, instrs: &mut Vec<InstrV2>, val: u32, factor: u64) -> u32 {
        if let Some(c) = self.consts[val as usize] {
            return self.emit_const(instrs, IntTy::U32, c.wrapping_mul(factor));
        }
        if factor.count_ones() > 3 {
            let factor = self.emit_const(instrs, IntTy::U32, factor);
            return self.emit_mul(IntTy::U32, val, factor, instrs);
        }
        let mut sum = None;
        for bit in 0..32 {
            if factor >> bit & 1 == 0 {
                continue;
            }
            let term = match bit {
                0 => val,
                _ => self.emit_binary_const(instrs, BinOpV2::Shl, IntTy::U32, val, bit),
            };
            sum = Some(match sum {
                None => term,
                Some(acc) => self.emit_binary(instrs, BinOpV2::Add, IntTy::U32, acc, term),
            });
        }
        sum.unwrap_or_else(|| self.emit_const(instrs, IntTy::U32, 0))
    }

    pub(super) fn emit_addr(&mut self, instrs: &mut Vec<InstrV2>, addr: MemAddr) -> u32 {
        if addr.offset == 0 {
            return addr.base;
        }
        match self.consts[addr.base as usize] {
            Some(c) => {
                let sum = (c as u32).wrapping_add(addr.offset);
                self.emit_const(instrs, IntTy::U32, u64::from(sum))
            }
            None => {
                let offset = u64::from(addr.offset);
                self.emit_binary_const(instrs, BinOpV2::Add, IntTy::U32, addr.base, offset)
            }
        }
    }

    /// Load a scalar of `width` as a `ty`.
    fn emit_load(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: u32,
        width: MemWidth,
        signed: bool,
        ty: IntTy,
    ) -> u32 {
        self.uses_linear_mem = true;
        let load_ty = if width.bits() <= ty.bit_width() {
            ty
        } else {
            width_ty(width)
        };
        let dst = self.alloc_val(load_ty);
        instrs.push(InstrV2::Load {
            dst,
            width,
            signed,
            dst_ty: load_ty,
            addr,
        });
        self.emit_cast(instrs, dst, load_ty, ty, false)
    }

    fn emit_store(&mut self, instrs: &mut Vec<InstrV2>, addr: u32, width: MemWidth, val: u32) {
        self.uses_linear_mem = true;
        instrs.push(InstrV2::Store { width, addr, val });
    }

    /// Append where each leaf of `shape`, the shape of `ty`, sits in a `ty` at offset `base`.
    fn tag_leaf(
        &self,
        ty: Ty<'tcx>,
        tag: IntTy,
        discrs: &[u64],
        base: u32,
        guards: &[(usize, u64)],
    ) -> Result<MemLeaf, String> {
        tag_leaf_ty(self.tcx, ty, tag, discrs, base, guards)
    }

    fn leaves_of(&self, ty: Ty<'tcx>) -> Result<Vec<MemLeaf>, String> {
        leaves_of_ty(self.tcx, ty)
    }

    /// The leaves of the `ty` at `addr`.
    pub(super) fn load_ty(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        self.load_ty_at(instrs, addr, ty, u64::MAX)
    }

    /// The leaves of a `ty` read at `addr`, which is only known to be aligned to `align`.
    pub(super) fn load_ty_at(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
        align: u64,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        let mut out = Vec::new();
        for leaf in self.leaves_of(ty)? {
            out.push((self.load_leaf(instrs, addr, &leaf, align), leaf.info));
        }
        Ok(out)
    }

    /// The value of `leaf` in the value at `addr`, which is aligned to `align`.
    fn load_leaf(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        leaf: &MemLeaf,
        align: u64,
    ) -> u32 {
        let ir_ty = leaf.info.ir_ty;
        let Some((offset, width, signed)) = leaf.slot else {
            return self.emit_const(instrs, ir_ty, leaf.fixed);
        };
        let at = addr.at(u64::from(offset));
        let Some(niche) = leaf.niche else {
            return self.load_at(instrs, at, width, signed, ir_ty, align);
        };
        let wide = width_ty(width);
        let held = self.load_at(instrs, at, width, false, wide, align);
        let count = niche.last - niche.first + 1;
        if count == 1 {
            // One value of the niche stands for one variant.
            let other = self.emit_binary_const(instrs, BinOpV2::Ne, wide, held, niche.start);
            if (niche.first, niche.untagged) == (0, 1) {
                return self.emit_cast(instrs, other, IntTy::U32, ir_ty, false);
            }
            let is = self.emit_binary_const(instrs, BinOpV2::Xor, IntTy::U32, other, 1);
            return self.select_const(instrs, is, niche.first, niche.untagged, ir_ty);
        }
        let start = self.emit_const(instrs, wide, niche.start);
        let rel = self.emit_binary(instrs, BinOpV2::Sub, wide, held, start);
        let is = self.emit_binary_const(instrs, BinOpV2::LtU, wide, rel, count);
        let rel = self.emit_cast(instrs, rel, wide, IntTy::U32, false);
        let variant = self.emit_binary_const(instrs, BinOpV2::Add, IntTy::U32, rel, niche.first);
        // `untagged` unless the value is in the niche.
        let untagged = self.emit_const(instrs, IntTy::U32, niche.untagged);
        let zero = self.emit_const(instrs, IntTy::U32, 0);
        let mask = self.emit_binary(instrs, BinOpV2::Sub, IntTy::U32, zero, is);
        let diff = self.emit_binary(instrs, BinOpV2::Xor, IntTy::U32, untagged, variant);
        let diff = self.emit_binary(instrs, BinOpV2::And, IntTy::U32, diff, mask);
        let val = self.emit_binary(instrs, BinOpV2::Xor, IntTy::U32, untagged, diff);
        self.emit_cast(instrs, val, IntTy::U32, ir_ty, false)
    }

    /// `then` where the `U32` `cond` is one and `otherwise` where it is zero, as a `ty`.
    fn select_const(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        cond: u32,
        then: u64,
        otherwise: u64,
        ty: IntTy,
    ) -> u32 {
        let zero = self.emit_const(instrs, IntTy::U32, 0);
        let mask = self.emit_binary(instrs, BinOpV2::Sub, IntTy::U32, zero, cond);
        let diff = self.emit_binary_const(instrs, BinOpV2::And, IntTy::U32, mask, then ^ otherwise);
        let val = self.emit_binary_const(instrs, BinOpV2::Xor, IntTy::U32, diff, otherwise);
        self.emit_cast(instrs, val, IntTy::U32, ty, false)
    }

    /// Load a scalar of `width` at `addr` as a `ty`, in pieces no wider than `align`.
    fn load_at(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        width: MemWidth,
        signed: bool,
        ty: IntTy,
        align: u64,
    ) -> u32 {
        let bytes = u64::from(width.bytes());
        if bytes <= align {
            let at = self.emit_addr(instrs, addr);
            return self.emit_load(instrs, at, width, signed, ty);
        }
        let wide = width_ty(width);
        let piece = mem_width(align).expect("an alignment below the width of a scalar");
        let mut acc = None;
        for i in 0..bytes / align {
            let at = self.emit_addr(instrs, addr.at(i * align));
            let mut part = self.emit_load(instrs, at, piece, false, wide);
            if i > 0 {
                part = self.emit_binary_const(instrs, BinOpV2::Shl, wide, part, 8 * align * i);
            }
            acc = Some(match acc {
                None => part,
                Some(acc) => self.emit_binary(instrs, BinOpV2::Or, wide, acc, part),
            });
        }
        // At the width and signedness loaded, then extended as one load would.
        let narrow = if signed { signed_for(wide) } else { wide };
        let val = self.emit_cast(instrs, acc.expect("several pieces"), wide, narrow, false);
        self.emit_cast(instrs, val, narrow, ty, signed)
    }

    /// Store the low `width` of `val`, a `val_ty`, at `addr` in pieces no wider than `align`.
    fn store_at(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        width: MemWidth,
        val: u32,
        val_ty: IntTy,
        align: u64,
    ) {
        let bytes = u64::from(width.bytes());
        if bytes <= align {
            let at = self.emit_addr(instrs, addr);
            return self.emit_store(instrs, at, width, val);
        }
        let unsigned = unsigned_for(val_ty);
        let val = self.emit_cast(instrs, val, val_ty, unsigned, false);
        let piece = mem_width(align).expect("an alignment below the width of a scalar");
        for i in 0..bytes / align {
            let part = match i {
                0 => val,
                _ => self.emit_binary_const(instrs, BinOpV2::ShrU, unsigned, val, 8 * align * i),
            };
            let at = self.emit_addr(instrs, addr.at(i * align));
            self.emit_store(instrs, at, piece, part);
        }
    }

    /// The address of `op`, a value passed in memory. A constant is written to the frame's
    /// scratch bytes at `*scratch`, which moves past it.
    pub(super) fn operand_addr(
        &mut self,
        op: &Operand<'tcx>,
        scratch: &mut u32,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<u32, String> {
        let addr = match op {
            Operand::Copy(place) | Operand::Move(place) => match self.place(place, env, instrs)? {
                PlaceRef::Mem { addr, .. } => addr,
                PlaceRef::Leaves { .. } => {
                    return Err(format!("internal error: `{place:?}` is not in memory"));
                }
            },
            _ => {
                let ty = self.mono(op.ty(self.body, self.tcx));
                let base = self.plan.scratch.ok_or("no scratch bytes in the frame")?;
                let addr = self.frame_slot(base + *scratch, env, instrs)?;
                *scratch += layout_of(self.tcx, ty)?.size.bytes().next_multiple_of(8) as u32;
                self.assign_operand_mem(addr, ty, op, env, instrs)?;
                addr
            }
        };
        Ok(self.emit_addr(instrs, addr))
    }

    /// The area of the frame callees return wide aggregates into.
    pub(super) fn ret_area(
        &mut self,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<MemAddr, String> {
        let offset = self
            .plan
            .ret_area
            .ok_or("internal error: no return area in the frame")?;
        self.frame_slot(offset, env, instrs)
    }

    /// Store leaf `i` of `vals` in the 8 bytes at `addr + 8 * i`.
    pub(super) fn store_leaf_slots(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        vals: &[(u32, ScalarInfo)],
    ) {
        for (i, &(val, info)) in vals.iter().enumerate() {
            let width = mem_width(u64::from(info.ir_ty.bit_width() / 8)).expect("a scalar");
            let at = self.emit_addr(instrs, addr.at(8 * i as u64));
            self.emit_store(instrs, at, width, val);
        }
    }

    /// The leaves `store_leaf_slots` stored at `addr`.
    pub(super) fn load_leaf_slots(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        infos: &[ScalarInfo],
    ) -> Vec<(u32, ScalarInfo)> {
        let mut out = Vec::with_capacity(infos.len());
        for (i, &info) in infos.iter().enumerate() {
            let width = mem_width(u64::from(info.ir_ty.bit_width() / 8)).expect("a scalar");
            let at = self.emit_addr(instrs, addr.at(8 * i as u64));
            out.push((self.emit_load(instrs, at, width, false, info.ir_ty), info));
        }
        out
    }

    /// The leaves of `op`, a value only held in memory, read as a `dst_ty`.
    pub(super) fn transmute_from_mem(
        &mut self,
        op: &Operand<'tcx>,
        dst_ty: Ty<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        let unsupported = || format!("unsupported transmute of `{op:?}`");
        let src_ty = self.mono(op.ty(self.body, self.tcx));
        let (Operand::Copy(place) | Operand::Move(place)) = op else {
            return Err(unsupported());
        };
        let PlaceRef::Mem { addr, .. } = self.place(place, env, instrs)? else {
            return Err(unsupported());
        };
        let align = layout_of(self.tcx, src_ty)?.align.bytes();
        self.load_ty_at(instrs, addr, dst_ty, align)
    }

    /// `vals`, the leaves of a `src_ty`, stored in the frame's scratch bytes and loaded
    /// from there as a `dst_ty`.
    pub(super) fn transmute_through_scratch(
        &mut self,
        vals: Vec<(u32, ScalarInfo)>,
        src_ty: Ty<'tcx>,
        dst_ty: Ty<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        let src_layout = layout_of(self.tcx, src_ty)?;
        let dst_layout = layout_of(self.tcx, dst_ty)?;
        let need = src_layout.size.bytes().max(dst_layout.size.bytes());
        if src_layout.align.bytes() > 8
            || dst_layout.align.bytes() > 8
            || need > u64::from(self.plan.scratch_size)
        {
            return Err(format!(
                "scratch space of {need} bytes exceeds reserved {} bytes or alignment > 8",
                self.plan.scratch_size
            ));
        }
        let offset = self.plan.scratch.ok_or("no scratch bytes in the frame")?;
        let addr = self.frame_slot(offset, env, instrs)?;
        self.store_ty(instrs, addr, src_ty, vals)?;
        self.load_ty(instrs, addr, dst_ty)
    }

    /// The tag leaf of the enum `ty` at `addr`.
    pub(super) fn load_tag(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
    ) -> Result<(u32, IntTy), String> {
        let (tag, discrs) = enum_tag(self.tcx, ty)?;
        let leaf = self.tag_leaf(ty, tag, &discrs, 0, &[])?;
        Ok((self.load_leaf(instrs, addr, &leaf, u64::MAX), tag))
    }

    /// Store `discr` as the tag of the enum `ty` at `addr`.
    pub(super) fn store_tag(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
        discr: u64,
    ) -> Result<(), String> {
        let (tag_ty, discrs) = enum_tag(self.tcx, ty)?;
        let leaf = self.tag_leaf(ty, tag_ty, &discrs, 0, &[])?;
        if let Some((offset, width, _)) = leaf.slot {
            // `discr` is held at the type of the tag leaf, which may be narrower.
            let spare = 64 - tag_ty.bit_width();
            let discr = match (leaf.niche, tag_ty.is_signed()) {
                // The fields of the untagged variant say that it is the one.
                (Some(niche), _) if discr == niche.untagged => return Ok(()),
                (Some(niche), _) => niche.start.wrapping_add(discr - niche.first),
                (None, true) => ((discr << spare) as i64 >> spare) as u64,
                (None, false) => discr,
            };
            let val = self.emit_const(instrs, width_ty(width), discr);
            let at = self.emit_addr(instrs, addr.at(u64::from(offset)));
            self.emit_store(instrs, at, width, val);
        }
        Ok(())
    }

    /// Store `vals`, the leaves of a value, as the `ty` at `addr`.
    pub(super) fn store_ty(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
        vals: Vec<(u32, ScalarInfo)>,
    ) -> Result<(), String> {
        self.store_ty_at(instrs, addr, ty, vals, u64::MAX)
    }

    /// Store `vals` as a `ty` at `addr`, which is only known to be aligned to `align`.
    pub(super) fn store_ty_at(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
        vals: Vec<(u32, ScalarInfo)>,
        align: u64,
    ) -> Result<(), String> {
        let leaves = self.leaves_of(ty)?;
        if leaves.len() != vals.len() {
            return Err(format!(
                "{} scalars stored as a `{ty}`, which holds {}",
                vals.len(),
                leaves.len()
            ));
        }
        let mut coerced = Vec::with_capacity(vals.len());
        for (leaf, &(val, info)) in leaves.iter().zip(&vals) {
            coerced.push(self.coerce(instrs, val, info, leaf.info.ir_ty));
        }
        // A niche is among the bytes of a field, so its tag is stored after the fields; and
        // after the tag of an enum in that field, which may use the same bytes and whose
        // leaves come later.
        let fields_then_niches = (0..leaves.len())
            .filter(|&i| leaves[i].niche.is_none())
            .chain(
                (0..leaves.len())
                    .rev()
                    .filter(|&i| leaves[i].niche.is_some()),
            );
        for i in fields_then_niches {
            let leaf = &leaves[i];
            let Some((offset, width, _)) = leaf.slot else {
                continue;
            };
            // What must hold for the leaf to be stored, as far as the tags are not
            // constants: every variant around it is the one its enum is in.
            let mut conds: Vec<u32> = Vec::new();
            let mut inactive = false;
            for &(tag, discr) in &leaf.guards {
                let tag_ty = leaves[tag].info.ir_ty;
                match self.consts[coerced[tag] as usize] {
                    Some(c) if c == discr => {}
                    Some(_) => inactive = true,
                    None => conds.push(self.emit_binary_const(
                        instrs,
                        BinOpV2::Eq,
                        tag_ty,
                        coerced[tag],
                        discr,
                    )),
                }
            }
            let mut val_ty = leaf.info.ir_ty;
            let mut val = coerced[i];
            if let Some(niche) = leaf.niche {
                // The tag of any variant but the untagged one, whose fields stay.
                let wide = width_ty(width);
                let first = niche.start.wrapping_sub(niche.first);
                match self.consts[val as usize] {
                    Some(c) if c == niche.untagged => inactive = true,
                    Some(c) => val = self.emit_const(instrs, wide, first.wrapping_add(c)),
                    None => {
                        let tagged = self.emit_binary_const(
                            instrs,
                            BinOpV2::Ne,
                            val_ty,
                            val,
                            niche.untagged,
                        );
                        conds.push(tagged);
                        let unsigned = unsigned_for(val_ty);
                        let tag = self.emit_cast(instrs, val, val_ty, unsigned, false);
                        let tag = self.emit_cast(instrs, tag, unsigned, wide, false);
                        val = self.emit_binary_const(instrs, BinOpV2::Add, wide, tag, first);
                    }
                }
                val_ty = wide;
            }
            if inactive {
                continue;
            }
            if width.bits() > val_ty.bit_width() {
                val = self.emit_cast(instrs, val, val_ty, width_ty(width), val_ty.is_signed());
                val_ty = width_ty(width);
            }
            let at = addr.at(u64::from(offset));
            if let Some(all) = conds
                .into_iter()
                .reduce(|acc, cond| self.emit_binary(instrs, BinOpV2::And, IntTy::U32, acc, cond))
            {
                // The bytes belong to something else unless every condition holds: keep
                // them.
                let old = self.load_at(instrs, at, width, false, val_ty, align);
                let bit = self.emit_cast(instrs, all, IntTy::U32, val_ty, false);
                let zero = self.emit_const(instrs, val_ty, 0);
                let mask = self.emit_binary(instrs, BinOpV2::Sub, val_ty, zero, bit);
                let diff = self.emit_binary(instrs, BinOpV2::Xor, val_ty, old, val);
                let diff = self.emit_binary(instrs, BinOpV2::And, val_ty, diff, mask);
                val = self.emit_binary(instrs, BinOpV2::Xor, val_ty, old, diff);
            }
            self.store_at(instrs, at, width, val, val_ty, align);
        }
        Ok(())
    }

    /// Reinterpret `vals`, the leaves of a `src_ty`, as a `dst_ty` whose scalars sit at the
    /// same offsets with the same widths.
    pub(super) fn transmute(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        vals: &[(u32, ScalarInfo)],
        src_ty: Ty<'tcx>,
        dst_ty: Ty<'tcx>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        let src = self.leaves_of(src_ty)?;
        let dst = self.leaves_of(dst_ty)?;
        let plain = |leaf: &MemLeaf| {
            (leaf.niche.is_none() && leaf.guards.is_empty())
                .then_some(leaf.slot)
                .flatten()
        };
        let same = src.len() == dst.len()
            && src.len() == vals.len()
            && src
                .iter()
                .zip(&dst)
                .all(|(s, d)| match (plain(s), plain(d)) {
                    (Some(s), Some(d)) => (s.0, s.1) == (d.0, d.1),
                    _ => false,
                });
        if !same {
            return Err(format!(
                "`{src_ty}` and `{dst_ty}` are laid out differently"
            ));
        }
        let mut out = Vec::with_capacity(dst.len());
        for (&(val, info), to) in vals.iter().zip(&dst) {
            out.push((
                self.emit_cast(instrs, val, info.ir_ty, to.info.ir_ty, false),
                to.info,
            ));
        }
        Ok(out)
    }

    /// Copy `size` bytes between places that do not overlap and are aligned to `align`.
    pub(super) fn copy_mem(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        dst: MemAddr,
        src: MemAddr,
        size: u64,
        align: u64,
    ) -> Result<(), String> {
        let chunk = align.min(4);
        let width = mem_width(chunk)?;
        if size / chunk > INLINE_COPY_CHUNKS {
            let count = self.emit_const(instrs, IntTy::U32, size / chunk);
            self.copy_chunks(instrs, dst, src, count, width, false);
            return Ok(());
        }
        for i in 0..size / chunk {
            let from = self.emit_addr(instrs, src.at(i * chunk));
            let val = self.emit_load(instrs, from, width, false, width_ty(width));
            let to = self.emit_addr(instrs, dst.at(i * chunk));
            self.emit_store(instrs, to, width, val);
        }
        Ok(())
    }

    /// Copy `count` chunks of `width` from `src` to `dst`: lowest address first, or as if
    /// through a buffer when `overlapping`.
    fn copy_chunks(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        dst: MemAddr,
        src: MemAddr,
        count: u32,
        width: MemWidth,
        overlapping: bool,
    ) {
        self.uses_linear_mem = true;
        let callee = self.helpers.copy(width, overlapping);
        let args = vec![
            self.emit_addr(instrs, dst),
            self.emit_addr(instrs, src),
            count,
        ];
        let dst = self.alloc_val(IntTy::U32);
        instrs.push(InstrV2::Call { dst, callee, args });
    }

    /// Copy `count` values of the type `src` points to; the ranges may overlap only when
    /// `overlapping`.
    pub(super) fn copy_values(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        dst: u32,
        src: &Operand<'tcx>,
        src_val: u32,
        count: u32,
        overlapping: bool,
    ) -> Result<(), String> {
        let layout = layout_of(self.tcx, self.pointee_ty(src)?)?;
        let (size, align) = (layout.size.bytes(), layout.align.bytes());
        let (dst, src) = (
            MemAddr {
                base: dst,
                offset: 0,
            },
            MemAddr {
                base: src_val,
                offset: 0,
            },
        );
        let chunk = align.min(4);
        let width = mem_width(chunk)?;
        let chunks = match self.consts[count as usize] {
            Some(count) if !overlapping => {
                return self.copy_mem(instrs, dst, src, count * size, align);
            }
            // Every load before the first store, so an overlap cannot be seen.
            Some(count) if count * size / chunk <= INLINE_COPY_CHUNKS => {
                let mut vals = Vec::new();
                for i in 0..count * size / chunk {
                    let from = self.emit_addr(instrs, src.at(i * chunk));
                    vals.push(self.emit_load(instrs, from, width, false, width_ty(width)));
                }
                for (i, val) in (0..).zip(vals) {
                    let to = self.emit_addr(instrs, dst.at(i * chunk));
                    self.emit_store(instrs, to, width, val);
                }
                return Ok(());
            }
            _ if size == 0 => return Ok(()),
            _ => self.mul_const(instrs, count, size / chunk),
        };
        self.copy_chunks(instrs, dst, src, chunks, width, overlapping);
        Ok(())
    }

    /// The bytes of constant `c`, which holds no pointer.
    fn const_bytes(&mut self, c: &mir::ConstOperand<'tcx>) -> Result<Vec<u8>, String> {
        let unreadable = || format!("could not evaluate MIR constant `{c:?}`");
        let konst = self.mono(c.const_);
        let size = layout_of(self.tcx, konst.ty())?.size;
        let val = konst
            .eval(self.tcx, ty::TypingEnv::fully_monomorphized(), c.span)
            .map_err(|_| unreadable())?;
        self.value_bytes(val, size).ok_or_else(unreadable)
    }

    /// The `size` bytes of constant `val`, which holds no pointer.
    pub(super) fn value_bytes(
        &mut self,
        val: ConstValue,
        size: rustc_abi::Size,
    ) -> Option<Vec<u8>> {
        match val {
            ConstValue::ZeroSized => Some(Vec::new()),
            ConstValue::Scalar(scalar) => {
                let int = scalar
                    .try_to_scalar_int()
                    .ok()
                    .filter(|int| int.size() == size)?;
                Some(int.to_bits(size).to_le_bytes()[..size.bytes() as usize].to_vec())
            }
            ConstValue::Indirect { alloc_id, offset } => self
                .static_bytes(alloc_id, offset.bytes(), size.bytes())
                .ok(),
            _ => None,
        }
    }

    /// Append the leaves of the `ty` that `bytes` are, each a scalar in a place of its own.
    pub(super) fn leaves_from_bytes(
        &mut self,
        ty: Ty<'tcx>,
        bytes: &[u8],
        instrs: &mut Vec<InstrV2>,
        out: &mut Vec<(u32, ScalarInfo)>,
    ) -> Result<(), String> {
        for leaf in self.leaves_of(ty)? {
            let plain = leaf
                .slot
                .filter(|_| leaf.niche.is_none() && leaf.guards.is_empty());
            let held = plain.and_then(|(offset, width, _)| {
                let at = offset as usize;
                bytes.get(at..at + width.bytes() as usize)
            });
            let Some(held) = held else {
                return Err(format!("a constant `{ty}` is not its scalars"));
            };
            let mut le = [0u8; 8];
            le[..held.len()].copy_from_slice(held);
            let val = u64::from_le_bytes(le);
            out.push((self.emit_const(instrs, leaf.info.ir_ty, val), leaf.info));
        }
        Ok(())
    }

    /// Assign operand `op` to the `ty` at `addr`.
    fn assign_operand_mem(
        &mut self,
        addr: MemAddr,
        ty: Ty<'tcx>,
        op: &Operand<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(), String> {
        let layout = layout_of(self.tcx, ty)?;
        let (size, align) = (layout.size.bytes(), layout.align.bytes());
        if size == 0 {
            return Ok(());
        }
        if lower_shape(self.tcx, ty).is_ok() {
            let vals = self.eval_operand_leaves(op, env, instrs)?;
            return self.store_ty(instrs, addr, ty, vals);
        }
        match op {
            Operand::Copy(place) | Operand::Move(place) => match self.place(place, env, instrs)? {
                PlaceRef::Mem { addr: src, .. } => self.copy_mem(instrs, addr, src, size, align),
                PlaceRef::Leaves { .. } => {
                    Err(format!("internal error: `{place:?}` is not in memory"))
                }
            },
            Operand::Constant(c) => {
                let chunk = align.min(4) as usize;
                let width = mem_width(chunk as u64)?;
                if size / chunk as u64 > MAX_INLINE_CHUNKS {
                    // Too long to store piece by piece: a copy out of the static data.
                    let val = self.mono(c.const_).eval(
                        self.tcx,
                        ty::TypingEnv::fully_monomorphized(),
                        c.span,
                    );
                    let Ok(ConstValue::Indirect { alloc_id, offset }) = val else {
                        return Err(format!("a constant of {size} bytes"));
                    };
                    let base = self.static_address(alloc_id)?;
                    let base = self.emit_const(instrs, IntTy::U32, u64::from(base));
                    let src = MemAddr { base, offset: 0 }.at(offset.bytes());
                    return self.copy_mem(instrs, addr, src, size, align);
                }
                let bytes = self.const_bytes(c)?;
                if bytes.len() as u64 != size {
                    return Err(format!("a constant of {size} bytes"));
                }
                for (i, piece) in bytes.chunks(chunk).enumerate() {
                    let mut le = [0u8; 8];
                    le[..chunk].copy_from_slice(piece);
                    let val = self.emit_const(instrs, width_ty(width), u64::from_le_bytes(le));
                    let to = self.emit_addr(instrs, addr.at((i * chunk) as u64));
                    self.emit_store(instrs, to, width, val);
                }
                Ok(())
            }
            _ => Err(format!("unsupported MIR operand `{op:?}`")),
        }
    }

    /// Assign `rv` to the `ty` at `addr`.
    pub(super) fn assign_mem(
        &mut self,
        addr: MemAddr,
        ty: Ty<'tcx>,
        rv: &Rvalue<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(), String> {
        let layout = layout_of(self.tcx, ty)?;
        if layout.size.bytes() == 0 {
            return Ok(());
        }
        if let Ok(shape) = lower_shape(self.tcx, ty) {
            let vals = self.eval_rvalue_leaves(rv, &shape, env, instrs)?;
            return self.store_ty(instrs, addr, ty, vals);
        }
        // A value with an array in it is built where it lives.
        let unsupported = || format!("unsupported MIR rvalue `{rv:?}` for a `{ty}`");
        let stride_of = |elem: Ty<'tcx>| layout_of(self.tcx, elem).map(|l| l.size.bytes());
        match rv {
            Rvalue::Use(op, _) => self.assign_operand_mem(addr, ty, op, env, instrs),
            Rvalue::Cast(CastKind::Transmute, op, _) => {
                let src_ty = self.mono(op.ty(self.body, self.tcx));
                let align = layout.align.bytes();
                if lower_shape(self.tcx, src_ty).is_ok() {
                    // The scalars of the source, written where its own layout puts them.
                    let vals = self.eval_operand_leaves(op, env, instrs)?;
                    return self.store_ty_at(instrs, addr, src_ty, vals, align);
                }
                let (Operand::Copy(place) | Operand::Move(place)) = op else {
                    return Err(unsupported());
                };
                let PlaceRef::Mem { addr: src, .. } = self.place(place, env, instrs)? else {
                    return Err(unsupported());
                };
                let align = align.min(layout_of(self.tcx, src_ty)?.align.bytes());
                self.copy_mem(instrs, addr, src, layout.size.bytes(), align)
            }
            Rvalue::Repeat(op, _) => {
                let TyKind::Array(elem, count) = *ty.kind() else {
                    return Err(unsupported());
                };
                let count = count
                    .try_to_target_usize(self.tcx)
                    .ok_or_else(unsupported)?;
                let stride = stride_of(elem)?;
                let elem_layout = layout_of(self.tcx, elem)?;
                let chunk = elem_layout.align.bytes().min(4);
                let chunks = stride / chunk;
                if count > 1 && count * chunks > INLINE_COPY_CHUNKS {
                    // The first element, then a copy onto the next that repeats it.
                    self.assign_operand_mem(addr, elem, op, env, instrs)?;
                    let n = self.emit_const(instrs, IntTy::U32, (count - 1) * chunks);
                    let width = mem_width(chunk)?;
                    self.copy_chunks(instrs, addr.at(stride), addr, n, width, false);
                } else if lower_shape(self.tcx, elem).is_ok() {
                    let vals = self.eval_operand_leaves(op, env, instrs)?;
                    for i in 0..count {
                        self.store_ty(instrs, addr.at(i * stride), elem, vals.clone())?;
                    }
                } else {
                    for i in 0..count {
                        self.assign_operand_mem(addr.at(i * stride), elem, op, env, instrs)?;
                    }
                }
                Ok(())
            }
            Rvalue::Aggregate(kind, ops) => match **kind {
                AggregateKind::Array(elem) => {
                    let elem = self.mono(elem);
                    let stride = stride_of(elem)?;
                    for (i, op) in ops.iter().enumerate() {
                        self.assign_operand_mem(addr.at(i as u64 * stride), elem, op, env, instrs)?;
                    }
                    Ok(())
                }
                AggregateKind::Tuple
                | AggregateKind::Closure(..)
                | AggregateKind::Adt(_, _, _, _, None)
                    if !ty.is_enum() =>
                {
                    let tys = struct_field_tys(self.tcx, ty);
                    if tys.len() != ops.len() {
                        return Err(unsupported());
                    }
                    for (i, (op, field_ty)) in ops.iter().zip(tys).enumerate() {
                        let at = addr.at(layout.fields.offset(i).bytes());
                        self.assign_operand_mem(at, field_ty, op, env, instrs)?;
                    }
                    Ok(())
                }
                // A union: the one field it is built from.
                AggregateKind::Adt(_, _, _, _, Some(active)) => {
                    let tys = struct_field_tys(self.tcx, ty);
                    let (Some(&field_ty), [op]) = (tys.get(active.as_usize()), &ops.raw[..]) else {
                        return Err(unsupported());
                    };
                    self.assign_operand_mem(addr, field_ty, op, env, instrs)
                }
                // An enum: the fields of the variant, then the tag, which may be told by
                // bytes among them.
                AggregateKind::Adt(_, variant, _, _, None) => {
                    let TyKind::Adt(def, args) = *ty.kind() else {
                        return Err(unsupported());
                    };
                    let typing_env = ty::TypingEnv::fully_monomorphized();
                    let cx = LayoutCx::new(self.tcx, typing_env);
                    let fields = &def.variant(variant).fields;
                    if fields.len() != ops.len() {
                        return Err(unsupported());
                    }
                    let in_variant = layout.for_variant(&cx, variant);
                    for (i, (op, field)) in ops.iter().zip(fields).enumerate() {
                        let field_ty = field.ty(self.tcx, args);
                        let field_ty = self.tcx.normalize_erasing_regions(typing_env, field_ty);
                        let at = addr.at(in_variant.fields.offset(i).bytes());
                        self.assign_operand_mem(at, field_ty, op, env, instrs)?;
                    }
                    let (_, discrs) = enum_tag(self.tcx, ty)?;
                    self.store_tag(instrs, addr, ty, discrs[variant.as_usize()])
                }
                _ => Err(unsupported()),
            },
            _ => Err(unsupported()),
        }
    }

    pub(super) fn read_sp(
        &mut self,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<u32, String> {
        Ok(self.read_slot(self.sp_slot, env, instrs)?.0)
    }

    /// The stack pointer for a callee: the bottom of this function's frame.
    pub(super) fn callee_sp(
        &mut self,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<u32, String> {
        let base = self.read_sp(env, instrs)?;
        let offset = 0u32.wrapping_sub(self.plan.frame_size);
        Ok(self.emit_addr(instrs, MemAddr { base, offset }))
    }

    pub(super) fn frame_addr(
        &mut self,
        local: MemLocal<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<MemAddr, String> {
        if local.at_ret {
            let (base, _) = self.read_slot(self.ret_slot, env, instrs)?;
            return Ok(MemAddr { base, offset: 0 });
        }
        if let Some((alloc, offset)) = local.in_data {
            let base = self.static_address(alloc)?;
            let base = self.emit_const(instrs, IntTy::U32, u64::from(base));
            return Ok(MemAddr { base, offset: 0 }.at(offset));
        }
        match local.offset {
            // Any aligned address other than null serves a value with no bytes.
            None => Ok(MemAddr {
                base: self.emit_const(instrs, IntTy::U32, 8),
                offset: 0,
            }),
            Some(offset) => self.frame_slot(offset, env, instrs),
        }
    }

    /// The address of the frame's byte `offset`.
    pub(super) fn frame_slot(
        &mut self,
        offset: u32,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<MemAddr, String> {
        Ok(MemAddr {
            base: self.read_sp(env, instrs)?,
            offset: offset.wrapping_sub(self.plan.frame_size),
        })
    }

    /// The leaves of the whole of `local`.
    pub(super) fn local_leaves(
        &mut self,
        local: Local,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        self.note_read(local)?;
        if let Some(&in_frame) = self.plan.mem_locals.get(&local) {
            let addr = self.frame_addr(in_frame, env, instrs)?;
            return self.load_ty(instrs, addr, in_frame.ty);
        }
        if let Some(why) = self.unsupported.get(&local) {
            return Err(format!("local {local:?}: {why}"));
        }
        let count = self.leaves.get(&local).map_or(0, Vec::len) as u32;
        slots_of(LocalSlot { local, leaf: 0 }, count)
            .map(|slot| self.read_slot(slot, env, instrs))
            .collect()
    }

    /// The lowering reads `local`, so no assignment to it may have been dropped as dead: the
    /// analysis that drops them and the lowering must agree on what a read is.
    pub(super) fn note_read(&self, local: Local) -> Result<(), String> {
        if self.plan.dead_locals.contains(&local) {
            return Err(format!(
                "internal error: an assignment to {local:?} was dropped, but it is read"
            ));
        }
        Ok(())
    }

    /// Where `place`, which is read or has its address taken, lives.
    pub(super) fn place(
        &mut self,
        place: &Place<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<PlaceRef<'tcx>, String> {
        self.note_read(place.local)?;
        self.place_inner(place, env, instrs, true)
    }

    /// Where `place` lives when a raw pointer is formed from it: dynamic array indexing is
    /// not recorded for `frame`, because raw pointers may walk across sibling fields.
    pub(super) fn place_raw(
        &mut self,
        place: &Place<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<PlaceRef<'tcx>, String> {
        self.note_read(place.local)?;
        self.place_inner(place, env, instrs, false)
    }

    /// Where `place`, which is assigned, lives, computing its address when that is in
    /// linear memory.
    pub(super) fn place_mut(
        &mut self,
        place: &Place<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<PlaceRef<'tcx>, String> {
        self.place_inner(place, env, instrs, true)
    }

    fn place_inner(
        &mut self,
        place: &Place<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
        track_indexed: bool,
    ) -> Result<PlaceRef<'tcx>, String> {
        let unsupported = || format!("unsupported MIR place projection: {place:?}");
        let decl_ty = self.mono(self.body.local_decls[place.local].ty);
        let mut rest: &[mir::PlaceElem<'tcx>] = place.projection;
        let (mut addr, mut ty, mut len);
        let track = if let Some(ProjectionElem::Deref) = rest.first() {
            rest = &rest[1..];
            let ptr = self.local_leaves(place.local, env, instrs)?;
            let Some(&(base, _)) = ptr.first() else {
                return Err(unsupported());
            };
            addr = MemAddr { base, offset: 0 };
            ty = decl_ty.builtin_deref(true).ok_or_else(unsupported)?;
            len = ptr.get(1).map(|&(len, _)| len);
            track_indexed && !matches!(decl_ty.kind(), TyKind::RawPtr(..))
        } else if let Some(&in_frame) = self.plan.mem_locals.get(&place.local) {
            addr = self.frame_addr(in_frame, env, instrs)?;
            ty = decl_ty;
            len = None;
            track_indexed
        } else {
            if let Some(why) = self.unsupported.get(&place.local) {
                return Err(format!("local {:?}: {why}", place.local));
            }
            let (first, shape) = resolve_leaves(place, &self.shapes)?;
            return Ok(PlaceRef::Leaves { first, shape });
        };

        let cx = LayoutCx::new(self.tcx, ty::TypingEnv::fully_monomorphized());
        let mut variant: Option<VariantIdx> = None;
        for elem in rest {
            match *elem {
                ProjectionElem::Field(field, field_ty) => {
                    let layout = layout_of(self.tcx, ty)?;
                    let layout = match variant.take() {
                        Some(v) => layout.for_variant(&cx, v),
                        None => layout,
                    };
                    addr = addr.at(layout.fields.offset(field.as_usize()).bytes());
                    ty = self.mono(field_ty);
                }
                ProjectionElem::Downcast(_, v) => variant = Some(v),
                ProjectionElem::Index(_) | ProjectionElem::ConstantIndex { .. } => {
                    let (elem_ty, array_len) = match *ty.kind() {
                        TyKind::Array(elem_ty, n) => (elem_ty, n.try_to_target_usize(self.tcx)),
                        TyKind::Slice(elem_ty) => (elem_ty, None),
                        _ => return Err(unsupported()),
                    };
                    let stride = layout_of(self.tcx, elem_ty)?.size.bytes();
                    match *elem {
                        ProjectionElem::Index(index) => {
                            let Some(&(index, _)) = self.local_leaves(index, env, instrs)?.first()
                            else {
                                return Err(unsupported());
                            };
                            let scaled = self.mul_const(instrs, index, stride);
                            addr = match self.consts[scaled as usize] {
                                Some(c) => addr.at(c),
                                None => {
                                    let add = BinOpV2::Add;
                                    let sum = self.emit_binary(
                                        instrs,
                                        add,
                                        IntTy::U32,
                                        addr.base,
                                        scaled,
                                    );
                                    // A checked index stays in its array.
                                    // Offsets below the stack pointer wrap around.
                                    let from = addr.offset as i32;
                                    let bytes = array_len.and_then(|n| n.checked_mul(stride));
                                    let bytes = bytes.and_then(|bytes| i32::try_from(bytes).ok());
                                    if track {
                                        if let Some(to) = bytes.and_then(|b| from.checked_add(b)) {
                                            self.indexed.push(frame::Indexed {
                                                sum,
                                                base: addr.base,
                                                array: (from, to),
                                                stride: stride as i32,
                                            });
                                        }
                                    }
                                    MemAddr {
                                        base: sum,
                                        offset: addr.offset,
                                    }
                                }
                            };
                        }
                        ProjectionElem::ConstantIndex {
                            offset,
                            from_end: false,
                            ..
                        } => addr = addr.at(offset * stride),
                        ProjectionElem::ConstantIndex { offset, .. } => match array_len {
                            Some(n) => addr = addr.at(n.wrapping_sub(offset) * stride),
                            None => {
                                let len = len.ok_or_else(unsupported)?;
                                let index = self.emit_binary_const(
                                    instrs,
                                    BinOpV2::Sub,
                                    IntTy::U32,
                                    len,
                                    offset,
                                );
                                let scaled = self.mul_const(instrs, index, stride);
                                addr.base = self.emit_binary(
                                    instrs,
                                    BinOpV2::Add,
                                    IntTy::U32,
                                    addr.base,
                                    scaled,
                                );
                            }
                        },
                        _ => unreachable!(),
                    }
                    ty = elem_ty;
                    len = None;
                }
                ProjectionElem::Subslice { from, to, from_end } => {
                    let (elem_ty, array_len) = match *ty.kind() {
                        TyKind::Array(elem_ty, n) => (elem_ty, n.try_to_target_usize(self.tcx)),
                        TyKind::Slice(elem_ty) => (elem_ty, None),
                        _ => return Err(unsupported()),
                    };
                    addr = addr.at(from * layout_of(self.tcx, elem_ty)?.size.bytes());
                    match (array_len, from_end) {
                        (Some(n), true) => ty = Ty::new_array(self.tcx, elem_ty, n - from - to),
                        (Some(_), false) => ty = Ty::new_array(self.tcx, elem_ty, to - from),
                        // `to` counts back from the end of a slice.
                        (None, true) => {
                            let whole = len.ok_or_else(unsupported)?;
                            len = Some(self.emit_binary_const(
                                instrs,
                                BinOpV2::Sub,
                                IntTy::U32,
                                whole,
                                from + to,
                            ));
                        }
                        (None, false) => return Err(unsupported()),
                    }
                }
                _ => return Err(unsupported()),
            }
        }
        if variant.is_some() {
            return Err(unsupported());
        }
        Ok(PlaceRef::Mem { addr, ty, len })
    }
}
