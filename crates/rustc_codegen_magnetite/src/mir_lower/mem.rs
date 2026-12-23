//! Values in linear memory: which locals of a function live in its stack frame, where the
//! scalars of a type sit in memory, and the loads, stores and copies through an address.
//!
//! The stack is the top of linear memory and grows down. A function that has a frame, or
//! calls one that has, takes the stack pointer as its first `MiniIR v2` parameter: the lowest
//! address its caller uses. Memory layouts are rustc's, so sizes and offsets the MIR
//! computes hold.

use super::*;
use rustc_abi::{Primitive, TagEncoding, VariantIdx, Variants};
use rustc_middle::mir::visit::{PlaceContext, Visitor};
use rustc_middle::mir::Location;
use rustc_middle::ty::layout::{LayoutCx, TyAndLayout};

/// Loads and stores one copy, constant or array initializer may expand to.
const MAX_INLINE_CHUNKS: u64 = 256;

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

fn width_ty(width: MemWidth) -> IntTy {
    match width {
        MemWidth::Byte => IntTy::U8,
        MemWidth::Half => IntTy::U16,
        MemWidth::Word => IntTy::U32,
        MemWidth::DWord => IntTy::U64,
    }
}

/// The types of the fields `lower_shape` gives struct-like `ty`, in its order.
fn struct_field_tys<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Vec<Ty<'tcx>> {
    let typing_env = ty::TypingEnv::fully_monomorphized();
    match ty.kind() {
        TyKind::Tuple(fields) => fields.iter().collect(),
        TyKind::Closure(_, args) => args.as_closure().upvar_tys().iter().collect(),
        TyKind::Adt(def, args) if def.is_struct() => def
            .non_enum_variant()
            .fields
            .iter()
            .map(|f| tcx.normalize_erasing_regions(typing_env, f.ty(tcx, *args)))
            .collect(),
        _ => Vec::new(),
    }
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

/// Where one leaf of a type's `Shape` sits in a value of that type in memory.
struct MemLeaf {
    /// Offset, width and whether a load sign-extends; `None` for a leaf memory does not
    /// hold, whose value is `fixed` (the tag of an enum laid out as its only variant).
    slot: Option<(u32, MemWidth, bool)>,
    fixed: u64,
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
}

/// What is decided about one function before any function is lowered.
pub(super) struct FramePlan<'tcx> {
    pub reachable: Vec<BasicBlock>,
    pub doomed: BTreeSet<BasicBlock>,
    /// Statements, by block and index, that assign a local nothing reads.
    pub dead: BTreeSet<(BasicBlock, usize)>,
    pub mem_locals: HashMap<Local, MemLocal<'tcx>>,
    /// Bytes of the frame, a multiple of 8.
    pub frame_size: u32,
    /// Set if the frame layout exceeds `i32::MAX`.
    pub frame_overflow: bool,
    /// The functions of the module that live blocks call.
    pub callees: Vec<Instance<'tcx>>,
}

struct LocalsIn(Vec<Local>);

impl<'tcx> Visitor<'tcx> for LocalsIn {
    fn visit_local(&mut self, local: Local, _: PlaceContext, _: Location) {
        self.0.push(local);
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
        _ => None,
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
        _ => {}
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

        let mut used = read;
        let mut address_taken: BTreeSet<Local> = BTreeSet::new();
        let mut callees = Vec::new();
        for &bb in &live {
            let data = &body.basic_blocks[bb];
            for (i, stmt) in data.statements.iter().enumerate() {
                if dead.contains(&(bb, i)) {
                    continue;
                }
                used.extend(stmt_reads_def(stmt).1);
                if let StatementKind::Assign(assign) = &stmt.kind {
                    if let Rvalue::Ref(_, _, place) | Rvalue::RawPtr(_, place) = &assign.1 {
                        if !place.is_indirect() {
                            address_taken.insert(place.local);
                        }
                    }
                }
            }
            let term = data.terminator();
            used.extend(term_reads_def(term).1);
            if let TerminatorKind::Call { func, target, .. } = &term.kind {
                let func_ty = mono_in(tcx, instance, func.ty(body, tcx));
                if let Ok(Callee::Function(callee)) =
                    classify_callee(tcx, func_ty, target.is_none())
                {
                    callees.push(callee);
                }
            }
        }

        let mut mem_locals = HashMap::new();
        let max_frame = i32::MAX as u64;
        let mut frame_overflow = false;
        let mut frame_size = 0u64;
        for local in body.local_decls.indices() {
            if !used.contains(&local) {
                continue;
            }
            let ty = mono_in(tcx, instance, body.local_decls[local].ty);
            // A value with an array in it has no leaves to keep in SSA values.
            if !address_taken.contains(&local) && lower_shape(tcx, ty).is_ok() {
                continue;
            }
            let Ok(layout) = layout_of(tcx, ty) else {
                continue;
            };
            let (size, align) = (layout.size.bytes(), layout.align.bytes());
            if !layout.is_sized() || align > 8 || size > u64::from(u32::MAX / 2) {
                continue;
            }
            let offset = if size == 0 {
                None
            } else {
                let at = frame_size.checked_next_multiple_of(align);
                let next = at.and_then(|a| a.checked_add(size));
                match (at, next) {
                    (Some(at), Some(next)) if next <= max_frame => {
                        frame_size = next;
                        Some(at as u32)
                    }
                    _ => {
                        frame_overflow = true;
                        None
                    }
                }
            };
            mem_locals.insert(local, MemLocal { offset, ty });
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
            mem_locals,
            frame_size,
            frame_overflow,
            callees,
        }
    }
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
    fn mem_leaves(
        &self,
        ty: Ty<'tcx>,
        shape: &Shape,
        base: u32,
        guards: &mut Vec<(usize, u64)>,
        out: &mut Vec<MemLeaf>,
    ) -> Result<(), String> {
        let tcx = self.tcx;
        let word = |offset: u32, info: ScalarInfo, guards: &[(usize, u64)]| MemLeaf {
            slot: Some((offset, MemWidth::Word, false)),
            fixed: 0,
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
                    self.mem_leaves(field_ty, field, at, guards, out)?;
                }
            }
            Shape::Enum { tag, variants } => {
                let TyKind::Adt(def, args) = ty.kind() else {
                    return Err(unsupported_ty(ty));
                };
                let typing_env = ty::TypingEnv::fully_monomorphized();
                let cx = LayoutCx::new(tcx, typing_env);
                let layout = layout_of(tcx, ty)?;
                let tag_info = int_scalar_info(*tag);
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
                            info,
                            guards: Vec::new(),
                        });
                    }
                };
                match &layout.variants {
                    Variants::Multiple {
                        tag: tag_scalar,
                        tag_encoding: TagEncoding::Direct,
                        tag_field,
                        ..
                    } => {
                        let Primitive::Int(int, signed) = tag_scalar.primitive() else {
                            return Err(unsupported_ty(ty));
                        };
                        let at = base + layout.fields.offset(tag_field.as_usize()).bytes() as u32;
                        out.push(MemLeaf {
                            slot: Some((at, mem_width(int.size().bytes())?, signed)),
                            fixed: 0,
                            info: tag_info,
                            guards: guards.clone(),
                        });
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
                                self.mem_leaves(field_ty, field, at, guards, out)?;
                            }
                            if with_data > 1 {
                                guards.pop();
                            }
                        }
                    }
                    Variants::Single { index } => {
                        let only = index.as_usize();
                        out.push(MemLeaf {
                            slot: None,
                            fixed: variants.get(only).map_or(0, |v| v.discr),
                            info: tag_info,
                            guards: Vec::new(),
                        });
                        for (v, variant) in variants.iter().enumerate() {
                            if v != only {
                                absent(&variant.fields, out);
                                continue;
                            }
                            for (i, (field, field_ty)) in
                                variant.fields.iter().zip(field_tys(v)).enumerate()
                            {
                                let at = base + layout.fields.offset(i).bytes() as u32;
                                self.mem_leaves(field_ty, field, at, guards, out)?;
                            }
                        }
                    }
                    Variants::Empty => {
                        absent(&[Shape::Scalar(tag_info)], out);
                        for variant in variants {
                            absent(&variant.fields, out);
                        }
                    }
                    Variants::Multiple { .. } => {
                        return Err(format!(
                            "enum `{ty}`, whose layout has no tag of its own, in linear memory"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn leaves_of(&self, ty: Ty<'tcx>) -> Result<Vec<MemLeaf>, String> {
        let shape = lower_shape(self.tcx, ty)?;
        let mut out = Vec::new();
        self.mem_leaves(ty, &shape, 0, &mut Vec::new(), &mut out)?;
        if out.len() != shape.leaf_count() as usize {
            return Err(format!("internal error: memory layout of `{ty}`"));
        }
        Ok(out)
    }

    /// The leaves of the `ty` at `addr`.
    pub(super) fn load_ty(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        let mut out = Vec::new();
        for leaf in self.leaves_of(ty)? {
            let ir_ty = leaf.info.ir_ty;
            let val = match leaf.slot {
                None => self.emit_const(instrs, ir_ty, leaf.fixed),
                Some((offset, width, signed)) => {
                    let at = self.emit_addr(instrs, addr.at(u64::from(offset)));
                    self.emit_load(instrs, at, width, signed, ir_ty)
                }
            };
            out.push((val, leaf.info));
        }
        Ok(out)
    }

    /// The tag leaf of the enum `ty` at `addr`.
    pub(super) fn load_tag(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
    ) -> Result<(u32, IntTy), String> {
        if !ty.is_enum() {
            return Err(format!("discriminant of `{ty}`, which is not an enum"));
        }
        let leaves = self.leaves_of(ty)?;
        let tag = &leaves[0];
        let ir_ty = tag.info.ir_ty;
        let val = match tag.slot {
            None => self.emit_const(instrs, ir_ty, tag.fixed),
            Some((offset, width, signed)) => {
                let at = self.emit_addr(instrs, addr.at(u64::from(offset)));
                self.emit_load(instrs, at, width, signed, ir_ty)
            }
        };
        Ok((val, ir_ty))
    }

    /// Store `discr` as the tag of the enum `ty` at `addr`.
    pub(super) fn store_tag(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        addr: MemAddr,
        ty: Ty<'tcx>,
        discr: u64,
    ) -> Result<(), String> {
        let leaves = self.leaves_of(ty)?;
        if let Some((offset, width, _)) = leaves[0].slot {
            // `discr` is held at the type of the tag leaf, which may be narrower.
            let tag_ty = leaves[0].info.ir_ty;
            let spare = 64 - tag_ty.bit_width();
            let discr = match tag_ty.is_signed() {
                true => ((discr << spare) as i64 >> spare) as u64,
                false => discr,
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
        for (i, leaf) in leaves.iter().enumerate() {
            let Some((offset, width, _)) = leaf.slot else {
                continue;
            };
            // Which variants the leaf is live in, as far as the tags are not constants.
            let mut conds = Vec::new();
            let mut inactive = false;
            for &(tag, discr) in &leaf.guards {
                match self.consts[coerced[tag] as usize] {
                    Some(c) if c == discr => {}
                    Some(_) => inactive = true,
                    None => conds.push((coerced[tag], leaves[tag].info.ir_ty, discr)),
                }
            }
            if inactive {
                continue;
            }
            let mut val_ty = leaf.info.ir_ty;
            let mut val = coerced[i];
            if width.bits() > val_ty.bit_width() {
                val = self.emit_cast(instrs, val, val_ty, width_ty(width), val_ty.is_signed());
                val_ty = width_ty(width);
            }
            let at = self.emit_addr(instrs, addr.at(u64::from(offset)));
            if !conds.is_empty() {
                // The bytes belong to another variant unless every tag matches: keep them.
                let old = self.emit_load(instrs, at, width, false, val_ty);
                let mut all = None;
                for (tag_val, tag_ty, discr) in conds {
                    let eq = self.emit_binary_const(instrs, BinOpV2::Eq, tag_ty, tag_val, discr);
                    all = Some(match all {
                        None => eq,
                        Some(acc) => self.emit_binary(instrs, BinOpV2::And, IntTy::U32, acc, eq),
                    });
                }
                let bit = self.emit_cast(instrs, all.unwrap(), IntTy::U32, val_ty, false);
                let zero = self.emit_const(instrs, val_ty, 0);
                let mask = self.emit_binary(instrs, BinOpV2::Sub, val_ty, zero, bit);
                let diff = self.emit_binary(instrs, BinOpV2::Xor, val_ty, old, val);
                let diff = self.emit_binary(instrs, BinOpV2::And, val_ty, diff, mask);
                val = self.emit_binary(instrs, BinOpV2::Xor, val_ty, old, diff);
            }
            self.emit_store(instrs, at, width, val);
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
        let plain = |leaf: &MemLeaf| leaf.guards.is_empty().then_some(leaf.slot).flatten();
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
    fn copy_mem(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        dst: MemAddr,
        src: MemAddr,
        size: u64,
        align: u64,
    ) -> Result<(), String> {
        let chunk = align.min(4);
        let width = mem_width(chunk)?;
        if size / chunk > MAX_INLINE_CHUNKS {
            return Err(format!("a copy of {size} bytes"));
        }
        for i in 0..size / chunk {
            let from = self.emit_addr(instrs, src.at(i * chunk));
            let val = self.emit_load(instrs, from, width, false, width_ty(width));
            let to = self.emit_addr(instrs, dst.at(i * chunk));
            self.emit_store(instrs, to, width, val);
        }
        Ok(())
    }

    /// The bytes of constant `c`, which holds no pointer.
    fn const_bytes(&self, c: &mir::ConstOperand<'tcx>) -> Result<Vec<u8>, String> {
        let unreadable = || format!("could not evaluate MIR constant `{c:?}`");
        let konst = self.mono(c.const_);
        let size = layout_of(self.tcx, konst.ty())?.size;
        let val = konst
            .eval(self.tcx, ty::TypingEnv::fully_monomorphized(), c.span)
            .map_err(|_| unreadable())?;
        match val {
            ConstValue::ZeroSized => Ok(Vec::new()),
            ConstValue::Scalar(scalar) => {
                let int = scalar.try_to_scalar_int().map_err(|_| unreadable())?;
                if int.size() != size {
                    return Err(unreadable());
                }
                Ok(int.to_bits(size).to_le_bytes()[..size.bytes() as usize].to_vec())
            }
            ConstValue::Indirect { alloc_id, offset } => {
                let alloc = self.tcx.global_alloc(alloc_id).unwrap_memory().inner();
                let start = offset.bytes() as usize;
                let range = start..start + size.bytes() as usize;
                if !alloc.provenance().ptrs().is_empty() {
                    return Err(format!("constant `{c:?}` holds a pointer"));
                }
                Ok(alloc
                    .inspect_with_uninit_and_ptr_outside_interpreter(range)
                    .to_vec())
            }
            _ => Err(unreadable()),
        }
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
                let bytes = self.const_bytes(c)?;
                let chunk = align.min(4) as usize;
                let width = mem_width(chunk as u64)?;
                if bytes.len() as u64 != size || size / chunk as u64 > MAX_INLINE_CHUNKS {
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
            Rvalue::Repeat(op, _) => {
                let TyKind::Array(elem, count) = *ty.kind() else {
                    return Err(unsupported());
                };
                let count = count
                    .try_to_target_usize(self.tcx)
                    .ok_or_else(unsupported)?;
                let stride = stride_of(elem)?;
                if let Ok(shape) = lower_shape(self.tcx, elem) {
                    let vals = self.eval_operand_leaves(op, env, instrs)?;
                    if count * u64::from(shape.leaf_count()) > MAX_INLINE_CHUNKS {
                        return Err(format!("an array initializer of {count} elements"));
                    }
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
        match local.offset {
            // Any aligned address other than null serves a value with no bytes.
            None => Ok(MemAddr {
                base: self.emit_const(instrs, IntTy::U32, 8),
                offset: 0,
            }),
            Some(offset) => Ok(MemAddr {
                base: self.read_sp(env, instrs)?,
                offset: offset.wrapping_sub(self.plan.frame_size),
            }),
        }
    }

    /// The leaves of the whole of `local`.
    pub(super) fn local_leaves(
        &mut self,
        local: Local,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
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

    /// Where `place` lives, computing its address when that is in linear memory.
    pub(super) fn place(
        &mut self,
        place: &Place<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<PlaceRef<'tcx>, String> {
        let unsupported = || format!("unsupported MIR place projection: {place:?}");
        let decl_ty = self.mono(self.body.local_decls[place.local].ty);
        let mut rest: &[mir::PlaceElem<'tcx>] = place.projection;
        let (mut addr, mut ty, mut len);
        if let Some(ProjectionElem::Deref) = rest.first() {
            rest = &rest[1..];
            let ptr = self.local_leaves(place.local, env, instrs)?;
            let Some(&(base, _)) = ptr.first() else {
                return Err(unsupported());
            };
            addr = MemAddr { base, offset: 0 };
            ty = decl_ty.builtin_deref(true).ok_or_else(unsupported)?;
            len = ptr.get(1).map(|&(len, _)| len);
        } else if let Some(&in_frame) = self.plan.mem_locals.get(&place.local) {
            addr = self.frame_addr(in_frame, env, instrs)?;
            ty = decl_ty;
            len = None;
        } else {
            if let Some(why) = self.unsupported.get(&place.local) {
                return Err(format!("local {:?}: {why}", place.local));
            }
            let (first, shape) = resolve_leaves(place, &self.shapes)?;
            return Ok(PlaceRef::Leaves { first, shape });
        }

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
                                None => MemAddr {
                                    base: self.emit_binary(
                                        instrs,
                                        BinOpV2::Add,
                                        IntTy::U32,
                                        addr.base,
                                        scaled,
                                    ),
                                    offset: addr.offset,
                                },
                            };
                        }
                        ProjectionElem::ConstantIndex {
                            offset,
                            from_end: false,
                            ..
                        } => addr = addr.at(offset * stride),
                        ProjectionElem::ConstantIndex { offset, .. } => {
                            let n = array_len.ok_or_else(unsupported)?;
                            addr = addr.at(n.wrapping_sub(offset) * stride);
                        }
                        _ => unreachable!(),
                    }
                    ty = elem_ty;
                    len = None;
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
