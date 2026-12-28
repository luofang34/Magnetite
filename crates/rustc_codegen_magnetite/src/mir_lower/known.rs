//! What is known of a value on the way into a block.
//!
//! A block's parameters are given values on every edge into it, and an edge out of a branch
//! is only taken when the condition went its way. From both, each parameter gets a range
//! that its unsigned value lies in, and each block the comparisons of two of its
//! parameters that are settled. A branch whose condition they settle becomes a jump, and a
//! value they pin down a constant: an index checked against the bound of the loop that
//! counts it is not checked again against the array it indexes.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use super::data::StaticData;
use super::helper::{self, Helper};
use super::inline;
use magnetite_ir_v2::{
    eval_binop_v2, eval_cast_v2, BinOpV2, BlockV2, CastOp, FunctionV2, InstrV2, IntTy, TermV2,
};

/// Times the range of a parameter may grow before the end that grew is given up: a loop
/// counter grows once a round.
const WIDEN_AFTER: u8 = 3;

/// Settled comparisons kept for one block.
const MAX_FACTS: usize = 24;

/// Definitions a condition is followed through to see what it says of other values.
const DEPTH: u32 = 4;

/// Visits of a block, per block of the function, before the function is left as it is.
const MAX_VISITS: usize = 64;

/// The unsigned values a value may have, both ends included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    lo: u64,
    hi: u64,
}

impl Range {
    fn all(ty: IntTy) -> Range {
        Range {
            lo: 0,
            hi: ty.mask(),
        }
    }

    fn only(val: u64) -> Range {
        Range { lo: val, hi: val }
    }

    fn single(self) -> Option<u64> {
        (self.lo == self.hi).then_some(self.lo)
    }

    fn hull(self, other: Range) -> Range {
        Range {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// The part of the range from `lo` to `hi`, if there is one.
    fn within(self, lo: u64, hi: u64) -> Option<Range> {
        let (lo, hi) = (self.lo.max(lo), self.hi.min(hi));
        (lo <= hi).then_some(Range { lo, hi })
    }

    /// Whether the values are on both sides of `sign`, where signed order breaks.
    fn crosses(self, sign: u64) -> bool {
        self.lo < sign && self.hi >= sign
    }
}

fn sign_bit(ty: IntTy) -> u64 {
    1 << (ty.bit_width() - 1)
}

/// Whether `a op b` holds for every pair of values out of the two ranges, or for none.
fn compare(op: BinOpV2, ty: IntTy, a: Range, b: Range) -> Option<bool> {
    let below = |strict: bool, a: Range, b: Range| {
        let (yes, no) = if strict {
            (a.hi < b.lo, a.lo >= b.hi)
        } else {
            (a.hi <= b.lo, a.lo > b.hi)
        };
        yes.then_some(true).or(no.then_some(false))
    };
    // Signed order is unsigned order with the sign bit turned over, for a range that
    // stays on one side of it.
    let sign = sign_bit(ty);
    let turned = |r: Range| {
        (!r.crosses(sign)).then_some(Range {
            lo: r.lo ^ sign,
            hi: r.hi ^ sign,
        })
    };
    match op {
        BinOpV2::Eq if a.single().is_some() && a == b => Some(true),
        BinOpV2::Eq => (a.hi < b.lo || b.hi < a.lo).then_some(false),
        BinOpV2::Ne => compare(BinOpV2::Eq, ty, a, b).map(|same| !same),
        BinOpV2::LtU => below(true, a, b),
        BinOpV2::LeU => below(false, a, b),
        BinOpV2::GtU => below(true, b, a),
        BinOpV2::GeU => below(false, b, a),
        BinOpV2::LtS => below(true, turned(a)?, turned(b)?),
        BinOpV2::LeS => below(false, turned(a)?, turned(b)?),
        BinOpV2::GtS => below(true, turned(b)?, turned(a)?),
        BinOpV2::GeS => below(false, turned(b)?, turned(a)?),
        _ => None,
    }
}

/// The values `a op b` may have.
fn binary(op: BinOpV2, ty: IntTy, a: Range, b: Range) -> Range {
    if let (Some(a), Some(b)) = (a.single(), b.single()) {
        return Range::only(eval_binop_v2(op, ty, a, b));
    }
    let all = Range::all(op.result_ty(ty));
    // Every bit up to the highest that `val` has.
    let bits = |val: u64| match val {
        0 => 0,
        val => u64::MAX >> val.leading_zeros(),
    };
    let by = b.single().map(|by| by as u32 & ty.shift_mask());
    match op {
        BinOpV2::Add => match a.hi.checked_add(b.hi) {
            Some(hi) if hi <= ty.mask() => Range {
                lo: a.lo + b.lo,
                hi,
            },
            _ => all,
        },
        BinOpV2::Sub if a.lo >= b.hi => Range {
            lo: a.lo - b.hi,
            hi: a.hi - b.lo,
        },
        BinOpV2::Sub => all,
        BinOpV2::And => Range {
            lo: 0,
            hi: a.hi.min(b.hi),
        },
        BinOpV2::Or => Range {
            lo: a.lo.max(b.lo),
            hi: bits(a.hi | b.hi),
        },
        BinOpV2::Xor => Range {
            lo: 0,
            hi: bits(a.hi | b.hi),
        },
        BinOpV2::Shl => match by {
            Some(by) if a.hi <= ty.mask() >> by => Range {
                lo: a.lo << by,
                hi: a.hi << by,
            },
            _ => all,
        },
        BinOpV2::ShrU | BinOpV2::ShrS if op == BinOpV2::ShrU || a.hi < sign_bit(ty) => match by {
            Some(by) => Range {
                lo: a.lo >> by,
                hi: a.hi >> by,
            },
            None => Range { lo: 0, hi: a.hi },
        },
        BinOpV2::ShrS => all,
        _ => match compare(op, ty, a, b) {
            Some(holds) => Range::only(u64::from(holds)),
            None => Range { lo: 0, hi: 1 },
        },
    }
}

/// The values a cast of `a` may have.
fn cast(op: CastOp, src: IntTy, dst: IntTy, a: Range) -> Range {
    let kept = match op {
        CastOp::ZExt | CastOp::Bitcast => true,
        CastOp::Trunc => a.hi <= dst.mask(),
        // The extension keeps the order of values on one side of the sign.
        CastOp::SExt => !a.crosses(sign_bit(src)),
    };
    if kept {
        Range {
            lo: eval_cast_v2(op, src, dst, a.lo),
            hi: eval_cast_v2(op, src, dst, a.hi),
        }
    } else {
        Range::all(dst)
    }
}

/// A parameter of the block, by its place among them, or a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Term {
    Param(u32),
    Const(u64),
}

/// How two values of a type stand to each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    /// The first is below the second as unsigned values.
    Below,
    /// The first is less than the second as signed values.
    Less,
    Same,
}

/// Whether `lhs` and `rhs`, values of `ty`, stand in `order`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fact {
    order: Order,
    ty: IntTy,
    lhs: Term,
    rhs: Term,
    holds: bool,
}

impl Fact {
    /// What `lhs op rhs` being `holds` says, in the one form each comparison has.
    fn of(op: BinOpV2, ty: IntTy, lhs: Term, rhs: Term, holds: bool) -> Option<Fact> {
        let (order, swapped, negated) = match op {
            BinOpV2::LtU => (Order::Below, false, false),
            BinOpV2::GtU => (Order::Below, true, false),
            BinOpV2::LeU => (Order::Below, true, true),
            BinOpV2::GeU => (Order::Below, false, true),
            BinOpV2::LtS => (Order::Less, false, false),
            BinOpV2::GtS => (Order::Less, true, false),
            BinOpV2::LeS => (Order::Less, true, true),
            BinOpV2::GeS => (Order::Less, false, true),
            BinOpV2::Eq => (Order::Same, lhs > rhs, false),
            BinOpV2::Ne => (Order::Same, lhs > rhs, true),
            _ => return None,
        };
        let (lhs, rhs) = if swapped { (rhs, lhs) } else { (lhs, rhs) };
        Some(Fact {
            order,
            ty,
            lhs,
            rhs,
            holds: holds != negated,
        })
    }

    /// The same fact of other values.
    fn with(self, lhs: Term, rhs: Term) -> Fact {
        let swapped = self.order == Order::Same && lhs > rhs;
        let (lhs, rhs) = if swapped { (rhs, lhs) } else { (lhs, rhs) };
        Fact { lhs, rhs, ..self }
    }
}

/// Whether `lhs op rhs` holds, as far as `facts` say.
fn settled(facts: &[Fact], op: BinOpV2, ty: IntTy, lhs: Term, rhs: Term) -> Option<bool> {
    let asked = Fact::of(op, ty, lhs, rhs, true)?;
    let find = |order: Order, lhs: Term, rhs: Term| {
        let same = |f: &&Fact| (f.order, f.ty, f.lhs, f.rhs) == (order, asked.ty, lhs, rhs);
        facts.iter().find(same).map(|f| f.holds)
    };
    let holds = |order: Order, lhs: Term, rhs: Term| find(order, lhs, rhs) == Some(true);
    let (a, b) = (asked.lhs, asked.rhs);
    let stands = match asked.order {
        Order::Same => find(Order::Same, a, b).or_else(|| {
            // One below the other is not the same.
            let apart = [Order::Below, Order::Less]
                .into_iter()
                .any(|order| holds(order, a, b) || holds(order, b, a));
            apart.then_some(false)
        }),
        order => find(order, a, b).or_else(|| {
            let (lo, hi) = if a > b { (b, a) } else { (a, b) };
            (holds(order, b, a) || holds(Order::Same, lo, hi)).then_some(false)
        }),
    };
    stands.map(|stands| stands == asked.holds)
}

/// What is known on the way into a block.
#[derive(Clone, Debug, PartialEq)]
struct Entry {
    /// The range of each parameter.
    ranges: Vec<Range>,
    facts: Vec<Fact>,
    /// How often the range of each parameter grew.
    grown: Vec<u8>,
}

/// What a block computes, given what is known on the way in.
#[derive(Default)]
struct Seen {
    ranges: HashMap<u32, Range>,
    /// The parameter or constant a value is.
    terms: HashMap<u32, Term>,
    /// The value a copy is a copy of.
    roots: HashMap<u32, u32>,
    /// The instruction that defines a value.
    defs: HashMap<u32, usize>,
}

impl Seen {
    fn root(&self, value: u32) -> u32 {
        self.roots.get(&value).copied().unwrap_or(value)
    }
}

/// Marks values in `f` derived from any constant in `addresses` so `known` keeps them
/// opaque while `frame` still needs to track stack provenance.
fn stack_derived(f: &FunctionV2, addresses: &[u32]) -> Vec<bool> {
    let mut derived = vec![false; f.value_types.len()];
    if addresses.is_empty() {
        return derived;
    }
    for &addr in addresses {
        if let Some(slot) = derived.get_mut(addr as usize) {
            *slot = true;
        }
    }
    loop {
        let mut changed = false;
        let mark = |derived: &mut [bool], changed: &mut bool, v: u32| {
            if let Some(slot) = derived.get_mut(v as usize) {
                *changed |= !std::mem::replace(slot, true);
            }
        };
        for block in &f.blocks {
            for instr in &block.instrs {
                match *instr {
                    InstrV2::Copy { dst, src } | InstrV2::Cast { dst, src, .. }
                        if derived[src as usize] =>
                    {
                        mark(&mut derived, &mut changed, dst);
                    }
                    InstrV2::Binary {
                        dst, op, lhs, rhs, ..
                    } if !op.is_comparison()
                        && (derived[lhs as usize] || derived[rhs as usize]) =>
                    {
                        mark(&mut derived, &mut changed, dst);
                    }
                    _ => {}
                }
            }
            let targets = match &block.term {
                TermV2::Jump { target, args } => vec![(*target, args)],
                TermV2::BrIf {
                    then_target,
                    then_args,
                    else_target,
                    else_args,
                    ..
                } => vec![(*then_target, then_args), (*else_target, else_args)],
                TermV2::Return { .. } | TermV2::Trap => Vec::new(),
            };
            for (target, args) in targets {
                let params = &f.blocks[target as usize].params;
                for (&param, &arg) in params.iter().zip(args) {
                    if derived[arg as usize] {
                        mark(&mut derived, &mut changed, param);
                    }
                }
            }
        }
        if !changed {
            return derived;
        }
    }
}

fn look(
    f: &FunctionV2,
    block: &BlockV2,
    entry: &Entry,
    addresses: &[u32],
    derived: &[bool],
    data: &StaticData,
) -> Seen {
    let mut seen = Seen::default();
    for (k, (&param, &range)) in block.params.iter().zip(&entry.ranges).enumerate() {
        seen.ranges.insert(param, range);
        let term = range.single().map_or(Term::Param(k as u32), Term::Const);
        seen.terms.insert(param, term);
    }
    for (at, instr) in block.instrs.iter().enumerate() {
        let (dst, range) = match *instr {
            InstrV2::Const { dst, ty, .. } if addresses.contains(&dst) => (dst, Range::all(ty)),
            InstrV2::Const { dst, ty, val } => (dst, Range::only(val & ty.mask())),
            InstrV2::Copy { dst, src } => {
                seen.roots.insert(dst, seen.root(src));
                if let Some(&term) = seen.terms.get(&src) {
                    seen.terms.insert(dst, term);
                }
                (dst, seen.ranges[&src])
            }
            InstrV2::Binary {
                dst,
                op,
                op_ty,
                lhs,
                rhs,
            } => {
                let mut range = binary(op, op_ty, seen.ranges[&lhs], seen.ranges[&rhs]);
                let terms = seen.terms.get(&lhs).zip(seen.terms.get(&rhs));
                if let (None, Some((&l, &r))) = (range.single(), terms) {
                    if let Some(holds) = settled(&entry.facts, op, op_ty, l, r) {
                        range = Range::only(u64::from(holds));
                    }
                }
                (dst, range)
            }
            InstrV2::Cast {
                dst,
                op,
                src_ty,
                dst_ty,
                src,
            } => (dst, cast(op, src_ty, dst_ty, seen.ranges[&src])),
            InstrV2::Load {
                dst,
                width,
                signed,
                dst_ty,
                addr,
            } => {
                // Static data is what it was written as, unless `addr` tracks a stack pointer.
                let at = (!derived[addr as usize])
                    .then(|| seen.ranges[&addr].single())
                    .flatten();
                let held = at.and_then(|at| data.read(u32::try_from(at).ok()?, width));
                let range = match held {
                    Some(raw) => {
                        let of = width.as_int_ty();
                        let above = raw >> (of.bit_width() - 1) != 0;
                        let extended = if signed && above {
                            raw | !of.mask()
                        } else {
                            raw
                        };
                        Range::only(extended & dst_ty.mask())
                    }
                    None if signed => Range::all(dst_ty),
                    None => Range {
                        lo: 0,
                        hi: width.as_int_ty().mask() & dst_ty.mask(),
                    },
                };
                (dst, range)
            }
            InstrV2::Call { dst, .. } => (dst, Range::all(f.value_types[dst as usize])),
            InstrV2::Store { .. } => continue,
        };
        if let Some(val) = range.single() {
            seen.terms.insert(dst, Term::Const(val));
        }
        seen.ranges.insert(dst, range);
        seen.defs.insert(dst, at);
    }
    seen
}

/// One way out of a block: what its condition having gone that way says of its values.
struct Way<'a> {
    f: &'a FunctionV2,
    block: &'a BlockV2,
    seen: &'a Seen,
    narrowed: HashMap<u32, Range>,
}

impl Way<'_> {
    fn range(&self, value: u32) -> Range {
        let value = self.seen.root(value);
        let narrowed = self.narrowed.get(&value);
        narrowed
            .copied()
            .unwrap_or_else(|| self.seen.ranges[&value])
    }

    /// Keeps `value` to `lo..=hi`. False if no value is left, so the way is never taken.
    fn narrow(&mut self, value: u32, lo: u64, hi: u64) -> bool {
        let left = self.range(value).within(lo, hi);
        let value = self.seen.root(value);
        left.map(|left| self.narrowed.insert(value, left)).is_some()
    }

    /// Whether `value` is the one constant `val` on this way.
    fn is(&self, value: u32, val: u64) -> bool {
        self.range(value) == Range::only(val)
    }

    /// The instruction that gives `value` its value, unless `depth` is used up.
    fn def(&self, value: u32, depth: u32) -> Option<InstrV2> {
        let at = self.seen.defs.get(&self.seen.root(value));
        at.filter(|_| depth > 0)
            .map(|&at| self.block.instrs[at].clone())
    }

    /// Takes `value` to be other than zero, or to be zero. False if it cannot be.
    fn assume(&mut self, value: u32, nonzero: bool, depth: u32) -> bool {
        let top = self.f.value_types[value as usize].mask();
        let (lo, hi) = if nonzero { (1, top) } else { (0, 0) };
        if !self.narrow(value, lo, hi) {
            return false;
        }
        match self.def(value, depth) {
            // A wider or narrower zero is a zero; what is left of a zero is one too.
            Some(InstrV2::Cast { op, src, .. }) if op != CastOp::Trunc || nonzero => {
                self.assume(src, nonzero, depth - 1)
            }
            Some(InstrV2::Binary {
                op: op @ (BinOpV2::Eq | BinOpV2::Ne),
                lhs,
                rhs,
                ..
            }) if self.is(rhs, 0) => self.assume(lhs, nonzero == (op == BinOpV2::Ne), depth - 1),
            Some(InstrV2::Binary {
                op,
                op_ty,
                lhs,
                rhs,
                ..
            }) if op.is_comparison() => self.ordered(op, op_ty, lhs, rhs, nonzero),
            Some(InstrV2::Binary {
                op: BinOpV2::Xor,
                lhs,
                rhs,
                ..
            }) if self.range(lhs).hi <= 1 && self.is(rhs, 1) => {
                self.assume(lhs, !nonzero, depth - 1)
            }
            Some(InstrV2::Binary {
                op: BinOpV2::And,
                lhs,
                rhs,
                ..
            }) if nonzero => self.assume(lhs, true, depth - 1) && self.assume(rhs, true, depth - 1),
            Some(InstrV2::Binary {
                op: BinOpV2::Or,
                lhs,
                rhs,
                ..
            }) if !nonzero => {
                self.assume(lhs, false, depth - 1) && self.assume(rhs, false, depth - 1)
            }
            _ => true,
        }
    }

    /// The comparison that `value` being other than zero, or zero, settles: its operands
    /// and whether it holds.
    fn tested(
        &self,
        value: u32,
        nonzero: bool,
        depth: u32,
    ) -> Option<(BinOpV2, IntTy, u32, u32, bool)> {
        match self.def(value, depth)? {
            InstrV2::Cast { op, src, .. } if op != CastOp::Trunc => {
                self.tested(src, nonzero, depth - 1)
            }
            InstrV2::Binary {
                op: BinOpV2::Xor,
                lhs,
                rhs,
                ..
            } if self.seen.ranges[&lhs].hi <= 1 && self.is(rhs, 1) => {
                self.tested(lhs, !nonzero, depth - 1)
            }
            InstrV2::Binary {
                op,
                op_ty,
                lhs,
                rhs,
                ..
            } if op.is_comparison() => {
                let of_zero = matches!(op, BinOpV2::Eq | BinOpV2::Ne) && self.is(rhs, 0);
                let within = of_zero
                    .then(|| self.tested(lhs, nonzero == (op == BinOpV2::Ne), depth - 1))
                    .flatten();
                within.or(Some((op, op_ty, lhs, rhs, nonzero)))
            }
            _ => None,
        }
    }

    /// Takes `lhs op rhs` to hold, or not to. False if it cannot.
    fn ordered(&mut self, op: BinOpV2, ty: IntTy, lhs: u32, rhs: u32, holds: bool) -> bool {
        let (a, b) = (self.range(lhs), self.range(rhs));
        // `low` is below `high`, or with `strict` unset not above it.
        let (low, high, strict, signed) = match (op, holds) {
            (BinOpV2::Eq, true) | (BinOpV2::Ne, false) => {
                let (lo, hi) = (a.lo.max(b.lo), a.hi.min(b.hi));
                return self.narrow(lhs, lo, hi) && self.narrow(rhs, lo, hi);
            }
            (BinOpV2::Eq, false) | (BinOpV2::Ne, true) => {
                return self.apart(lhs, b) && self.apart(rhs, a);
            }
            (BinOpV2::LtU, true) | (BinOpV2::GeU, false) => (lhs, rhs, true, false),
            (BinOpV2::GeU, true) | (BinOpV2::LtU, false) => (rhs, lhs, false, false),
            (BinOpV2::LeU, true) | (BinOpV2::GtU, false) => (lhs, rhs, false, false),
            (BinOpV2::GtU, true) | (BinOpV2::LeU, false) => (rhs, lhs, true, false),
            (BinOpV2::LtS, true) | (BinOpV2::GeS, false) => (lhs, rhs, true, true),
            (BinOpV2::GeS, true) | (BinOpV2::LtS, false) => (rhs, lhs, false, true),
            (BinOpV2::LeS, true) | (BinOpV2::GtS, false) => (lhs, rhs, false, true),
            (BinOpV2::GtS, true) | (BinOpV2::LeS, false) => (rhs, lhs, true, true),
            _ => return true,
        };
        let sign = if signed { sign_bit(ty) } else { 0 };
        let (a, b) = (self.range(low), self.range(high));
        if signed && (a.crosses(sign) || b.crosses(sign)) {
            return true;
        }
        // In the order the comparison goes by, turned back when stored.
        let step = u64::from(strict);
        let Some(top) = (b.hi ^ sign).checked_sub(step) else {
            return false;
        };
        let Some(bottom) = (a.lo ^ sign).checked_add(step) else {
            return false;
        };
        if (a.lo ^ sign) > top || bottom > (b.hi ^ sign) {
            return false;
        }
        let low_hi = (a.hi ^ sign).min(top) ^ sign;
        let high_lo = (b.lo ^ sign).max(bottom) ^ sign;
        self.narrow(low, a.lo, low_hi) && self.narrow(high, high_lo, b.hi)
    }

    /// Takes `value` to differ from whatever is in `other`. False if it cannot.
    fn apart(&mut self, value: u32, other: Range) -> bool {
        let (Some(not), range) = (other.single(), self.range(value)) else {
            return true;
        };
        if range.single() == Some(not) {
            return false;
        }
        let lo = range.lo + u64::from(range.lo == not);
        let hi = range.hi - u64::from(range.hi == not);
        self.narrow(value, lo, hi)
    }
}

/// What is known in the target of the edge that passes `args` out of `block`, taken when
/// `cond` went its way. `None` if the edge is never taken.
fn along(
    f: &FunctionV2,
    block: &BlockV2,
    (entry, seen): (&Entry, &Seen),
    cond: Option<(u32, bool)>,
    args: &[u32],
) -> Option<Entry> {
    let mut way = Way {
        f,
        block,
        seen,
        narrowed: HashMap::new(),
    };
    if let Some((cond, taken)) = cond {
        if !way.assume(cond, taken, DEPTH) {
            return None;
        }
    }
    // What a value of the block is in the target: a constant, or the first parameter
    // that is given it.
    let there = |value: u32| -> Option<Term> {
        if let Some(val) = way.range(value).single() {
            return Some(Term::Const(val));
        }
        let given = args
            .iter()
            .position(|&arg| seen.root(arg) == seen.root(value));
        given.map(|k| Term::Param(k as u32))
    };
    let mut facts: Vec<Fact> = Vec::new();
    let mut note = |fact: Option<Fact>| {
        let known = |f: &Fact| (f.order, f.ty, f.lhs, f.rhs);
        let worth = |f: &Fact| !matches!((f.lhs, f.rhs), (Term::Const(_), Term::Const(_)));
        if let Some(fact) = fact.filter(worth) {
            if facts.len() < MAX_FACTS && !facts.iter().any(|f| known(f) == known(&fact)) {
                facts.push(fact);
            }
        }
    };
    let tested = cond.and_then(|(cond, taken)| way.tested(cond, taken, DEPTH));
    if let Some((op, op_ty, lhs, rhs, holds)) = tested {
        if let (Some(l), Some(r)) = (there(lhs), there(rhs)) {
            note(Fact::of(op, op_ty, l, r, holds));
        }
    }
    for fact in &entry.facts {
        let carried = |term: Term| match term {
            Term::Const(_) => Some(term),
            Term::Param(k) => there(block.params[k as usize]),
        };
        if let (Some(l), Some(r)) = (carried(fact.lhs), carried(fact.rhs)) {
            note(Some(fact.with(l, r)));
        }
    }
    Some(Entry {
        ranges: args.iter().map(|&arg| way.range(arg)).collect(),
        facts,
        grown: vec![0; args.len()],
    })
}

/// The edges out of `block` its condition leaves open: the way the condition went, the
/// target and what it is passed.
fn ways<'a>(block: &'a BlockV2, seen: &Seen) -> Vec<(Option<(u32, bool)>, u32, &'a [u32])> {
    match &block.term {
        TermV2::Jump { target, args } => vec![(None, *target, args)],
        TermV2::BrIf {
            cond,
            then_target,
            then_args,
            else_target,
            else_args,
        } => {
            let range = seen.ranges[cond];
            let then = (Some((*cond, true)), *then_target, &then_args[..]);
            let otherwise = (Some((*cond, false)), *else_target, &else_args[..]);
            let open = [(range.hi > 0, then), (range.lo == 0, otherwise)];
            open.into_iter()
                .filter(|(open, _)| *open)
                .map(|(_, way)| way)
                .collect()
        }
        TermV2::Return { .. } | TermV2::Trap => Vec::new(),
    }
}

/// The edges that go back to a block on the way that led to them, as the block left and
/// the block gone back to. Every way round a loop takes one.
pub(super) fn back_edges(f: &FunctionV2) -> Vec<(usize, usize)> {
    let mut back = Vec::new();
    // Whether a block is on the path from the entry, or was.
    let mut on_path: Vec<Option<bool>> = vec![None; f.blocks.len()];
    let mut path = vec![(0usize, inline::targets(&f.blocks[0].term))];
    on_path[0] = Some(true);
    while let Some((at, left)) = path.last_mut() {
        let Some(target) = left.pop() else {
            on_path[*at] = Some(false);
            path.pop();
            continue;
        };
        let (at, target) = (*at, target as usize);
        match on_path[target] {
            None => {
                on_path[target] = Some(true);
                path.push((target, inline::targets(&f.blocks[target].term)));
            }
            Some(true) => back.push((at, target)),
            Some(false) => {}
        }
    }
    back
}

/// An edge: the block it leaves, and for a branch the way its condition went.
type Edge = (usize, bool);

/// What is known on the way into a block, as far as the edges followed so far say.
#[derive(Clone)]
struct Reached {
    entry: Entry,
    /// The facts each edge last brought.
    brought: BTreeMap<Edge, Vec<Fact>>,
}

impl Reached {
    /// Adds what holds on `from`, an edge into a block of parameters `tys`, giving up
    /// the end of a range that keeps growing if `widen`. Whether anything changed.
    fn join(&mut self, from: Edge, edge: Entry, tys: &[IntTy], widen: bool) -> bool {
        let known = &mut self.entry;
        let mut changed = false;
        for (k, &ty) in tys.iter().enumerate() {
            let was = known.ranges[k];
            let mut now = was.hull(edge.ranges[k]);
            if now == was {
                continue;
            }
            known.grown[k] = known.grown[k].saturating_add(u8::from(widen));
            if widen && known.grown[k] > WIDEN_AFTER {
                if now.lo < was.lo {
                    now.lo = 0;
                }
                if now.hi > was.hi {
                    now.hi = ty.mask();
                }
            }
            known.ranges[k] = now;
            changed = true;
        }
        self.brought.insert(from, edge.facts);
        let mut sets = self.brought.values();
        let mut facts = sets.next().cloned().unwrap_or_default();
        for set in sets {
            facts.retain(|fact| set.contains(fact));
        }
        changed |= facts != known.facts;
        known.facts = facts;
        changed
    }
}

/// What is known on the way into each block of `f` that can be reached.
fn entries(
    f: &FunctionV2,
    addresses: &[u32],
    derived: &[bool],
    data: &StaticData,
) -> Option<Vec<Option<Entry>>> {
    let tys = |block: &BlockV2| -> Vec<IntTy> {
        let ty = |&param: &u32| f.value_types[param as usize];
        block.params.iter().map(ty).collect()
    };
    let back: HashSet<(usize, usize)> = back_edges(f).into_iter().collect();
    let mut known: Vec<Option<Reached>> = vec![None; f.blocks.len()];
    let params = tys(f.blocks.first()?);
    known[0] = Some(Reached {
        entry: Entry {
            ranges: params.iter().map(|&ty| Range::all(ty)).collect(),
            facts: Vec::new(),
            grown: vec![0; params.len()],
        },
        // The call is an edge that brings no facts.
        brought: BTreeMap::from([((usize::MAX, true), Vec::new())]),
    });
    let mut queued = vec![false; f.blocks.len()];
    let mut queue = VecDeque::from([0usize]);
    let mut visits = 0;
    while let Some(b) = queue.pop_front() {
        queued[b] = false;
        visits += 1;
        if visits > MAX_VISITS * f.blocks.len() {
            return None;
        }
        let entry = known[b].as_ref()?.entry.clone();
        let block = &f.blocks[b];
        let seen = look(f, block, &entry, addresses, derived, data);
        for (cond, target, args) in ways(block, &seen) {
            let Some(edge) = along(f, block, (&entry, &seen), cond, args) else {
                continue;
            };
            let from = (b, cond.is_none_or(|(_, taken)| taken));
            let target = target as usize;
            let changed = match &mut known[target] {
                Some(reached) => {
                    let widen = back.contains(&(b, target));
                    reached.join(from, edge, &tys(&f.blocks[target]), widen)
                }
                unreached => {
                    let brought = BTreeMap::from([(from, edge.facts.clone())]);
                    *unreached = Some(Reached {
                        entry: edge,
                        brought,
                    });
                    true
                }
            };
            if changed && !queued[target] {
                queued[target] = true;
                queue.push_back(target);
            }
        }
    }
    let entry = |reached: Option<Reached>| reached.map(|reached| reached.entry);
    Some(known.into_iter().map(entry).collect())
}

/// Whether an instruction can hold `val`, a value of `ty`, where one that reads it would
/// name a register. A larger constant is better left in the register it is passed in, or
/// made from one that is.
fn small(ty: IntTy, val: u64) -> bool {
    const REACH: u64 = 1 << 11;
    val < REACH || val > ty.mask() - REACH
}

/// Makes each branch of `f` that can only go one way a jump, each value that can only be
/// one constant that constant, and each call of one of `helpers`, which says what the
/// function of each index is, that a constant argument settles the arithmetic it stands
/// for. Returns whether anything changed; what the change left unread, and the blocks it
/// left unreachable, are still there.
///
/// The constants of `addresses` are not numbers to it: what `frame` follows from a stack
/// pointer stays the sum it was written as.
pub(super) fn settle(
    f: &mut FunctionV2,
    helpers: &[Option<Helper>],
    addresses: &[u32],
    data: &StaticData,
) -> bool {
    let derived = stack_derived(f, addresses);
    let Some(known) = entries(f, addresses, &derived, data) else {
        return false;
    };
    let mut changed = false;
    for (b, entry) in known.iter().enumerate() {
        let Some(entry) = entry else {
            continue;
        };
        let block = &f.blocks[b];
        let seen = look(f, block, entry, addresses, &derived, data);
        let open: Vec<(u32, Vec<u32>)> = ways(block, &seen)
            .into_iter()
            .filter(|&(cond, _, args)| along(f, block, (entry, &seen), cond, args).is_some())
            .map(|(_, target, args)| (target, args.to_vec()))
            .collect();
        let branches = matches!(block.term, TermV2::BrIf { .. });
        // A parameter that is one constant, where the block reads it.
        let mut read: Vec<u32> = block.instrs.iter().flat_map(inline::read_by).collect();
        read.extend(inline::read_at_end(&block.term));
        let fixed: Vec<(u32, u64)> = block
            .params
            .iter()
            .zip(&entry.ranges)
            .filter(|(param, _)| read.contains(param) && !derived[**param as usize])
            .filter_map(|(&param, range)| Some((param, range.single()?)))
            .filter(|&(param, val)| small(f.value_types[param as usize], val))
            .collect();

        let mut instrs = Vec::with_capacity(block.instrs.len() + fixed.len());
        let mut stands_in: HashMap<u32, u32> = HashMap::new();
        for (param, val) in fixed {
            let ty = f.value_types[param as usize];
            let dst = f.value_types.len() as u32;
            f.value_types.push(ty);
            instrs.push(InstrV2::Const { dst, ty, val });
            stands_in.insert(param, dst);
        }
        let map = |value: u32| stands_in.get(&value).copied().unwrap_or(value);
        let block = &mut f.blocks[b];
        for instr in &block.instrs {
            if let InstrV2::Call { dst, callee, args } = instr {
                let helper = helpers.get(*callee as usize).copied().flatten();
                let consts: Vec<_> = args.iter().map(|a| seen.ranges[a].single()).collect();
                let args: Vec<u32> = args.iter().map(|&arg| map(arg)).collect();
                let placed = helper.and_then(|helper| {
                    helper::in_place(&mut f.value_types, helper, *dst, &args, &consts)
                });
                if let Some(placed) = placed {
                    changed = true;
                    instrs.extend(placed);
                    continue;
                }
            }
            let pinned = match instr {
                InstrV2::Copy { dst, .. }
                | InstrV2::Cast { dst, .. }
                | InstrV2::Binary { dst, .. } => seen.ranges[dst].single().map(|val| (*dst, val)),
                _ => None,
            };
            let ty = |dst: u32| f.value_types[dst as usize];
            // A constant of any size is less than the load of it.
            let read = match instr {
                InstrV2::Load { dst, .. } => seen.ranges[dst].single().map(|val| (*dst, val)),
                _ => None,
            };
            let pinned =
                pinned.filter(|&(dst, val)| !derived[dst as usize] && small(ty(dst), val));
            instrs.push(match pinned.or(read) {
                Some((dst, val)) => {
                    changed = true;
                    let ty = ty(dst);
                    InstrV2::Const { dst, ty, val }
                }
                None => inline::map_instr(instr, &map),
            });
        }
        changed |= !stands_in.is_empty();
        block.instrs = instrs;
        block.term = match (&open[..], branches) {
            ([(target, args)], true) => {
                changed = true;
                let args = args.iter().map(|&arg| map(arg)).collect();
                TermV2::Jump {
                    target: *target,
                    args,
                }
            }
            _ => inline::map_term(&block.term, &map, &|target| target),
        };
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::super::frame::StackInfo;
    use super::super::prune;
    use super::*;
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, MemWidth, ModuleV2, MINI_IR_V2_FEATURE_TRAP,
        MINI_IR_V2_VERSION,
    };

    const U32: IntTy = IntTy::U32;

    /// A function of `U32` parameters under construction.
    struct Build {
        types: Vec<IntTy>,
        blocks: Vec<BlockV2>,
    }

    impl Build {
        fn new() -> Build {
            Build {
                types: Vec::new(),
                blocks: Vec::new(),
            }
        }

        fn value(&mut self, ty: IntTy) -> u32 {
            self.types.push(ty);
            self.types.len() as u32 - 1
        }

        /// A new block of `params` parameters; its index and the parameters.
        fn block(&mut self, params: usize) -> (usize, Vec<u32>) {
            let params: Vec<u32> = (0..params).map(|_| self.value(U32)).collect();
            self.blocks.push(BlockV2 {
                params: params.clone(),
                instrs: Vec::new(),
                term: TermV2::Trap,
            });
            (self.blocks.len() - 1, params)
        }

        fn konst(&mut self, block: usize, val: u64) -> u32 {
            let dst = self.value(U32);
            let instr = InstrV2::Const { dst, ty: U32, val };
            self.blocks[block].instrs.push(instr);
            dst
        }

        fn op(&mut self, block: usize, op: BinOpV2, lhs: u32, rhs: u32) -> u32 {
            let dst = self.value(op.result_ty(U32));
            self.blocks[block].instrs.push(InstrV2::Binary {
                dst,
                op,
                op_ty: U32,
                lhs,
                rhs,
            });
            dst
        }

        fn op_const(&mut self, block: usize, op: BinOpV2, lhs: u32, rhs: u64) -> u32 {
            let rhs = self.konst(block, rhs);
            self.op(block, op, lhs, rhs)
        }

        fn jump(&mut self, block: usize, target: usize, args: &[u32]) {
            self.blocks[block].term = TermV2::Jump {
                target: target as u32,
                args: args.to_vec(),
            };
        }

        fn branch(
            &mut self,
            block: usize,
            cond: u32,
            then: (usize, &[u32]),
            other: (usize, &[u32]),
        ) {
            self.blocks[block].term = TermV2::BrIf {
                cond,
                then_target: then.0 as u32,
                then_args: then.1.to_vec(),
                else_target: other.0 as u32,
                else_args: other.1.to_vec(),
            };
        }

        fn ret(&mut self, block: usize, val: u32) {
            self.blocks[block].term = TermV2::Return { val };
        }

        fn module(self) -> ModuleV2 {
            let f = FunctionV2 {
                name: b"f".to_vec(),
                param_count: self.blocks[0].params.len() as u32,
                value_types: self.types,
                ret_ty: U32,
                blocks: self.blocks,
            };
            ModuleV2 {
                version: MINI_IR_V2_VERSION,
                feature_flags: MINI_IR_V2_FEATURE_TRAP,
                mem_size: 0,
                entry_func: 0,
                functions: vec![f],
            }
        }
    }

    /// `before` with what is known put to use; checked to return or trap as `before` does
    /// on a grid of arguments.
    fn settled_module(before: &ModuleV2) -> ModuleV2 {
        assert!(validate_v2_module(before));
        let mut after = before.clone();
        let f = &mut after.functions[0];
        for _ in 0..4 {
            if !settle(f, &[], &[], &StaticData::new(0)) {
                break;
            }
            prune::drop_unread(f);
            inline::join_blocks(f, &mut StackInfo::default());
        }
        assert!(validate_v2_module(&after));
        let values = [0u32, 1, 2, 7, 8, 9, 63, 64, 100, 0x8000_0000, u32::MAX];
        let params = before.functions[0].param_count as usize;
        for a in values {
            for b in values {
                let args = [u64::from(a), u64::from(b)];
                let run = |m: &ModuleV2| {
                    let outcome = eval_v2_module(m, 0, &args[..params], &[], 100_000);
                    outcome.ok().map(|outcome| outcome.value)
                };
                assert_eq!(run(&after), run(before), "({a}, {b})");
            }
        }
        after
    }

    fn branches(m: &ModuleV2) -> usize {
        let blocks = m.functions[0].blocks.iter();
        blocks
            .filter(|b| matches!(b.term, TermV2::BrIf { .. }))
            .count()
    }

    fn traps(m: &ModuleV2) -> usize {
        let blocks = m.functions[0].blocks.iter();
        blocks.filter(|b| matches!(b.term, TermV2::Trap)).count()
    }

    /// `for i in from..to { check(i - back < bound); acc = acc * 3 + i }`, returning `acc`.
    fn counted(from: u64, to: u64, back: u64, bound: u64) -> ModuleV2 {
        let mut b = Build::new();
        let (entry, params) = b.block(1);
        let (head, at_head) = b.block(2);
        let (body, in_body) = b.block(2);
        let (rest, in_rest) = b.block(2);
        let (done, at_end) = b.block(1);
        let (trap, _) = b.block(0);
        let start = b.konst(entry, from);
        b.jump(entry, head, &[start, params[0]]);
        let more = b.op_const(head, BinOpV2::LtU, at_head[0], to);
        b.branch(head, more, (body, &at_head), (done, &at_head[1..]));
        let index = b.op_const(body, BinOpV2::Sub, in_body[0], back);
        let inside = b.op_const(body, BinOpV2::LtU, index, bound);
        b.branch(body, inside, (rest, &in_body), (trap, &[]));
        let tripled = b.op_const(rest, BinOpV2::Shl, in_rest[1], 1);
        let acc = b.op(rest, BinOpV2::Add, tripled, in_rest[0]);
        let next = b.op_const(rest, BinOpV2::Add, in_rest[0], 1);
        b.jump(rest, head, &[next, acc]);
        b.ret(done, at_end[0]);
        b.module()
    }

    #[test]
    fn an_index_within_the_bound_of_its_loop_is_not_checked_again() {
        let after = settled_module(&counted(0, 8, 0, 8));
        assert_eq!((branches(&after), traps(&after)), (1, 0));
        // An index behind the counter, in a loop that starts far enough in.
        let after = settled_module(&counted(16, 64, 15, 64));
        assert_eq!((branches(&after), traps(&after)), (1, 0));
        // One that starts too early traps the first time round.
        let after = settled_module(&counted(14, 64, 15, 64));
        assert_eq!((branches(&after), traps(&after)), (0, 1));
    }

    #[test]
    fn an_index_that_may_leave_its_bound_stays_checked() {
        for (from, to, back, bound) in [(0, 9, 0, 8), (15, 65, 15, 49), (0, 8, 0, 7)] {
            let after = settled_module(&counted(from, to, back, bound));
            assert_eq!((branches(&after), traps(&after)), (2, 1));
        }
    }

    #[test]
    fn a_comparison_a_branch_settled_is_not_made_again() {
        // `if a < b { if a < b { 1 } else { 2 } } else { if b > a { 3 } else { 4 } }`
        let mut b = Build::new();
        let (entry, params) = b.block(2);
        let (then, in_then) = b.block(2);
        let (other, in_other) = b.block(2);
        let results: Vec<usize> = (1..=4u64)
            .map(|val| {
                let (block, _) = b.block(0);
                let val = b.konst(block, val);
                b.ret(block, val);
                block
            })
            .collect();
        let below = b.op(entry, BinOpV2::LtU, params[0], params[1]);
        b.branch(entry, below, (then, &params), (other, &params));
        let again = b.op(then, BinOpV2::LtU, in_then[0], in_then[1]);
        b.branch(then, again, (results[0], &[]), (results[1], &[]));
        let turned = b.op(other, BinOpV2::GtU, in_other[1], in_other[0]);
        b.branch(other, turned, (results[2], &[]), (results[3], &[]));
        let after = settled_module(&b.module());
        assert_eq!(branches(&after), 1);
        assert_eq!(after.functions[0].blocks.len(), 3);
    }

    /// A constant that is a stack pointer is no number: what is added to it stays added,
    /// and what is compared with it stays compared.
    #[test]
    fn a_stack_pointer_that_is_a_constant_stays_a_sum() {
        let build = || {
            let mut b = Build::new();
            let (entry, params) = b.block(1);
            let (low, at_low) = b.block(1);
            let (high, at_high) = b.block(2);
            let top = b.konst(entry, 64);
            let slot = b.op_const(entry, BinOpV2::Sub, top, 16);
            let room = b.op_const(entry, BinOpV2::LtU, slot, 8);
            b.branch(entry, room, (low, &params), (high, &[slot, params[0]]));
            b.ret(low, at_low[0]);
            let sum = b.op(high, BinOpV2::Add, at_high[0], at_high[1]);
            b.ret(high, sum);
            (b.module(), top)
        };
        let subs = |f: &FunctionV2| {
            let instrs = f.blocks.iter().flat_map(|b| &b.instrs);
            let sub = |i: &&InstrV2| matches!(i, InstrV2::Binary { op, .. } if *op == BinOpV2::Sub);
            instrs.filter(sub).count()
        };
        // A number: 48 is not below 8, and the block that adds to it knows it as 48.
        let (before, _) = build();
        let after = settled_module(&before);
        assert_eq!((branches(&after), subs(&after.functions[0])), (0, 0));
        let (mut kept, top) = build();
        assert!(!settle(
            &mut kept.functions[0],
            &[],
            &[top],
            &StaticData::new(0)
        ));
        assert_eq!(kept, before);
    }

    #[test]
    fn a_parameter_given_one_constant_on_every_edge_is_that_constant() {
        // Both ways into the last block pass 5, which it compares with 5.
        let mut b = Build::new();
        let (entry, params) = b.block(1);
        let (left, _) = b.block(0);
        let (right, _) = b.block(0);
        let (last, at_last) = b.block(2);
        let (yes, _) = b.block(0);
        let (no, _) = b.block(0);
        b.branch(entry, params[0], (left, &[]), (right, &[]));
        for (block, other) in [(left, 10), (right, 20)] {
            let five = b.konst(block, 5);
            let other = b.konst(block, other);
            b.jump(block, last, &[five, other]);
        }
        let same = b.op_const(last, BinOpV2::Eq, at_last[0], 5);
        b.branch(last, same, (yes, &[]), (no, &[]));
        let sum = b.konst(yes, 1);
        b.ret(yes, sum);
        let zero = b.konst(no, 0);
        b.ret(no, zero);
        let before = b.module();
        let after = settled_module(&before);
        assert_eq!(branches(&after), 1);
        // The parameter that differs by the way taken is still passed, but nothing reads
        // the other.
        let last = after.functions[0]
            .blocks
            .iter()
            .find(|b| !b.params.is_empty());
        assert!(last.is_none_or(|b| b.params.len() <= 1));
    }

    #[test]
    fn a_counter_that_runs_down_is_followed_too() {
        // `let mut i = 8; while i > 0 { i -= 1; check(i < 8); acc += i }`
        let mut b = Build::new();
        let (entry, params) = b.block(1);
        let (head, at_head) = b.block(2);
        let (body, in_body) = b.block(2);
        let (rest, in_rest) = b.block(2);
        let (done, at_end) = b.block(1);
        let (trap, _) = b.block(0);
        let start = b.konst(entry, 8);
        b.jump(entry, head, &[start, params[0]]);
        let more = b.op_const(head, BinOpV2::GtU, at_head[0], 0);
        b.branch(head, more, (body, &at_head), (done, &at_head[1..]));
        let index = b.op_const(body, BinOpV2::Sub, in_body[0], 1);
        let inside = b.op_const(body, BinOpV2::LtU, index, 8);
        b.branch(body, inside, (rest, &[index, in_body[1]]), (trap, &[]));
        let acc = b.op(rest, BinOpV2::Add, in_rest[1], in_rest[0]);
        b.jump(rest, head, &[in_rest[0], acc]);
        b.ret(done, at_end[0]);
        let after = settled_module(&b.module());
        assert_eq!((branches(&after), traps(&after)), (1, 0));
    }

    /// A loop in a loop starts from what the outer loop counts, whose range is still
    /// growing when the inner loop is first reached: that growth is not the inner
    /// loop's own, and does not cost it the bound.
    #[test]
    fn a_loop_in_a_loop_keeps_the_bound_it_starts_from() {
        // `for i in 1..24 { let mut j = i; while j > 0 { check(j - 1 < 24); acc += j - 1; j -= 1 } }`
        let mut b = Build::new();
        let (entry, params) = b.block(1);
        let (outer, at_outer) = b.block(2);
        let (before, at_before) = b.block(2);
        let (inner, at_inner) = b.block(3);
        let (body, in_body) = b.block(3);
        let (rest, in_rest) = b.block(3);
        let (after, at_after) = b.block(2);
        let (done, at_end) = b.block(1);
        let (trap, _) = b.block(0);
        let first = b.konst(entry, 1);
        b.jump(entry, outer, &[first, params[0]]);
        let more = b.op_const(outer, BinOpV2::LtU, at_outer[0], 24);
        b.branch(outer, more, (before, &at_outer), (done, &at_outer[1..]));
        let next = b.op_const(before, BinOpV2::Add, at_before[0], 1);
        b.jump(before, inner, &[at_before[0], at_before[1], next]);
        let any = b.op_const(inner, BinOpV2::GtU, at_inner[0], 0);
        b.branch(inner, any, (body, &at_inner), (after, &at_inner[1..]));
        let index = b.op_const(body, BinOpV2::Sub, in_body[0], 1);
        let inside = b.op_const(body, BinOpV2::LtU, index, 24);
        b.branch(
            body,
            inside,
            (rest, &[index, in_body[1], in_body[2]]),
            (trap, &[]),
        );
        let acc = b.op(rest, BinOpV2::Add, in_rest[1], in_rest[0]);
        b.jump(rest, inner, &[in_rest[0], acc, in_rest[2]]);
        b.jump(after, outer, &[at_after[1], at_after[0]]);
        b.ret(done, at_end[0]);
        let after = settled_module(&b.module());
        assert_eq!((branches(&after), traps(&after)), (2, 0));
    }

    /// Eight bytes of static data at 64, in a memory of 128.
    const DATA: [u8; 8] = [0x80, 0x01, 0xFF, 0x7F, 0x10, 0x20, 0x30, 0xC0];

    /// The loads left of `f(a)`, which returns the load of `width` at `addr`, or at
    /// `addr + a` if `moved`; checked to return what it did, or to trap as it did.
    fn loads_left(addr: u64, width: MemWidth, signed: bool, moved: bool) -> usize {
        let mut b = Build::new();
        let (entry, params) = b.block(1);
        let mut at = b.konst(entry, addr);
        if moved {
            at = b.op(entry, BinOpV2::Add, at, params[0]);
        }
        let dst = b.value(U32);
        b.blocks[entry].instrs.push(InstrV2::Load {
            dst,
            width,
            signed,
            dst_ty: U32,
            addr: at,
        });
        b.ret(entry, dst);
        let mut before = b.module();
        before.mem_size = 128;
        assert!(validate_v2_module(&before));
        let mut after = before.clone();
        settle(
            &mut after.functions[0],
            &[],
            &[],
            &StaticData::holding(64, &DATA),
        );
        assert!(validate_v2_module(&after));
        let mut mem = vec![0xA5u8; 128];
        mem[64..72].copy_from_slice(&DATA);
        for a in [0u64, 1, 2, 4, 60, 64, 0xFFFF_FFFC] {
            let run = |m: &ModuleV2| {
                let outcome = eval_v2_module(m, 0, &[a], &mem, 1000);
                outcome.ok().map(|outcome| outcome.value)
            };
            assert_eq!(run(&after), run(&before), "{a}");
        }
        let instrs = after.functions[0].blocks[0].instrs.iter();
        instrs
            .filter(|instr| matches!(instr, InstrV2::Load { .. }))
            .count()
    }

    #[test]
    fn a_load_of_static_data_is_what_the_data_holds() {
        use MemWidth::{Byte, Half, Word};
        for signed in [false, true] {
            // Bytes and halves with and without their top bit.
            for (addr, width) in [(64, Byte), (65, Byte), (66, Half), (64, Half), (70, Half)] {
                assert_eq!(loads_left(addr, width, signed, false), 0, "{addr}");
            }
            assert_eq!(loads_left(64, Word, signed, false), 0);
            assert_eq!(loads_left(68, Word, signed, false), 0);
        }
    }

    #[test]
    fn a_load_the_data_does_not_hold_whole_stays() {
        use MemWidth::{Byte, Half, Word};
        // Before the data, past its end, across its end.
        assert_eq!(loads_left(60, Word, false, false), 1);
        assert_eq!(loads_left(72, Byte, false, false), 1);
        assert_eq!(loads_left(71, Half, false, false), 1);
        // Not on a multiple of its width: the load traps.
        assert_eq!(loads_left(65, Half, true, false), 1);
        assert_eq!(loads_left(66, Word, false, false), 1);
        // Not at one address.
        assert_eq!(loads_left(64, Word, false, true), 1);
    }

    #[test]
    fn ranges_hold_what_the_operations_can_give() {
        let grid = [
            0u64,
            1,
            2,
            3,
            62,
            63,
            64,
            65,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
        ];
        let ranges: Vec<Range> = grid
            .iter()
            .flat_map(|&lo| {
                grid.iter()
                    .filter(move |&&hi| hi >= lo)
                    .map(move |&hi| Range { lo, hi })
            })
            .collect();
        let inside = |r: Range| {
            grid.iter()
                .copied()
                .filter(move |&v| r.lo <= v && v <= r.hi)
        };
        let ops = [
            BinOpV2::Add,
            BinOpV2::Sub,
            BinOpV2::And,
            BinOpV2::Or,
            BinOpV2::Xor,
            BinOpV2::Shl,
            BinOpV2::ShrU,
            BinOpV2::ShrS,
            BinOpV2::Eq,
            BinOpV2::Ne,
            BinOpV2::LtU,
            BinOpV2::LeU,
            BinOpV2::GtU,
            BinOpV2::GeU,
            BinOpV2::LtS,
            BinOpV2::LeS,
            BinOpV2::GtS,
            BinOpV2::GeS,
        ];
        for op in ops {
            for &a in &ranges {
                for &b in &ranges {
                    let out = binary(op, U32, a, b);
                    for x in inside(a) {
                        for y in inside(b) {
                            let val = eval_binop_v2(op, U32, x, y);
                            assert!(
                                out.lo <= val && val <= out.hi,
                                "{op:?} {a:?} {b:?}: {x}, {y}"
                            );
                        }
                    }
                }
            }
        }
        let casts = [
            (CastOp::ZExt, IntTy::U32, IntTy::U64),
            (CastOp::SExt, IntTy::I32, IntTy::I64),
            (CastOp::Trunc, IntTy::U32, IntTy::U8),
            (CastOp::Bitcast, IntTy::U32, IntTy::I32),
        ];
        for (op, src, dst) in casts {
            for &a in &ranges {
                let out = cast(op, src, dst, a);
                for x in inside(a) {
                    let val = eval_cast_v2(op, src, dst, x);
                    assert!(out.lo <= val && val <= out.hi, "{op:?} {a:?}: {x}");
                }
            }
        }
    }

    #[test]
    fn comparison_narrowed_stack_pointer_stays_a_sum_for_frame() {
        use super::super::frame;
        let mut b = Build::new();
        let (entry, _) = b.block(0);
        let (then_bb, then_p) = b.block(2);
        let (join, join_sp) = b.block(1);
        let sp = b.konst(entry, 0x400);
        let p = b.op_const(entry, BinOpV2::Sub, sp, 4);
        let one = b.konst(entry, 1);
        b.blocks[entry].instrs.push(InstrV2::Store {
            width: MemWidth::Word,
            addr: p,
            val: one,
        });
        let eq = b.op_const(entry, BinOpV2::Eq, p, 0x3FC);
        b.branch(entry, eq, (then_bb, &[p, sp]), (join, &[sp]));
        let n99 = b.konst(then_bb, 99);
        b.blocks[then_bb].instrs.push(InstrV2::Store {
            width: MemWidth::Word,
            addr: then_p[0],
            val: n99,
        });
        b.jump(then_bb, join, &[then_p[1]]);
        let addr = b.op_const(join, BinOpV2::Sub, join_sp[0], 4);
        let loaded = b.value(U32);
        b.blocks[join].instrs.push(InstrV2::Load {
            dst: loaded,
            width: MemWidth::Word,
            signed: false,
            dst_ty: U32,
            addr,
        });
        b.ret(join, loaded);
        let mut m = b.module();
        m.mem_size = 0x400;
        let info = StackInfo {
            root: Some(sp),
            taken: Vec::new(),
            slots: vec![(sp, -4, 0)],
            indexed: Vec::new(),
        };
        let mem = vec![0u8; 0x400];
        let want = eval_v2_module(&m, 0, &[], &mem, 10_000).unwrap().value;
        assert_eq!(want, 99);
        let empty = StaticData::new(0);
        settle(&mut m.functions[0], &[], &[sp], &empty);
        prune::drop_unread(&mut m.functions[0]);
        frame::keep_frames_in_values(&mut m.functions, &[info]);
        let got = eval_v2_module(&m, 0, &[], &mem, 10_000).unwrap().value;
        assert_eq!(got, want);
    }
}
