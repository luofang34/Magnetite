//! What a block has worked out already.
//!
//! Lowering makes each access to memory from scratch: `w[i - 15]` read three times is
//! three loads of an address formed three times. Within a block, this pass
//!
//! - writes a value that is another plus constants as that value plus one constant, and
//!   moves the constant out of the shift or sum it is under, so that `w[i - 15]` and
//!   `w[i - 2]` are at the same sum of the frame and `i << 2`, a constant apart that the
//!   load holds itself;
//! - gives an operation made before the value it had then;
//! - gives a load of bytes that were loaded or stored before, with nothing written since
//!   that could have reached them, the value they had;
//! - gives the cut or the shift that takes a value out of one that holds it beside others,
//!   as an `Option<u16>` is held in a word, the value that was put in.

use std::collections::{HashMap, HashSet};

use super::{carry, inline};
use magnetite_ir_v2::{BinOpV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth};

/// Whether an instruction that reads `val`, a value of `ty`, can hold it itself.
fn small(ty: IntTy, val: u64) -> bool {
    const REACH: u64 = 1 << 11;
    val < REACH || val > ty.mask() - REACH
}

/// Bytes of memory the block has read or written.
struct Held {
    /// Their address: a value, and a constant added to it.
    base: u32,
    offset: u32,
    width: MemWidth,
    /// A value whose low bits they are.
    value: u32,
    /// Whether the value is a load of them, and if so whether it extended their sign.
    loaded: Option<bool>,
}

impl Held {
    /// Whether a store of `width` at `offset` from the same base leaves the bytes alone.
    fn apart(&self, offset: u32, width: MemWidth) -> bool {
        let after = self.offset.wrapping_sub(offset);
        after >= width.bits() / 8 && after.wrapping_neg() >= self.width.bits() / 8
    }
}

/// An operation and what it reads.
type Made = (u8, u8, u8, u32, u32);

/// A block being written again.
struct Block<'a> {
    types: &'a mut Vec<IntTy>,
    out: Vec<InstrV2>,
    /// The earlier value a value is.
    same: HashMap<u32, u32>,
    /// The constant a value is, and the value that is a constant of a type.
    consts: HashMap<u32, u64>,
    constant: HashMap<(u8, u64), u32>,
    /// The value and constant a value is the sum of.
    sums: HashMap<u32, (u32, u64)>,
    summed: HashMap<(u32, u64), u32>,
    made: HashMap<Made, u32>,
    held: Vec<Held>,
    /// The values that addresses are made of.
    addresses: HashSet<u32>,
    /// The values a value holds side by side and nothing else: for each the bit it
    /// starts at and how many bits it is, which is all of its type.
    packed: HashMap<u32, Vec<Part>>,
}

/// A value held in another: the bit it starts at, its bits, the value.
type Part = (u32, u32, u32);

impl Block<'_> {
    fn value(&self, value: u32) -> u32 {
        self.same.get(&value).copied().unwrap_or(value)
    }

    fn new_value(&mut self, ty: IntTy) -> u32 {
        self.types.push(ty);
        self.types.len() as u32 - 1
    }

    fn ty(&self, value: u32) -> IntTy {
        self.types[value as usize]
    }

    /// Lets `dst` be `value`, which has its type.
    fn is(&mut self, dst: u32, value: u32) {
        self.same.insert(dst, value);
    }

    fn konst(&mut self, dst: Option<u32>, ty: IntTy, val: u64) -> u32 {
        let val = val & ty.mask();
        if let Some(&found) = self.constant.get(&(ty as u8, val)) {
            if let Some(dst) = dst {
                self.is(dst, found);
            }
            return found;
        }
        let dst = dst.unwrap_or_else(|| self.new_value(ty));
        self.out.push(InstrV2::Const { dst, ty, val });
        self.consts.insert(dst, val);
        self.constant.insert((ty as u8, val), dst);
        dst
    }

    /// The value of `lhs op rhs`, as `dst` if it is given and the operation is new.
    fn binary(&mut self, dst: Option<u32>, op: BinOpV2, ty: IntTy, lhs: u32, rhs: u32) -> u32 {
        let either_way = matches!(
            op,
            BinOpV2::Add | BinOpV2::And | BinOpV2::Or | BinOpV2::Xor | BinOpV2::Eq | BinOpV2::Ne
        );
        let (first, second) = if either_way && lhs > rhs {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };
        let key = (0, op as u8, ty as u8, first, second);
        if let Some(&found) = self.made.get(&key) {
            if let Some(dst) = dst {
                self.is(dst, found);
            }
            return found;
        }
        let dst = dst.unwrap_or_else(|| self.new_value(op.result_ty(ty)));
        self.out.push(InstrV2::Binary {
            dst,
            op,
            op_ty: ty,
            lhs,
            rhs,
        });
        self.made.insert(key, dst);
        dst
    }

    /// The value and constant `value` is the sum of.
    fn parts(&self, value: u32) -> (u32, u64) {
        self.sums.get(&value).copied().unwrap_or((value, 0))
    }

    /// Makes `dst` the sum of `base` and `offset`.
    fn sum(&mut self, dst: u32, ty: IntTy, base: u32, offset: u64) {
        let offset = offset & ty.mask();
        if offset == 0 {
            return self.is(dst, base);
        }
        if let Some(&found) = self.summed.get(&(base, offset)) {
            return self.is(dst, found);
        }
        // The smaller of the constant to add and the constant to take away.
        let back = offset.wrapping_neg() & ty.mask();
        let (op, by) = if back < offset {
            (BinOpV2::Sub, back)
        } else {
            (BinOpV2::Add, offset)
        };
        let by = self.konst(None, ty, by);
        let made = self.binary(Some(dst), op, ty, base, by);
        self.sums.insert(made, (base, offset));
        self.summed.insert((base, offset), made);
    }

    fn arithmetic(&mut self, dst: u32, op: BinOpV2, ty: IntTy, lhs: u32, rhs: u32) {
        let constant = |value: u32| self.consts.get(&value).copied();
        let constants = (constant(lhs), constant(rhs));
        // The value a constant is added to or taken from, and the constant to add.
        let moved = match (op, constants) {
            (BinOpV2::Add, (None, Some(by))) => Some((lhs, by)),
            (BinOpV2::Sub, (None, Some(by))) => Some((lhs, by.wrapping_neg())),
            (BinOpV2::Add, (Some(by), None)) => Some((rhs, by)),
            _ => None,
        };
        if let Some((value, by)) = moved {
            let (base, before) = self.parts(value);
            let offset = before.wrapping_add(by) & ty.mask();
            // Two constants become one; one stays as it was written.
            if before != 0 && (offset == 0 || small(ty, offset)) {
                return self.sum(dst, ty, base, offset);
            }
            let made = self.binary(Some(dst), op, ty, lhs, rhs);
            self.sums.entry(made).or_insert((base, offset));
            self.summed.entry((base, offset)).or_insert(made);
            return;
        }
        let ((left, left_by), (right, right_by)) = (self.parts(lhs), self.parts(rhs));
        // Two sums of one value are as far apart as their constants: an address and the
        // end of what it starts.
        if left == right && constants == (None, None) {
            let apart = left_by.wrapping_sub(right_by) & ty.mask();
            let settled = match op {
                BinOpV2::Sub => Some((ty, apart)),
                BinOpV2::Eq => Some((op.result_ty(ty), u64::from(apart == 0))),
                BinOpV2::Ne => Some((op.result_ty(ty), u64::from(apart != 0))),
                _ => None,
            };
            if let Some((ty, val)) = settled {
                self.konst(Some(dst), ty, val);
                return;
            }
        }
        // A constant that was added under the operation, added after it, and what the
        // operation is of then.
        let after = match (op, constants) {
            (BinOpV2::Add, (None, None)) => Some((left_by.wrapping_add(right_by), right)),
            (BinOpV2::Sub, (None, None)) => Some((left_by.wrapping_sub(right_by), right)),
            (BinOpV2::Shl, (None, Some(by))) => {
                Some((left_by << (by as u32 & ty.shift_mask()), rhs))
            }
            _ => None,
        };
        // Worth an operation more only where a load or store can hold the constant.
        let after = after.filter(|_| self.addresses.contains(&dst));
        match after.map(|(offset, right)| (offset & ty.mask(), right)) {
            Some((offset, right)) if offset != 0 && small(ty, offset) => {
                let under = self.binary(None, op, ty, left, right);
                self.sum(dst, ty, under, offset);
            }
            _ => {
                self.binary(Some(dst), op, ty, lhs, rhs);
            }
        }
    }

    /// The bytes at `addr` as a load of `width` gives them, from a value that holds them.
    fn reread(&self, held: usize, signed: bool, dst_ty: IntTy) -> Option<InstrV2> {
        let Held {
            value,
            width,
            loaded,
            ..
        } = self.held[held];
        let ty = self.ty(value);
        let bits = |ty: IntTy| ty.bit_width();
        // The value is the bytes, or the bytes with nothing above them.
        let exact = bits(ty) == width.bits();
        let clear = loaded == Some(false) && !signed;
        if !(exact || clear || (loaded == Some(signed) && ty == dst_ty)) {
            return None;
        }
        let op = match bits(dst_ty).cmp(&bits(ty)) {
            _ if ty == dst_ty => return Some(InstrV2::Copy { dst: 0, src: value }),
            std::cmp::Ordering::Equal => CastOp::Bitcast,
            std::cmp::Ordering::Less => CastOp::Trunc,
            std::cmp::Ordering::Greater if signed => CastOp::SExt,
            std::cmp::Ordering::Greater => CastOp::ZExt,
        };
        Some(InstrV2::Cast {
            dst: 0,
            op,
            src_ty: ty,
            dst_ty,
            src: value,
        })
    }

    /// What `value` holds side by side: itself, if nothing more is known.
    fn held_in(&self, value: u32) -> Vec<Part> {
        let whole = || vec![(0, self.ty(value).bit_width(), value)];
        self.packed.get(&value).cloned().unwrap_or_else(whole)
    }

    /// Makes `dst`, of `ty`, the value with `parts` and nothing else, if that takes no
    /// more than a cast. Whether it did.
    fn unpack(&mut self, dst: u32, ty: IntTy, parts: &[Part]) -> bool {
        match *parts {
            [] => {
                self.konst(Some(dst), ty, 0);
            }
            [(0, bits, value)] if bits == ty.bit_width() => {
                let from = self.ty(value);
                self.cast(dst, CastOp::Bitcast, from, ty, value);
            }
            [(0, bits, value)] if bits < ty.bit_width() => {
                let from = self.ty(value);
                self.cast(dst, CastOp::ZExt, from, ty, value);
            }
            _ => return false,
        }
        true
    }

    /// `dst` as `lhs >> rhs` or as the low bits of `lhs`, if `lhs` holds values side by
    /// side that the shift or the cut leaves whole: `dst` is then the value left, or is
    /// known to hold the values left. Whether `dst` was made.
    fn taken_apart(&mut self, dst: u32, ty: IntTy, lhs: u32, from: u32, to: u32) -> bool {
        let Some(parts) = self.packed.get(&lhs) else {
            return false;
        };
        let mut left = Vec::new();
        for &(at, bits, value) in parts {
            let end = at + bits;
            if end <= from || at >= to {
                continue;
            }
            if at < from || end > to {
                return false;
            }
            left.push((at - from, bits, value));
        }
        if self.unpack(dst, ty, &left) {
            return true;
        }
        self.packed.insert(dst, left);
        false
    }

    /// Notes what `dst`, made by `op` of `lhs` and `rhs`, holds side by side.
    fn pack(&mut self, dst: u32, op: BinOpV2, ty: IntTy, lhs: u32, rhs: u32) {
        let dst = self.value(dst);
        let parts = match op {
            BinOpV2::Shl => {
                let Some(&by) = self.consts.get(&rhs) else {
                    return;
                };
                let (Some(parts), Ok(by)) = (self.packed.get(&lhs), u32::try_from(by)) else {
                    return;
                };
                let fits = |&(at, bits, _): &Part| by < ty.bit_width() - at - bits + 1;
                if by >= ty.bit_width() || !parts.iter().all(fits) {
                    return;
                }
                let moved = |&(at, bits, value): &Part| (at + by, bits, value);
                parts.iter().map(moved).collect()
            }
            BinOpV2::Or | BinOpV2::Xor | BinOpV2::Add => {
                let (Some(left), Some(right)) = (self.packed.get(&lhs), self.packed.get(&rhs))
                else {
                    return;
                };
                let apart = |a: &Part, b: &Part| a.0 + a.1 <= b.0 || b.0 + b.1 <= a.0;
                if !left.iter().all(|a| right.iter().all(|b| apart(a, b))) {
                    return;
                }
                let mut both: Vec<Part> = left.iter().chain(right).copied().collect();
                both.sort_unstable();
                both
            }
            _ => return,
        };
        self.packed.entry(dst).or_insert(parts);
    }

    fn cast(&mut self, dst: u32, op: CastOp, src_ty: IntTy, dst_ty: IntTy, src: u32) {
        if src_ty == dst_ty && matches!(op, CastOp::Bitcast | CastOp::ZExt) {
            return self.is(dst, src);
        }
        let key = (1, op as u8, dst_ty as u8, src, 0);
        let made = match self.made.get(&key) {
            Some(&found) => {
                self.is(dst, found);
                found
            }
            None => {
                self.made.insert(key, dst);
                self.out.push(InstrV2::Cast {
                    dst,
                    op,
                    src_ty,
                    dst_ty,
                    src,
                });
                dst
            }
        };
        // Bits above the value extended are zero; the same bits are the same values.
        let same_bits = op == CastOp::Bitcast && src_ty.bit_width() == dst_ty.bit_width();
        if op == CastOp::ZExt || same_bits {
            let parts = self.held_in(src);
            self.packed.entry(made).or_insert(parts);
        }
    }

    fn instr(&mut self, instr: &InstrV2) {
        match instr.clone() {
            InstrV2::Const { dst, ty, val } => {
                self.konst(Some(dst), ty, val);
            }
            InstrV2::Copy { dst, src } => self.is(dst, self.value(src)),
            InstrV2::Binary {
                dst,
                op,
                op_ty,
                lhs,
                rhs,
            } => {
                let (lhs, rhs) = (self.value(lhs), self.value(rhs));
                let bits = op_ty.bit_width();
                let by = self
                    .consts
                    .get(&rhs)
                    .copied()
                    .filter(|&by| by < u64::from(bits));
                if let (BinOpV2::ShrU, Some(by)) = (op, by) {
                    if self.taken_apart(dst, op_ty, lhs, by as u32, bits) {
                        return;
                    }
                }
                self.arithmetic(dst, op, op_ty, lhs, rhs);
                self.pack(dst, op, op_ty, lhs, rhs);
            }
            InstrV2::Cast {
                dst,
                op,
                src_ty,
                dst_ty,
                src,
            } => {
                let src = self.value(src);
                let cut = op == CastOp::Trunc && dst_ty.bit_width() < src_ty.bit_width();
                if cut && self.taken_apart(dst, dst_ty, src, 0, dst_ty.bit_width()) {
                    return;
                }
                self.cast(dst, op, src_ty, dst_ty, src);
            }
            InstrV2::Load {
                dst,
                width,
                signed,
                dst_ty,
                addr,
            } => {
                let addr = self.value(addr);
                let (base, offset) = self.parts(addr);
                let at = (base, offset as u32, width);
                let there = |held: &Held| (held.base, held.offset, held.width) == at;
                let known = self.held.iter().position(there);
                match known.and_then(|held| self.reread(held, signed, dst_ty)) {
                    Some(InstrV2::Copy { src, .. }) => self.is(dst, src),
                    Some(InstrV2::Cast {
                        op,
                        src_ty,
                        dst_ty,
                        src,
                        ..
                    }) => self.out.push(InstrV2::Cast {
                        dst,
                        op,
                        src_ty,
                        dst_ty,
                        src,
                    }),
                    _ => {
                        self.out.push(InstrV2::Load {
                            dst,
                            width,
                            signed,
                            dst_ty,
                            addr,
                        });
                        self.held.retain(|held| !there(held));
                        self.held.push(Held {
                            base,
                            offset: offset as u32,
                            width,
                            value: dst,
                            loaded: Some(signed),
                        });
                    }
                }
            }
            InstrV2::Store { width, addr, val } => {
                let (addr, val) = (self.value(addr), self.value(val));
                let (base, offset) = self.parts(addr);
                let offset = offset as u32;
                let there = |held: &Held| {
                    (held.base, held.offset, held.width, held.value) == (base, offset, width, val)
                };
                // The bytes are there already.
                if self.held.iter().any(there) {
                    return;
                }
                self.held
                    .retain(|held| held.base == base && held.apart(offset, width));
                self.held.push(Held {
                    base,
                    offset,
                    width,
                    value: val,
                    loaded: None,
                });
                self.out.push(InstrV2::Store { width, addr, val });
            }
            InstrV2::Call { dst, callee, args } => {
                self.held.clear();
                let args = args.iter().map(|&arg| self.value(arg)).collect();
                self.out.push(InstrV2::Call { dst, callee, args });
            }
        }
    }
}

/// Writes each block of `f` with what it works out twice worked out once. What this
/// leaves unread is still there.
pub(super) fn share(f: &mut FunctionV2) {
    let only = carry::only_edges(f);
    // The sums each block written so far knows its values as.
    let mut ends: Vec<Option<HashMap<u32, (u32, u64)>>> = vec![None; f.blocks.len()];
    for b in 0..f.blocks.len() {
        // A parameter that came as the sum of another and a constant is known as that:
        // an address is then formed here as the block before formed it.
        let mut came = Vec::new();
        if let Some((from, then)) = only[b] {
            if let Some(sums) = &ends[from] {
                let args = carry::args_of(&f.blocks[from].term, then);
                let params = &f.blocks[b].params;
                for (param, arg) in params.iter().zip(args) {
                    let Some(&(base, offset)) = sums.get(arg) else {
                        continue;
                    };
                    if let Some(at) = args.iter().position(|arg| *arg == base) {
                        came.push((*param, params[at], offset));
                    }
                }
            }
        }
        let block = &mut f.blocks[b];
        let mut addresses = HashSet::new();
        for instr in block.instrs.iter().rev() {
            match *instr {
                InstrV2::Load { addr, .. } | InstrV2::Store { addr, .. } => {
                    addresses.insert(addr);
                }
                InstrV2::Copy { dst, src } if addresses.contains(&dst) => {
                    addresses.insert(src);
                }
                InstrV2::Binary {
                    dst,
                    op: BinOpV2::Add | BinOpV2::Sub | BinOpV2::Shl,
                    lhs,
                    rhs,
                    ..
                } if addresses.contains(&dst) => addresses.extend([lhs, rhs]),
                _ => {}
            }
        }
        let mut work = Block {
            types: &mut f.value_types,
            out: Vec::with_capacity(block.instrs.len()),
            same: HashMap::new(),
            consts: HashMap::new(),
            constant: HashMap::new(),
            sums: HashMap::new(),
            summed: HashMap::new(),
            made: HashMap::new(),
            held: Vec::new(),
            addresses,
            packed: HashMap::new(),
        };
        for (param, base, offset) in came {
            work.sums.insert(param, (base, offset));
            work.summed.insert((base, offset), param);
        }
        for instr in &block.instrs {
            work.instr(instr);
        }
        block.term = inline::map_term(&block.term, &|value| work.value(value), &|b| b);
        block.instrs = work.out;
        ends[b] = Some(work.sums);
    }
}

#[cfg(test)]
mod tests {
    use super::super::prune;
    use super::*;
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, BlockV2, ModuleV2, TermV2, MINI_IR_V2_VERSION,
    };

    const U32: IntTy = IntTy::U32;
    const MEM: u32 = 256;

    /// A function `(a, b) -> U32` of one block under construction. Addresses are kept
    /// inside memory by masking.
    struct Build {
        types: Vec<IntTy>,
        instrs: Vec<InstrV2>,
    }

    impl Build {
        fn new() -> Build {
            Build {
                types: vec![U32, U32],
                instrs: Vec::new(),
            }
        }

        fn value(&mut self, ty: IntTy) -> u32 {
            self.types.push(ty);
            self.types.len() as u32 - 1
        }

        fn konst(&mut self, val: u64) -> u32 {
            let dst = self.value(U32);
            self.instrs.push(InstrV2::Const { dst, ty: U32, val });
            dst
        }

        fn op(&mut self, op: BinOpV2, lhs: u32, rhs: u32) -> u32 {
            let dst = self.value(op.result_ty(U32));
            self.instrs.push(InstrV2::Binary {
                dst,
                op,
                op_ty: U32,
                lhs,
                rhs,
            });
            dst
        }

        fn op_const(&mut self, op: BinOpV2, lhs: u32, rhs: u64) -> u32 {
            let rhs = self.konst(rhs);
            self.op(op, lhs, rhs)
        }

        /// An address inside memory that depends on `value`, a multiple of four.
        fn inside(&mut self, value: u32) -> u32 {
            self.op_const(BinOpV2::And, value, 0x7C)
        }

        fn load(&mut self, width: MemWidth, signed: bool, ty: IntTy, addr: u32) -> u32 {
            let dst = self.value(ty);
            self.instrs.push(InstrV2::Load {
                dst,
                width,
                signed,
                dst_ty: ty,
                addr,
            });
            dst
        }

        fn word(&mut self, addr: u32) -> u32 {
            self.load(MemWidth::Word, false, U32, addr)
        }

        fn store(&mut self, width: MemWidth, addr: u32, val: u32) {
            self.instrs.push(InstrV2::Store { width, addr, val });
        }

        fn cast(&mut self, op: CastOp, src_ty: IntTy, dst_ty: IntTy, src: u32) -> u32 {
            let dst = self.value(dst_ty);
            self.instrs.push(InstrV2::Cast {
                dst,
                op,
                src_ty,
                dst_ty,
                src,
            });
            dst
        }

        fn module(self, ret: u32) -> ModuleV2 {
            let entry = BlockV2 {
                params: vec![0, 1],
                instrs: self.instrs,
                term: TermV2::Return { val: ret },
            };
            let f = FunctionV2 {
                name: b"f".to_vec(),
                param_count: 2,
                value_types: self.types,
                ret_ty: U32,
                blocks: vec![entry],
            };
            ModuleV2 {
                version: MINI_IR_V2_VERSION,
                feature_flags: 0,
                mem_size: MEM,
                entry_func: 0,
                functions: vec![f],
            }
        }
    }

    /// `before` with its blocks shared; checked to return what `before` does and to leave
    /// memory as it does, on a grid of arguments.
    fn shared(before: &ModuleV2) -> ModuleV2 {
        assert!(validate_v2_module(before));
        let mut after = before.clone();
        for f in &mut after.functions {
            share(f);
            prune::drop_unread(f);
        }
        assert!(validate_v2_module(&after));
        let mem: Vec<u8> = (0..MEM).map(|at| (at * 37 + 11) as u8).collect();
        let values = [0u32, 1, 3, 4, 8, 60, 64, 127, 128, 0x8000_0004, u32::MAX];
        for a in values {
            for b in values {
                let args = [u64::from(a), u64::from(b)];
                let run = |m: &ModuleV2| {
                    let outcome = eval_v2_module(m, 0, &args, &mem, 100_000);
                    outcome.ok().map(|outcome| (outcome.value, outcome.mem))
                };
                assert_eq!(run(&after), run(before), "({a}, {b})");
            }
        }
        after
    }

    fn count(m: &ModuleV2, which: impl Fn(&InstrV2) -> bool) -> usize {
        let block = &m.functions[0].blocks[0];
        block.instrs.iter().filter(|instr| which(instr)).count()
    }

    fn loads(m: &ModuleV2) -> usize {
        count(m, |instr| matches!(instr, InstrV2::Load { .. }))
    }

    fn stores(m: &ModuleV2) -> usize {
        count(m, |instr| matches!(instr, InstrV2::Store { .. }))
    }

    #[test]
    fn bytes_loaded_twice_are_loaded_once() {
        // The same address formed twice, read three times.
        let mut b = Build::new();
        let base = b.inside(0);
        let first = b.op_const(BinOpV2::Add, base, 8);
        let one = b.word(first);
        let two = b.word(first);
        let again = b.op_const(BinOpV2::Add, base, 8);
        let three = b.word(again);
        let sum = b.op(BinOpV2::Add, one, two);
        let ret = b.op(BinOpV2::Xor, sum, three);
        assert_eq!(loads(&shared(&b.module(ret))), 1);
    }

    #[test]
    fn a_store_ends_what_it_may_have_reached() {
        // Beside the bytes, on them, and at an address that may be anywhere.
        for (at, kept) in [(Some(12), true), (Some(6), false), (None, false)] {
            let mut b = Build::new();
            let base = b.inside(0);
            let addr = b.op_const(BinOpV2::Add, base, 8);
            let one = b.word(addr);
            let other = match at {
                Some(offset) => b.op_const(BinOpV2::Add, base, offset),
                None => b.inside(1),
            };
            b.store(MemWidth::Word, other, one);
            let two = b.word(addr);
            let ret = b.op(BinOpV2::Sub, two, one);
            let after = shared(&b.module(ret));
            assert_eq!(loads(&after), if kept { 1 } else { 2 }, "{at:?}");
        }
    }

    #[test]
    fn bytes_that_were_stored_are_not_loaded() {
        let mut b = Build::new();
        let addr = b.inside(0);
        b.store(MemWidth::Word, addr, 1);
        let word = b.word(addr);
        // Storing them again changes nothing.
        b.store(MemWidth::Word, addr, word);
        let ret = b.op_const(BinOpV2::Add, word, 1);
        let after = shared(&b.module(ret));
        assert_eq!((loads(&after), stores(&after)), (0, 1));
    }

    #[test]
    fn narrow_bytes_are_widened_as_the_load_would() {
        for signed in [false, true] {
            let mut b = Build::new();
            let addr = b.inside(0);
            let byte = b.value(IntTy::U8);
            b.instrs.push(InstrV2::Cast {
                dst: byte,
                op: CastOp::Trunc,
                src_ty: U32,
                dst_ty: IntTy::U8,
                src: 1,
            });
            b.store(MemWidth::Byte, addr, byte);
            let wide = b.load(MemWidth::Byte, signed, U32, addr);
            // The low byte of a word that was stored is not known as a byte.
            let next = b.op_const(BinOpV2::Add, addr, 4);
            b.store(MemWidth::Word, next, 1);
            let low = b.load(MemWidth::Byte, signed, U32, next);
            let ret = b.op(BinOpV2::Add, wide, low);
            assert_eq!(loads(&shared(&b.module(ret))), 1, "signed: {signed}");
        }
    }

    #[test]
    fn a_load_of_other_signedness_is_cast_from_the_first() {
        let mut b = Build::new();
        let addr = b.inside(0);
        let unsigned = b.load(MemWidth::Half, false, U32, addr);
        let again = b.load(MemWidth::Half, false, U32, addr);
        let signed = b.load(MemWidth::Half, true, U32, addr);
        let sum = b.op(BinOpV2::Add, unsigned, again);
        let ret = b.op(BinOpV2::Xor, sum, signed);
        // What the signed load gives is not in the zero-extended value as it stands.
        assert_eq!(loads(&shared(&b.module(ret))), 2);
    }

    #[test]
    fn constants_come_out_of_shifts_and_sums() {
        // `mem[base + ((i - 3) << 2)] + mem[base + ((i - 1) << 2)]`, the index kept inside.
        let mut b = Build::new();
        let base = b.konst(64);
        let i = b.op_const(BinOpV2::And, 0, 7);
        let i = b.op_const(BinOpV2::Add, i, 4);
        let mut words = Vec::new();
        for back in [3u64, 1] {
            let index = b.op_const(BinOpV2::Sub, i, back);
            let scaled = b.op_const(BinOpV2::Shl, index, 2);
            let addr = b.op(BinOpV2::Add, base, scaled);
            words.push(b.word(addr));
        }
        let ret = b.op(BinOpV2::Add, words[0], words[1]);
        let after = shared(&b.module(ret));
        let shifts =
            |instr: &InstrV2| matches!(instr, InstrV2::Binary { op, .. } if *op == BinOpV2::Shl);
        assert_eq!((loads(&after), count(&after, shifts)), (2, 1));
    }

    /// A byte of `a` and a half of `b` put side by side by `op`, the half `up` bits
    /// above the byte, and read back by two cuts, the second after a shift of `down`.
    fn side_by_side(op: BinOpV2, up: u64, down: u64) -> ModuleV2 {
        let (byte_ty, half_ty) = (IntTy::U8, IntTy::U16);
        let mut b = Build::new();
        let byte = b.cast(CastOp::Trunc, U32, byte_ty, 0);
        let half = b.cast(CastOp::Trunc, U32, half_ty, 1);
        let low = b.cast(CastOp::ZExt, byte_ty, U32, byte);
        let wide = b.cast(CastOp::ZExt, half_ty, U32, half);
        let high = b.op_const(BinOpV2::Shl, wide, up);
        let both = b.op(op, low, high);
        let byte_back = b.cast(CastOp::Trunc, U32, byte_ty, both);
        let shifted = b.op_const(BinOpV2::ShrU, both, down);
        let half_back = b.cast(CastOp::Trunc, U32, half_ty, shifted);
        let one = b.cast(CastOp::ZExt, byte_ty, U32, byte_back);
        let other = b.cast(CastOp::ZExt, half_ty, U32, half_back);
        let other = b.op_const(BinOpV2::Shl, other, 3);
        let ret = b.op(BinOpV2::Sub, one, other);
        b.module(ret)
    }

    /// The shifts down and the cuts left in the block.
    fn unpacking(m: &ModuleV2) -> (usize, usize) {
        let down =
            |instr: &InstrV2| matches!(instr, InstrV2::Binary { op, .. } if *op == BinOpV2::ShrU);
        let cut =
            |instr: &InstrV2| matches!(instr, InstrV2::Cast { op, .. } if *op == CastOp::Trunc);
        (count(m, down), count(m, cut))
    }

    #[test]
    fn values_put_side_by_side_are_taken_apart_as_they_were() {
        // Only the cuts that made the byte and the half are left.
        for op in [BinOpV2::Or, BinOpV2::Xor, BinOpV2::Add] {
            for up in [8, 16] {
                assert_eq!(unpacking(&shared(&side_by_side(op, up, up))), (0, 2));
            }
        }
    }

    #[test]
    fn a_value_cut_through_or_laid_over_another_is_worked_out() {
        for op in [BinOpV2::Or, BinOpV2::Xor, BinOpV2::Add] {
            // The shift leaves half of the half below the cut.
            assert_eq!(unpacking(&shared(&side_by_side(op, 16, 24))), (1, 3));
            // The shift leaves the half eight bits up, and the cut takes half of it.
            assert_eq!(unpacking(&shared(&side_by_side(op, 16, 8))), (1, 3));
            // The half lies over the byte.
            assert_eq!(unpacking(&shared(&side_by_side(op, 4, 4))), (1, 4));
            // The top of the half is shifted out of the value.
            assert_eq!(unpacking(&shared(&side_by_side(op, 24, 24))), (1, 4));
        }
    }

    #[test]
    fn a_sum_that_may_carry_is_not_side_by_side() {
        // `((h + h) + (byte << 16)) >> 16`: the sum of the halves carries into the byte.
        let mut b = Build::new();
        let byte = b.cast(CastOp::Trunc, U32, IntTy::U8, 0);
        let half = b.cast(CastOp::Trunc, U32, IntTy::U16, 1);
        let wide = b.cast(CastOp::ZExt, IntTy::U16, U32, half);
        let twice = b.op(BinOpV2::Add, wide, wide);
        let low = b.cast(CastOp::ZExt, IntTy::U8, U32, byte);
        let high = b.op_const(BinOpV2::Shl, low, 16);
        let both = b.op(BinOpV2::Add, twice, high);
        let ret = b.op_const(BinOpV2::ShrU, both, 16);
        assert_eq!(unpacking(&shared(&b.module(ret))).0, 1);
    }

    #[test]
    fn what_is_left_of_a_value_cut_through_is_not_the_value() {
        // `h as u32 as u8 as u32 as u16`: the low byte of the half, not the half.
        let mut b = Build::new();
        let half = b.cast(CastOp::Trunc, U32, IntTy::U16, 1);
        let wide = b.cast(CastOp::ZExt, IntTy::U16, U32, half);
        let cut = b.cast(CastOp::Trunc, U32, IntTy::U8, wide);
        let again = b.cast(CastOp::ZExt, IntTy::U8, U32, cut);
        let back = b.cast(CastOp::Trunc, U32, IntTy::U16, again);
        let ret = b.cast(CastOp::ZExt, IntTy::U16, U32, back);
        // The cut of the half and the cut through it.
        assert_eq!(unpacking(&shared(&b.module(ret))), (0, 2));
    }

    /// A block that takes a value and that value with eight added, by one edge or by two
    /// that give them in either order, and returns how far apart they are.
    fn apart_in_the_block_after(two_edges: bool) -> ModuleV2 {
        let mut b = Build::new();
        let base = b.op_const(BinOpV2::Shl, 0, 3);
        let end = b.op_const(BinOpV2::Add, base, 8);
        let (low, high, apart) = (b.value(U32), b.value(U32), b.value(U32));
        let mut m = b.module(0);
        let f = &mut m.functions[0];
        let target = 1;
        f.blocks[0].term = if two_edges {
            TermV2::BrIf {
                cond: 1,
                then_target: target,
                then_args: vec![base, end],
                else_target: target,
                else_args: vec![end, base],
            }
        } else {
            let args = vec![base, end];
            TermV2::Jump { target, args }
        };
        f.blocks.push(BlockV2 {
            params: vec![low, high],
            instrs: vec![InstrV2::Binary {
                dst: apart,
                op: BinOpV2::Sub,
                op_ty: U32,
                lhs: high,
                rhs: low,
            }],
            term: TermV2::Return { val: apart },
        });
        m
    }

    /// A parameter that came by the only edge as a sum is known as the sum.
    #[test]
    fn a_sum_handed_to_a_block_is_known_there() {
        let subtracts = |m: &ModuleV2| {
            let sub = BinOpV2::Sub;
            let instrs = m.functions[0].blocks[1].instrs.iter();
            instrs
                .filter(|instr| matches!(instr, InstrV2::Binary { op, .. } if *op == sub))
                .count()
        };
        assert_eq!(subtracts(&shared(&apart_in_the_block_after(false))), 0);
        assert_eq!(subtracts(&shared(&apart_in_the_block_after(true))), 1);
    }

    /// How far apart two sums of one value are, and whether they are the same, does not
    /// depend on the value.
    #[test]
    fn sums_of_one_value_are_as_far_apart_as_their_constants() {
        let mut b = Build::new();
        let start = b.op_const(BinOpV2::Shl, 0, 3);
        let end = b.op_const(BinOpV2::Add, start, 40);
        let third = b.op_const(BinOpV2::Add, start, 16);
        let back = b.op_const(BinOpV2::Sub, end, 24);
        let apart = b.op(BinOpV2::Sub, end, third);
        let behind = b.op(BinOpV2::Sub, start, end);
        let same = b.op(BinOpV2::Eq, back, third);
        let other = b.op(BinOpV2::Ne, back, third);
        let ends = b.op(BinOpV2::Eq, start, end);
        let differ = b.op(BinOpV2::Ne, end, start);
        let itself = b.op(BinOpV2::Sub, 1, 1);
        // Told apart by what each is shifted by.
        let mut all = b.op(BinOpV2::Xor, apart, behind);
        for (by, value) in [same, other, ends, differ, itself].into_iter().enumerate() {
            let shifted = b.op_const(BinOpV2::Shl, value, 8 + by as u64);
            all = b.op(BinOpV2::Add, all, shifted);
        }
        let after = shared(&b.module(all));
        let ops = [BinOpV2::Sub, BinOpV2::Eq, BinOpV2::Ne];
        let told =
            |instr: &InstrV2| matches!(instr, InstrV2::Binary { op, .. } if ops.contains(op));
        assert_eq!(count(&after, told), 0);
    }

    #[test]
    fn a_call_ends_what_is_known_of_memory() {
        let mut b = Build::new();
        let addr = b.inside(0);
        let one = b.word(addr);
        let dst = b.value(U32);
        b.instrs.push(InstrV2::Call {
            dst,
            callee: 1,
            args: vec![addr],
        });
        let two = b.word(addr);
        let sum = b.op(BinOpV2::Add, one, two);
        let ret = b.op(BinOpV2::Add, sum, dst);
        let mut m = b.module(ret);
        // The callee writes at the address it is given.
        let mut callee = Build::new();
        callee.types = vec![U32];
        let nine = callee.konst(9);
        callee.store(MemWidth::Word, 0, nine);
        let mut callee = callee.module(nine).functions.remove(0);
        callee.param_count = 1;
        callee.blocks[0].params = vec![0];
        m.functions.push(callee);
        assert_eq!(loads(&shared(&m)), 2);
    }
}
