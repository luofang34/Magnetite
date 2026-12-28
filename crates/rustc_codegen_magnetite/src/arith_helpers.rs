//! Software integer arithmetic and memory copies expressed as ordinary MiniIR v2 CFG/SSA
//! functions.
//!
//! These helpers deliberately use only existing MiniIR v2 operations
//! (`Const`/`Binary`/`Load`/`Store`/`Jump`/`BrIf`/`Return`). Consequently they require no
//! codec changes, no optimizer-interface changes, and remain covered by both verified
//! backend gates (Gate 1 `validate_ir_opt`, Gate 2 `validate_rv32i_v2`).
//!
//! `UDiv` and `URem` trap on a zero divisor. The MIR lowering reaches them after Rust's
//! `Assert` check lowered to `TermV2::Trap` (dynamic divisors) or after MIR optimization
//! has proved the divisor nonzero (constant divisors).
//!
//! Every arithmetic helper is `O(width)` in executed instructions and is bit-exact modulo
//! `2^width`, which is exactly the semantics of `wrapping_mul`, `unchecked_mul`,
//! and (for a nonzero divisor) of truncating `div`/`rem`.

use std::collections::HashMap;

use magnetite_ir_v2::{BinOpV2, BlockV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth, TermV2};

/// The integer helper families generated on demand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArithKind {
    /// Modular (wrapping) multiplication.
    Mul,
    /// 32-bit multiplication that also says whether the product fits: `build_mul_overflow`.
    MulOverflow,
    /// Truncating unsigned division.
    UDiv,
    /// Truncating unsigned remainder.
    URem,
}

/// Unsigned MiniIR type of the same bit width as `ty`.
pub fn unsigned_for(ty: IntTy) -> IntTy {
    match ty {
        IntTy::U8 | IntTy::I8 => IntTy::U8,
        IntTy::U16 | IntTy::I16 => IntTy::U16,
        IntTy::U32 | IntTy::I32 => IntTy::U32,
        IntTy::U64 | IntTy::I64 => IntTy::U64,
    }
}

fn unsigned_ty(bits: u32) -> IntTy {
    match bits {
        8 => IntTy::U8,
        16 => IntTy::U16,
        32 => IntTy::U32,
        64 => IntTy::U64,
        _ => panic!("IntTy has a fixed width of 8, 16, 32, or 64 bits"),
    }
}

fn ty_name(ty: IntTy) -> &'static str {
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

/// The family and type of the arithmetic helper that `name` is the name of.
pub fn named(name: &[u8]) -> Option<(ArithKind, IntTy)> {
    let name = std::str::from_utf8(name).ok()?;
    let (operation, ty) = name.strip_prefix("magnetite.internal.")?.split_once('.')?;
    let kind = match operation {
        "mul" => ArithKind::Mul,
        "mulo" => ArithKind::MulOverflow,
        "udiv" => ArithKind::UDiv,
        "urem" => ArithKind::URem,
        _ => return None,
    };
    let tys = [IntTy::U8, IntTy::U16, IntTy::U32, IntTy::U64];
    Some((kind, tys.into_iter().find(|t| ty_name(*t) == ty)?))
}

/// SSA value allocator for one generated helper function.
struct Builder {
    ty: IntTy,
    value_types: Vec<IntTy>,
}

impl Builder {
    fn new(ty: IntTy) -> Self {
        Self {
            ty,
            // Entry block parameters: lhs (id 0) and rhs (id 1).
            value_types: vec![ty, ty],
        }
    }

    fn val(&mut self, ty: IntTy) -> u32 {
        let id = self.value_types.len() as u32;
        self.value_types.push(ty);
        id
    }

    fn params(&mut self, count: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            ids.push(self.val(self.ty));
        }
        ids
    }

    fn konst(&mut self, instrs: &mut Vec<InstrV2>, value: u64) -> u32 {
        let dst = self.val(self.ty);
        instrs.push(InstrV2::Const {
            dst,
            ty: self.ty,
            val: value & self.ty.mask(),
        });
        dst
    }

    fn bin(&mut self, instrs: &mut Vec<InstrV2>, op: BinOpV2, lhs: u32, rhs: u32) -> u32 {
        let dst = self.val(op.result_ty(self.ty));
        instrs.push(InstrV2::Binary {
            dst,
            op,
            op_ty: self.ty,
            lhs,
            rhs,
        });
        dst
    }
}

/// Modular shift-and-add multiplication: `result = sum over set bits of one factor of the
/// other factor shifted to that bit`.
///
/// One factor is doubled and the other halved each iteration, so no variable-distance shift
/// is needed, every intermediate product is already reduced modulo `2^width`, and the loop
/// ends at the highest set bit of the halved factor, which is the smaller of the two.
fn build_mul(ty: IntTy) -> FunctionV2 {
    let mut b = Builder::new(ty);

    // 0: the smaller factor counts the iterations.
    let mut entry = Vec::new();
    let swap = b.bin(&mut entry, BinOpV2::LtU, 0, 1);
    let entry_term = TermV2::BrIf {
        cond: swap,
        then_target: 1,
        then_args: vec![1, 0],
        else_target: 1,
        else_args: vec![0, 1],
    };

    // 1: (doubled, halved).
    let start = b.params(2);
    let mut start_instrs = Vec::new();
    let zero = b.konst(&mut start_instrs, 0);
    let more = b.bin(&mut start_instrs, BinOpV2::Ne, start[1], zero);
    let start_term = TermV2::BrIf {
        cond: more,
        then_target: 2,
        then_args: vec![zero, start[0], start[1]],
        else_target: 3,
        else_args: vec![zero],
    };

    // 2: one bit of the halved factor — (result, doubled, halved).
    let body = b.params(3);
    let mut body_instrs = Vec::new();
    let one = b.konst(&mut body_instrs, 1);
    let zero = b.konst(&mut body_instrs, 0);
    let low_bit = b.bin(&mut body_instrs, BinOpV2::And, body[2], one);
    // All ones where the bit is set.
    let mask = b.bin(&mut body_instrs, BinOpV2::Sub, zero, low_bit);
    let term = b.bin(&mut body_instrs, BinOpV2::And, body[1], mask);
    let sum = b.bin(&mut body_instrs, BinOpV2::Add, body[0], term);
    let doubled = b.bin(&mut body_instrs, BinOpV2::Shl, body[1], one);
    let halved = b.bin(&mut body_instrs, BinOpV2::ShrU, body[2], one);
    let more = b.bin(&mut body_instrs, BinOpV2::Ne, halved, zero);
    let body_term = TermV2::BrIf {
        cond: more,
        then_target: 2,
        then_args: vec![sum, doubled, halved],
        else_target: 3,
        else_args: vec![sum],
    };

    // 3: return the accumulator.
    let ret = b.params(1);
    let return_value = ret[0];

    FunctionV2 {
        name: Vec::new(),
        value_types: b.value_types,
        param_count: 2,
        ret_ty: ty,
        blocks: vec![
            BlockV2 {
                params: vec![0, 1],
                instrs: entry,
                term: entry_term,
            },
            BlockV2 {
                params: start,
                instrs: start_instrs,
                term: start_term,
            },
            BlockV2 {
                params: body,
                instrs: body_instrs,
                term: body_term,
            },
            BlockV2 {
                params: ret,
                instrs: Vec::new(),
                term: TermV2::Return { val: return_value },
            },
        ],
    }
}

/// `build_mul` on 32-bit factors, widened to 64 bits with bit 32 set where the whole
/// product does not fit 32 bits.
///
/// The product does not fit where an addition carries, or where the doubled factor loses
/// its top bit while a bit of the halved one is still to come: the copy that bit adds is
/// then past 32 bits by itself.
fn build_mul_overflow() -> FunctionV2 {
    let ty = IntTy::U32;
    let mut b = Builder::new(ty);

    // 0: the smaller factor counts the iterations.
    let mut entry = Vec::new();
    let swap = b.bin(&mut entry, BinOpV2::LtU, 0, 1);
    let entry_term = TermV2::BrIf {
        cond: swap,
        then_target: 1,
        then_args: vec![1, 0],
        else_target: 1,
        else_args: vec![0, 1],
    };

    // 1: (doubled, halved).
    let start = b.params(2);
    let mut start_instrs = Vec::new();
    let zero = b.konst(&mut start_instrs, 0);
    let more = b.bin(&mut start_instrs, BinOpV2::Ne, start[1], zero);
    let start_term = TermV2::BrIf {
        cond: more,
        then_target: 2,
        then_args: vec![zero, start[0], start[1], zero],
        else_target: 3,
        else_args: vec![zero, zero],
    };

    // 2: one bit of the halved factor — (result, doubled, halved, overflowed).
    let body = b.params(4);
    let mut body_instrs = Vec::new();
    let one = b.konst(&mut body_instrs, 1);
    let zero = b.konst(&mut body_instrs, 0);
    let top_bit = b.konst(&mut body_instrs, 31);
    let low_bit = b.bin(&mut body_instrs, BinOpV2::And, body[2], one);
    let mask = b.bin(&mut body_instrs, BinOpV2::Sub, zero, low_bit);
    let term = b.bin(&mut body_instrs, BinOpV2::And, body[1], mask);
    let sum = b.bin(&mut body_instrs, BinOpV2::Add, body[0], term);
    let carried = b.bin(&mut body_instrs, BinOpV2::LtU, sum, term);
    let halved = b.bin(&mut body_instrs, BinOpV2::ShrU, body[2], one);
    let more = b.bin(&mut body_instrs, BinOpV2::Ne, halved, zero);
    let top = b.bin(&mut body_instrs, BinOpV2::ShrU, body[1], top_bit);
    let lost = b.bin(&mut body_instrs, BinOpV2::And, top, more);
    let overflowed = b.bin(&mut body_instrs, BinOpV2::Or, body[3], carried);
    let overflowed = b.bin(&mut body_instrs, BinOpV2::Or, overflowed, lost);
    let doubled = b.bin(&mut body_instrs, BinOpV2::Shl, body[1], one);
    let body_term = TermV2::BrIf {
        cond: more,
        then_target: 2,
        then_args: vec![sum, doubled, halved, overflowed],
        else_target: 3,
        else_args: vec![sum, overflowed],
    };

    // 3: (result, overflowed) as one value.
    let ret = b.params(2);
    let wide = IntTy::U64;
    let mut ret_instrs = Vec::new();
    let mut widen = |b: &mut Builder, src: u32| {
        let dst = b.val(wide);
        ret_instrs.push(InstrV2::Cast {
            dst,
            op: CastOp::ZExt,
            src_ty: ty,
            dst_ty: wide,
            src,
        });
        dst
    };
    let (low, flag) = (widen(&mut b, ret[0]), widen(&mut b, ret[1]));
    let (by, high, packed) = (b.val(wide), b.val(wide), b.val(wide));
    ret_instrs.push(InstrV2::Const {
        dst: by,
        ty: wide,
        val: 32,
    });
    for (dst, op, lhs, rhs) in [
        (high, BinOpV2::Shl, flag, by),
        (packed, BinOpV2::Or, low, high),
    ] {
        ret_instrs.push(InstrV2::Binary {
            dst,
            op,
            op_ty: wide,
            lhs,
            rhs,
        });
    }

    FunctionV2 {
        name: Vec::new(),
        value_types: b.value_types,
        param_count: 2,
        ret_ty: wide,
        blocks: vec![
            BlockV2 {
                params: vec![0, 1],
                instrs: entry,
                term: entry_term,
            },
            BlockV2 {
                params: start,
                instrs: start_instrs,
                term: start_term,
            },
            BlockV2 {
                params: body,
                instrs: body_instrs,
                term: body_term,
            },
            BlockV2 {
                params: ret,
                instrs: ret_instrs,
                term: TermV2::Return { val: packed },
            },
        ],
    }
}

/// Restoring division/remainder that only visits the quotient bits that can be set.
///
/// The divisor is first shifted up while it stays at most half the dividend, by an eighth of
/// the width at a time and then by a bit at a time, with `bit` following it from one: `rhs << k <= lhs` for the
/// largest such `k`, and `bit = 1 << k`. Neither shift overflows, since the shifted divisor
/// is never above the dividend. From there each iteration subtracts the divisor where it
/// fits, records `bit` in the quotient, and halves both, down to the divisor itself.
///
/// A zero divisor traps: Rust's own check comes first wherever it is needed, and the first
/// loop would not end.
fn build_div_rem(ty: IntTy, remainder: bool) -> FunctionV2 {
    const TRAP: u32 = 1;
    const ALIGN_BYTES: u32 = 2;
    const ALIGN_BITS: u32 = 4;
    const DIVIDE: u32 = 6;
    const RETURN: u32 = 9;

    let mut b = Builder::new(ty);
    let mut blocks = Vec::new();

    // 0: (lhs, rhs).
    let mut entry = Vec::new();
    let zero = b.konst(&mut entry, 0);
    let one = b.konst(&mut entry, 1);
    let no_divisor = b.bin(&mut entry, BinOpV2::Eq, 1, zero);
    blocks.push(BlockV2 {
        params: vec![0, 1],
        instrs: entry,
        term: TermV2::BrIf {
            cond: no_divisor,
            then_target: TRAP,
            then_args: Vec::new(),
            else_target: ALIGN_BYTES,
            else_args: vec![0, 1, one],
        },
    });
    blocks.push(BlockV2 {
        params: Vec::new(),
        instrs: Vec::new(),
        term: TermV2::Trap,
    });

    // 2..=5: shift `(rhs, bit)` up by `step` while `rhs <= lhs >> step` — (lhs, rhs, bit).
    let steps = [u64::from(ty.bit_width()) / 8, 1];
    for (step, header) in steps.into_iter().zip([ALIGN_BYTES, ALIGN_BITS]) {
        let at = b.params(3);
        let mut instrs = Vec::new();
        let by = b.konst(&mut instrs, step);
        let limit = b.bin(&mut instrs, BinOpV2::ShrU, at[0], by);
        let fits = b.bin(&mut instrs, BinOpV2::LeU, at[1], limit);
        let done_args = if header == ALIGN_BYTES {
            at.clone()
        } else {
            let quotient = b.konst(&mut instrs, 0);
            vec![at[0], at[1], at[2], quotient]
        };
        blocks.push(BlockV2 {
            params: at.clone(),
            instrs,
            term: TermV2::BrIf {
                cond: fits,
                then_target: header + 1,
                then_args: at,
                else_target: header + 2,
                else_args: done_args,
            },
        });
        let at = b.params(3);
        let mut instrs = Vec::new();
        let by = b.konst(&mut instrs, step);
        let rhs = b.bin(&mut instrs, BinOpV2::Shl, at[1], by);
        let bit = b.bin(&mut instrs, BinOpV2::Shl, at[2], by);
        blocks.push(BlockV2 {
            params: at.clone(),
            instrs,
            term: TermV2::Jump {
                target: header,
                args: vec![at[0], rhs, bit],
            },
        });
    }

    // 6: one quotient bit — (lhs, rhs, bit, quotient).
    let at = b.params(4);
    let mut instrs = Vec::new();
    let fits = b.bin(&mut instrs, BinOpV2::GeU, at[0], at[1]);
    blocks.push(BlockV2 {
        params: at.clone(),
        instrs,
        term: TermV2::BrIf {
            cond: fits,
            then_target: DIVIDE + 1,
            then_args: at.clone(),
            else_target: DIVIDE + 2,
            else_args: at,
        },
    });

    // 7: subtract the divisor and record the bit.
    let at = b.params(4);
    let mut instrs = Vec::new();
    let lhs = b.bin(&mut instrs, BinOpV2::Sub, at[0], at[1]);
    let quotient = b.bin(&mut instrs, BinOpV2::Or, at[3], at[2]);
    blocks.push(BlockV2 {
        params: at.clone(),
        instrs,
        term: TermV2::Jump {
            target: DIVIDE + 2,
            args: vec![lhs, at[1], at[2], quotient],
        },
    });

    // 8: the next bit down, if there is one.
    let at = b.params(4);
    let mut instrs = Vec::new();
    let one = b.konst(&mut instrs, 1);
    let zero = b.konst(&mut instrs, 0);
    let rhs = b.bin(&mut instrs, BinOpV2::ShrU, at[1], one);
    let bit = b.bin(&mut instrs, BinOpV2::ShrU, at[2], one);
    let more = b.bin(&mut instrs, BinOpV2::Ne, bit, zero);
    blocks.push(BlockV2 {
        params: at.clone(),
        instrs,
        term: TermV2::BrIf {
            cond: more,
            then_target: DIVIDE,
            then_args: vec![at[0], rhs, bit, at[3]],
            else_target: RETURN,
            else_args: vec![at[3], at[0]],
        },
    });

    // 9: return the quotient or what is left of the dividend.
    let ret = b.params(2);
    let returned_value = if remainder { ret[1] } else { ret[0] };
    blocks.push(BlockV2 {
        params: ret,
        instrs: Vec::new(),
        term: TermV2::Return {
            val: returned_value,
        },
    });

    FunctionV2 {
        name: Vec::new(),
        value_types: b.value_types,
        param_count: 2,
        ret_ty: ty,
        blocks,
    }
}

/// Chunks that one iteration of `build_copy` moves while that many are left.
const COPY_UNROLL: u32 = 4;

/// `copy(dst, src, count)`: copies `count` chunks of `width` from `src` to `dst`, lowest
/// address first and one at a time, and returns zero.
///
/// With `dst` above `src` and the ranges overlapping, the chunks between the two addresses
/// repeat through the destination, which is how an array is filled with its first element.
fn build_copy(width: MemWidth) -> FunctionV2 {
    let ty = IntTy::U32;
    let chunk_ty = unsigned_ty(width.bits());
    let mut b = Builder::new(ty);
    let entry = vec![0, 1, b.val(ty)];

    // Moves `chunks` chunks from (dst, src, count) and counts them off.
    let moved = |b: &mut Builder, from: &[u32], chunks: u32, instrs: &mut Vec<InstrV2>| {
        for at in 0..chunks {
            let (mut dst, mut src) = (from[0], from[1]);
            if at > 0 {
                let offset = b.konst(instrs, u64::from(at * width.bytes()));
                dst = b.bin(instrs, BinOpV2::Add, dst, offset);
                src = b.bin(instrs, BinOpV2::Add, src, offset);
            }
            let chunk = b.val(chunk_ty);
            instrs.push(InstrV2::Load {
                dst: chunk,
                width,
                signed: false,
                dst_ty: chunk_ty,
                addr: src,
            });
            instrs.push(InstrV2::Store {
                width,
                addr: dst,
                val: chunk,
            });
        }
        let step = b.konst(instrs, u64::from(chunks * width.bytes()));
        let next_dst = b.bin(instrs, BinOpV2::Add, from[0], step);
        let next_src = b.bin(instrs, BinOpV2::Add, from[1], step);
        let count = b.konst(instrs, u64::from(chunks));
        let next_count = b.bin(instrs, BinOpV2::Sub, from[2], count);
        vec![next_dst, next_src, next_count]
    };
    // Whether (dst, src, count) has `chunks` chunks left: on to `body` with them, else
    // to `otherwise`.
    let enough = |b: &mut Builder, from: Vec<u32>, chunks: u32, instrs: &mut Vec<InstrV2>| {
        let least = b.konst(instrs, u64::from(chunks));
        b.bin(instrs, BinOpV2::GeU, from[2], least)
    };

    // 1: (dst, src, count), before the first chunk.
    let start = b.params(3);
    let mut start_instrs = Vec::new();
    let start_many = enough(&mut b, start.clone(), COPY_UNROLL, &mut start_instrs);

    // 2: several chunks, while that many are left.
    let many = b.params(3);
    let mut many_instrs = Vec::new();
    let after_many = moved(&mut b, &many, COPY_UNROLL, &mut many_instrs);
    let again_many = enough(&mut b, after_many.clone(), COPY_UNROLL, &mut many_instrs);

    // 3: (dst, src, count) with fewer left than block 2 moves.
    let rest = b.params(3);
    let mut rest_instrs = Vec::new();
    let rest_any = enough(&mut b, rest.clone(), 1, &mut rest_instrs);

    // 4: one chunk.
    let single = b.params(3);
    let mut single_instrs = Vec::new();
    let after_single = moved(&mut b, &single, 1, &mut single_instrs);
    let again_single = enough(&mut b, after_single.clone(), 1, &mut single_instrs);

    // 5: done.
    let mut done_instrs = Vec::new();
    let result = b.konst(&mut done_instrs, 0);

    let branch = |cond, then_target, else_target, args: Vec<u32>| TermV2::BrIf {
        cond,
        then_target,
        then_args: args.clone(),
        else_target,
        else_args: if else_target == 5 { Vec::new() } else { args },
    };
    FunctionV2 {
        name: Vec::new(),
        value_types: b.value_types,
        param_count: 3,
        ret_ty: ty,
        blocks: vec![
            BlockV2 {
                params: entry.clone(),
                instrs: Vec::new(),
                term: TermV2::Jump {
                    target: 1,
                    args: entry,
                },
            },
            BlockV2 {
                params: start.clone(),
                instrs: start_instrs,
                term: branch(start_many, 2, 3, start),
            },
            BlockV2 {
                params: many,
                instrs: many_instrs,
                term: branch(again_many, 2, 3, after_many),
            },
            BlockV2 {
                params: rest.clone(),
                instrs: rest_instrs,
                term: branch(rest_any, 4, 5, rest),
            },
            BlockV2 {
                params: single,
                instrs: single_instrs,
                term: branch(again_single, 4, 5, after_single),
            },
            BlockV2 {
                params: Vec::new(),
                instrs: done_instrs,
                term: TermV2::Return { val: result },
            },
        ],
    }
}

/// `move(dst, src, count)`: copies `count` chunks of `width` from `src` to `dst` as if
/// through a buffer, whichever way the ranges overlap, and returns zero.
fn build_move(width: MemWidth) -> FunctionV2 {
    let ty = IntTy::U32;
    let chunk_ty = unsigned_ty(width.bits());
    let mut b = Builder::new(ty);
    let entry = vec![0, 1, b.val(ty)];
    let copy_chunk = |b: &mut Builder, instrs: &mut Vec<InstrV2>, dst: u32, src: u32| {
        let chunk = b.val(chunk_ty);
        instrs.push(InstrV2::Load {
            dst: chunk,
            width,
            signed: false,
            dst_ty: chunk_ty,
            addr: src,
        });
        instrs.push(InstrV2::Store {
            width,
            addr: dst,
            val: chunk,
        });
    };

    // 0: a destination below the source is copied lowest address first.
    let mut entry_instrs = Vec::new();
    let upward = b.bin(&mut entry_instrs, BinOpV2::LtU, entry[0], entry[1]);

    // 1: upward loop header — (dst, src, count).
    let up = b.params(3);
    let mut up_instrs = Vec::new();
    let zero = b.konst(&mut up_instrs, 0);
    let up_more = b.bin(&mut up_instrs, BinOpV2::Ne, up[2], zero);

    // 2: copy one chunk and step up.
    let up_body = b.params(3);
    let mut up_body_instrs = Vec::new();
    copy_chunk(&mut b, &mut up_body_instrs, up_body[0], up_body[1]);
    let step = b.konst(&mut up_body_instrs, u64::from(width.bytes()));
    let up_dst = b.bin(&mut up_body_instrs, BinOpV2::Add, up_body[0], step);
    let up_src = b.bin(&mut up_body_instrs, BinOpV2::Add, up_body[1], step);
    let one = b.konst(&mut up_body_instrs, 1);
    let up_count = b.bin(&mut up_body_instrs, BinOpV2::Sub, up_body[2], one);

    // 3: done.
    let mut done_instrs = Vec::new();
    let result = b.konst(&mut done_instrs, 0);

    // 4: the downward loop starts past the last chunk of both ranges.
    let ends = b.params(3);
    let mut ends_instrs = Vec::new();
    let shift = b.konst(&mut ends_instrs, u64::from(width.bytes().trailing_zeros()));
    let len = b.bin(&mut ends_instrs, BinOpV2::Shl, ends[2], shift);
    let dst_end = b.bin(&mut ends_instrs, BinOpV2::Add, ends[0], len);
    let src_end = b.bin(&mut ends_instrs, BinOpV2::Add, ends[1], len);

    // 5: downward loop header — (dst, src, count).
    let down = b.params(3);
    let mut down_instrs = Vec::new();
    let zero = b.konst(&mut down_instrs, 0);
    let down_more = b.bin(&mut down_instrs, BinOpV2::Ne, down[2], zero);

    // 6: step down and copy one chunk.
    let down_body = b.params(3);
    let mut down_body_instrs = Vec::new();
    let step = b.konst(&mut down_body_instrs, u64::from(width.bytes()));
    let down_dst = b.bin(&mut down_body_instrs, BinOpV2::Sub, down_body[0], step);
    let down_src = b.bin(&mut down_body_instrs, BinOpV2::Sub, down_body[1], step);
    copy_chunk(&mut b, &mut down_body_instrs, down_dst, down_src);
    let one = b.konst(&mut down_body_instrs, 1);
    let down_count = b.bin(&mut down_body_instrs, BinOpV2::Sub, down_body[2], one);

    let jump = |target: u32, args: Vec<u32>| TermV2::Jump { target, args };
    let loop_or_done = |cond: u32, body: u32, args: Vec<u32>| TermV2::BrIf {
        cond,
        then_target: body,
        then_args: args,
        else_target: 3,
        else_args: Vec::new(),
    };
    let block = |params: Vec<u32>, instrs: Vec<InstrV2>, term: TermV2| BlockV2 {
        params,
        instrs,
        term,
    };
    FunctionV2 {
        name: Vec::new(),
        value_types: b.value_types,
        param_count: 3,
        ret_ty: ty,
        blocks: vec![
            block(
                entry.clone(),
                entry_instrs,
                TermV2::BrIf {
                    cond: upward,
                    then_target: 1,
                    then_args: entry.clone(),
                    else_target: 4,
                    else_args: entry,
                },
            ),
            block(up.clone(), up_instrs, loop_or_done(up_more, 2, up)),
            block(
                up_body,
                up_body_instrs,
                jump(1, vec![up_dst, up_src, up_count]),
            ),
            block(Vec::new(), done_instrs, TermV2::Return { val: result }),
            block(
                ends.clone(),
                ends_instrs,
                jump(5, vec![dst_end, src_end, ends[2]]),
            ),
            block(down.clone(), down_instrs, loop_or_done(down_more, 6, down)),
            block(
                down_body,
                down_body_instrs,
                jump(5, vec![down_dst, down_src, down_count]),
            ),
        ],
    }
}

/// Lazily generated, cached `MiniIR v2` helpers appended after all user functions of the
/// module being lowered.
pub struct ArithHelpers {
    first_index: u32,
    functions: Vec<FunctionV2>,
    names: Vec<String>,
    param_types: Vec<Vec<IntTy>>,
    ret_types: Vec<IntTy>,
    indices: HashMap<(ArithKind, u32), u32>,
    copies: HashMap<(u32, bool), u32>,
}

impl ArithHelpers {
    /// `first_index` is the function index the first generated helper receives;
    /// it must equal the number of user functions so user indices stay unchanged.
    pub fn new(first_index: u32) -> Self {
        Self {
            first_index,
            functions: Vec::new(),
            names: Vec::new(),
            param_types: Vec::new(),
            ret_types: Vec::new(),
            indices: HashMap::new(),
            copies: HashMap::new(),
        }
    }

    /// Index of `function`, a generated function that joins the helpers under `name`.
    pub fn add(&mut self, function: FunctionV2, name: String, params: Vec<IntTy>) -> u32 {
        self.push(function, name, params)
    }

    fn push(&mut self, mut function: FunctionV2, name: String, params: Vec<IntTy>) -> u32 {
        // Dots cannot occur in an ordinary Rust `item_name`, so these names cannot
        // collide with a user function while staying valid printable-ASCII MiniIR names.
        function.name = name.as_bytes().to_vec();
        let index = self.first_index + self.functions.len() as u32;
        self.ret_types.push(function.ret_ty);
        self.functions.push(function);
        self.names.push(name);
        self.param_types.push(params);
        index
    }

    /// Index of the helper that copies chunks of `width`, generating it on first use:
    /// `build_move` when the ranges may overlap either way, else `build_copy`.
    pub fn copy(&mut self, width: MemWidth, overlapping: bool) -> u32 {
        let key = (width.bits(), overlapping);
        if let Some(&index) = self.copies.get(&key) {
            return index;
        }
        let (function, operation) = if overlapping {
            (build_move(width), "move")
        } else {
            (build_copy(width), "copy")
        };
        let chunk = ty_name(unsigned_ty(width.bits()));
        let name = format!("magnetite.internal.{operation}.{chunk}");
        let index = self.push(function, name, vec![IntTy::U32; 3]);
        self.copies.insert(key, index);
        index
    }

    /// Index of the `kind`/`bits` helper, generating it on first use.
    pub fn get_or_insert(&mut self, kind: ArithKind, bits: u32) -> u32 {
        let key = (kind, bits);
        if let Some(&index) = self.indices.get(&key) {
            return index;
        }
        let ty = unsigned_ty(bits);
        let function = match kind {
            ArithKind::Mul => build_mul(ty),
            ArithKind::MulOverflow => {
                assert_eq!(bits, 32, "a narrower product fits 32 bits whole");
                build_mul_overflow()
            }
            ArithKind::UDiv => build_div_rem(ty, false),
            ArithKind::URem => build_div_rem(ty, true),
        };
        let operation = match kind {
            ArithKind::Mul => "mul",
            ArithKind::MulOverflow => "mulo",
            ArithKind::UDiv => "udiv",
            ArithKind::URem => "urem",
        };
        let name = format!("magnetite.internal.{operation}.{}", ty_name(ty));
        let index = self.push(function, name, vec![ty, ty]);
        self.indices.insert(key, index);
        index
    }

    /// Generated helper functions and their per-function metadata, in index order.
    #[allow(clippy::type_complexity)]
    pub fn finish(self) -> (Vec<FunctionV2>, Vec<String>, Vec<Vec<IntTy>>, Vec<IntTy>) {
        (self.functions, self.names, self.param_types, self.ret_types)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, EvalErrorV2, ModuleV2, MINI_IR_V2_FEATURE_TRAP,
        MINI_IR_V2_VERSION,
    };

    /// Generous fuel: the widest helper runs 64 iterations of at most ~16 instructions.
    const FUEL: u32 = 100_000;

    fn helper_module(kind: ArithKind, ty: IntTy) -> (ModuleV2, u32) {
        let mut helpers = ArithHelpers::new(0);
        let idx = helpers.get_or_insert(kind, ty.bit_width());
        let (functions, names, param_types, ret_types) = helpers.finish();
        assert_eq!(functions.len(), 1);
        assert_eq!(names.len(), 1);
        assert_eq!(param_types, vec![vec![unsigned_for(ty), unsigned_for(ty)]]);
        assert_eq!(ret_types, vec![unsigned_for(ty)]);
        let module = ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: MINI_IR_V2_FEATURE_TRAP,
            mem_size: 0,
            entry_func: idx,
            functions,
        };
        assert!(
            validate_v2_module(&module),
            "generated {kind:?}/{} helper must satisfy validate_v2_module",
            ty.bit_width()
        );
        assert_eq!(idx, 0);
        (module, idx)
    }

    fn eval(kind: ArithKind, ty: IntTy, lhs: u64, rhs: u64) -> u64 {
        let (module, idx) = helper_module(kind, ty);
        let args = vec![lhs & ty.mask(), rhs & ty.mask()];
        eval_v2_module(&module, idx, &args, &[], FUEL)
            .unwrap_or_else(|e| panic!("{kind:?}/{} eval failed: {e:?}", ty.bit_width()))
            .value
    }

    fn check_mul_in(module: &ModuleV2, idx: u32, ty: IntTy, a: u64, b: u64) {
        let mask = ty.mask();
        let expected = a.wrapping_mul(b) & mask;
        let args = vec![a & mask, b & mask];
        let got = eval_v2_module(module, idx, &args, &[], FUEL)
            .unwrap_or_else(|e| panic!("Mul/{} eval failed: {e:?}", ty.bit_width()))
            .value;
        assert_eq!(got, expected, "Mul/{a} * {b} @ {} bits", ty.bit_width());
    }

    fn check_div_rem_in(
        udiv_mod: &ModuleV2,
        urem_mod: &ModuleV2,
        idx: u32,
        ty: IntTy,
        a: u64,
        b: u64,
    ) {
        assert_ne!(b, 0, "the UDiv/URem precondition is a nonzero divisor");
        let (a, b) = (a & ty.mask(), b & ty.mask());
        assert_ne!(b, 0);
        let args = vec![a, b];
        let q = eval_v2_module(udiv_mod, idx, &args, &[], FUEL)
            .unwrap_or_else(|e| panic!("UDiv/{} eval failed: {e:?}", ty.bit_width()))
            .value;
        assert_eq!(q, a / b, "UDiv/{a} / {b} @ {} bits", ty.bit_width());
        let r = eval_v2_module(urem_mod, idx, &args, &[], FUEL)
            .unwrap_or_else(|e| panic!("URem/{} eval failed: {e:?}", ty.bit_width()))
            .value;
        assert_eq!(r, a % b, "URem/{a} % {b} @ {} bits", ty.bit_width());
    }

    /// Build a standalone MiniIR v2 wrapper around the unsigned div/rem helper that
    /// matches `mir_lower::FnLowerCtx::emit_div_rem` for signed types.
    fn signed_div_rem_module(ty: IntTy, remainder: bool) -> (ModuleV2, u32) {
        assert!(ty.is_signed());
        let unsigned_ty = unsigned_for(ty);
        let mut helpers = ArithHelpers::new(1);
        let kind = if remainder {
            ArithKind::URem
        } else {
            ArithKind::UDiv
        };
        let callee = helpers.get_or_insert(kind, ty.bit_width());
        let (mut functions, _, _, _) = helpers.finish();

        let mut b = Builder::new(ty);
        let mut instrs = Vec::new();
        let top_shift = b.konst(&mut instrs, ty.bit_width() as u64 - 1);
        let neg_lhs = b.bin(&mut instrs, BinOpV2::ShrS, 0, top_shift);
        let neg_rhs = b.bin(&mut instrs, BinOpV2::ShrS, 1, top_shift);
        let abs_lhs = b.bin(&mut instrs, BinOpV2::Xor, 0, neg_lhs);
        let abs_lhs = b.bin(&mut instrs, BinOpV2::Sub, abs_lhs, neg_lhs);
        let abs_rhs = b.bin(&mut instrs, BinOpV2::Xor, 1, neg_rhs);
        let abs_rhs = b.bin(&mut instrs, BinOpV2::Sub, abs_rhs, neg_rhs);

        let u_lhs = b.val(unsigned_ty);
        instrs.push(InstrV2::Cast {
            dst: u_lhs,
            op: magnetite_ir_v2::CastOp::Bitcast,
            src_ty: ty,
            dst_ty: unsigned_ty,
            src: abs_lhs,
        });
        let u_rhs = b.val(unsigned_ty);
        instrs.push(InstrV2::Cast {
            dst: u_rhs,
            op: magnetite_ir_v2::CastOp::Bitcast,
            src_ty: ty,
            dst_ty: unsigned_ty,
            src: abs_rhs,
        });
        let u_res = b.val(unsigned_ty);
        instrs.push(InstrV2::Call {
            dst: u_res,
            callee,
            args: vec![u_lhs, u_rhs],
        });
        let s_res = b.val(ty);
        instrs.push(InstrV2::Cast {
            dst: s_res,
            op: magnetite_ir_v2::CastOp::Bitcast,
            src_ty: unsigned_ty,
            dst_ty: ty,
            src: u_res,
        });
        let mask = if remainder {
            neg_lhs
        } else {
            b.bin(&mut instrs, BinOpV2::Xor, neg_lhs, neg_rhs)
        };
        let flipped = b.bin(&mut instrs, BinOpV2::Xor, s_res, mask);
        let out = b.bin(&mut instrs, BinOpV2::Sub, flipped, mask);

        let wrapper = FunctionV2 {
            name: b"signed_div_rem".to_vec(),
            value_types: b.value_types,
            param_count: 2,
            ret_ty: ty,
            blocks: vec![BlockV2 {
                params: vec![0, 1],
                instrs,
                term: TermV2::Return { val: out },
            }],
        };
        let mut all_funcs = vec![wrapper];
        all_funcs.append(&mut functions);
        let module = ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: MINI_IR_V2_FEATURE_TRAP,
            mem_size: 0,
            entry_func: 0,
            functions: all_funcs,
        };
        assert!(validate_v2_module(&module));
        (module, 0)
    }

    fn check_sdiv_srem_in(
        sdiv_mod: &ModuleV2,
        srem_mod: &ModuleV2,
        idx: u32,
        ty: IntTy,
        a: i64,
        b: i64,
    ) {
        let mask = ty.mask();
        let args = vec![(a as u64) & mask, (b as u64) & mask];
        let q = eval_v2_module(sdiv_mod, idx, &args, &[], FUEL)
            .unwrap_or_else(|e| panic!("SDiv/{} eval failed: {e:?}", ty.bit_width()))
            .value;
        let r = eval_v2_module(srem_mod, idx, &args, &[], FUEL)
            .unwrap_or_else(|e| panic!("SRem/{} eval failed: {e:?}", ty.bit_width()))
            .value;
        let (exp_q, exp_r) = match ty {
            IntTy::I8 => {
                let (a, b) = (a as i8, b as i8);
                (a.wrapping_div(b) as i64, a.wrapping_rem(b) as i64)
            }
            IntTy::I16 => {
                let (a, b) = (a as i16, b as i16);
                (a.wrapping_div(b) as i64, a.wrapping_rem(b) as i64)
            }
            IntTy::I32 => {
                let (a, b) = (a as i32, b as i32);
                (a.wrapping_div(b) as i64, a.wrapping_rem(b) as i64)
            }
            IntTy::I64 => (a.wrapping_div(b), a.wrapping_rem(b)),
            _ => panic!("expected signed IntTy"),
        };
        assert_eq!(
            q,
            (exp_q as u64) & mask,
            "SDiv/{a} / {b} @ {}",
            ty.bit_width()
        );
        assert_eq!(
            r,
            (exp_r as u64) & mask,
            "SRem/{a} % {b} @ {}",
            ty.bit_width()
        );
    }

    fn copy_module(width: MemWidth, overlapping: bool) -> ModuleV2 {
        let mut helpers = ArithHelpers::new(0);
        assert_eq!(helpers.copy(width, overlapping), 0);
        assert_eq!(helpers.copy(width, overlapping), 0);
        assert_eq!(helpers.copy(width, !overlapping), 1);
        let (functions, _, param_types, ret_types) = helpers.finish();
        assert_eq!(param_types, vec![vec![IntTy::U32; 3]; 2]);
        assert_eq!(ret_types, vec![IntTy::U32; 2]);
        let module = ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: MINI_IR_V2_FEATURE_TRAP,
            mem_size: 64,
            entry_func: 0,
            functions,
        };
        assert!(validate_v2_module(&module));
        module
    }

    #[test]
    fn copy_moves_chunks_and_repeats_through_an_overlap() {
        let init: Vec<u8> = (0..64).map(|i| i as u8 ^ 0xA5).collect();
        for width in [MemWidth::Byte, MemWidth::Half, MemWidth::Word] {
            let module = copy_module(width, false);
            let bytes = width.bytes() as usize;
            // Up to what leaves the two ranges of the first copy apart.
            for count in [0usize, 1, 3, 4, 5, 8, 11]
                .into_iter()
                .filter(|c| c * bytes <= 24)
            {
                let run = |dst: usize, src: usize| {
                    let args = [dst as u64, src as u64, count as u64];
                    let outcome = eval_v2_module(&module, 0, &args, &init, FUEL).expect("copy");
                    assert_eq!(outcome.value, 0);
                    outcome.mem
                };
                let mut moved = init.clone();
                moved.copy_within(8..8 + count * bytes, 32);
                assert_eq!(run(32, 8), moved, "{width:?} x {count}");

                let mut filled = init.clone();
                for i in 0..count * bytes {
                    filled[8 + bytes + i] = filled[8 + i];
                }
                assert_eq!(run(8 + bytes, 8), filled, "{width:?} x {count} overlapping");
            }
        }
    }

    #[test]
    fn overlapping_copy_matches_copy_within_in_both_directions() {
        let init: Vec<u8> = (0..64).map(|i| (i as u8).wrapping_mul(37)).collect();
        for width in [MemWidth::Byte, MemWidth::Half, MemWidth::Word] {
            let module = copy_module(width, true);
            let bytes = width.bytes() as usize;
            for count in [0usize, 1, 2, 6] {
                for (dst, src) in [(8, 8), (8, 8 + bytes), (8 + bytes, 8), (8, 36), (36, 8)] {
                    let args = [dst as u64, src as u64, count as u64];
                    let outcome = eval_v2_module(&module, 0, &args, &init, FUEL).expect("copy");
                    let mut expected = init.clone();
                    expected.copy_within(src..src + count * bytes, dst);
                    assert_eq!(outcome.mem, expected, "{width:?} x {count}: {src} -> {dst}");
                }
            }
        }
    }

    #[test]
    fn mul_overflow_matches_the_wide_product() {
        let mut helpers = ArithHelpers::new(0);
        let idx = helpers.get_or_insert(ArithKind::MulOverflow, 32);
        let (functions, _, param_types, ret_types) = helpers.finish();
        assert_eq!(param_types, vec![vec![IntTy::U32, IntTy::U32]]);
        assert_eq!(ret_types, vec![IntTy::U64]);
        let module = ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: 0,
            mem_size: 0,
            entry_func: idx,
            functions,
        };
        assert!(validate_v2_module(&module));
        let edges = [
            0u32,
            1,
            2,
            3,
            0xFFFF,
            0x1_0000,
            0x1_0001,
            0x7FFF_FFFF,
            0x8000_0000,
        ];
        let top = [0x8000_0001u32, 0xAAAA_AAAB, 0xFFFF_FFFE, 0xFFFF_FFFF];
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Operands of every length, so that products on both sides of 32 bits come up.
            (state >> 32) as u32 >> (state % 32)
        };
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for a in edges.into_iter().chain(top) {
            pairs.extend(edges.into_iter().chain(top).map(|b| (a, b)));
        }
        pairs.extend((0..20_000).map(|_| (random(), random())));
        // The quotients around `2^32`, where the product just fits or just does not.
        for a in (0..2000).map(|_| random().max(1)) {
            let b = ((1u64 << 32) / u64::from(a)) as u32;
            pairs.extend([(a, b.wrapping_sub(1)), (a, b), (a, b.wrapping_add(1))]);
        }
        let mut overflows = 0;
        for (a, b) in pairs {
            let args = vec![u64::from(a), u64::from(b)];
            let got = eval_v2_module(&module, idx, &args, &[], FUEL)
                .unwrap()
                .value;
            let (product, overflowed) = a.overflowing_mul(b);
            let expected = u64::from(product) | u64::from(overflowed) << 32;
            assert_eq!(got, expected, "{a} * {b}");
            overflows += u32::from(overflowed);
        }
        assert!(overflows > 5000, "only {overflows} products that overflow");
    }

    #[test]
    fn division_by_zero_traps_at_every_width() {
        for ty in [IntTy::U8, IntTy::U16, IntTy::U32, IntTy::U64] {
            for kind in [ArithKind::UDiv, ArithKind::URem] {
                let (module, idx) = helper_module(kind, ty);
                for lhs in [0, 1, ty.mask()] {
                    assert_eq!(
                        eval_v2_module(&module, idx, &[lhs, 0], &[], FUEL).map(|o| o.value),
                        Err(EvalErrorV2::Trapped),
                    );
                }
            }
        }
    }

    /// The loops end at the highest set bit of the smaller factor, and at the quotient's.
    #[test]
    fn small_operands_take_few_steps() {
        let (mul, idx) = helper_module(ArithKind::Mul, IntTy::U32);
        let run = |m: &ModuleV2, args: [u64; 2], fuel| {
            eval_v2_module(m, idx, &args, &[], fuel).map(|o| o.value)
        };
        assert_eq!(run(&mul, [0xDEAD_BEEF, 3], 8), Ok(0x9C09_3CCD));
        assert_eq!(run(&mul, [3, 0xDEAD_BEEF], 8), Ok(0x9C09_3CCD));
        let (div, idx) = helper_module(ArithKind::UDiv, IntTy::U64);
        let run = |m: &ModuleV2, args: [u64; 2], fuel| {
            eval_v2_module(m, idx, &args, &[], fuel).map(|o| o.value)
        };
        assert_eq!(run(&div, [100, 7], 24), Ok(14));
        assert_eq!(run(&div, [u64::MAX, u64::MAX], 8), Ok(1));
    }

    #[test]
    fn helper_calls_are_cached_per_kind_and_width() {
        let mut helpers = ArithHelpers::new(7);
        let mul_u32 = helpers.get_or_insert(ArithKind::Mul, 32);
        let div_u32 = helpers.get_or_insert(ArithKind::UDiv, 32);
        let rem_u32 = helpers.get_or_insert(ArithKind::URem, 32);
        assert_eq!(mul_u32, 7);
        assert_eq!(div_u32, 8);
        assert_eq!(rem_u32, 9);
        assert_eq!(helpers.get_or_insert(ArithKind::Mul, 32), mul_u32);
        assert_eq!(helpers.get_or_insert(ArithKind::UDiv, 32), div_u32);
        assert_eq!(helpers.get_or_insert(ArithKind::URem, 64), 10);
        assert_eq!(helpers.get_or_insert(ArithKind::URem, 32), rem_u32);
    }

    #[test]
    fn mul_matches_native_for_reference_edges() {
        assert_eq!(eval(ArithKind::Mul, IntTy::U8, 200, 100), 32);
        assert_eq!(eval(ArithKind::Mul, IntTy::U16, 65535, 65535), 1);
        assert_eq!(
            eval(ArithKind::Mul, IntTy::U32, u32::MAX as u64, u32::MAX as u64),
            1
        );
        assert_eq!(eval(ArithKind::Mul, IntTy::U64, u64::MAX, u64::MAX), 1);
        assert_eq!(eval(ArithKind::Mul, IntTy::U32, 0, 12345), 0);
        assert_eq!(eval(ArithKind::Mul, IntTy::U32, 12345, 0), 0);
        assert_eq!(
            eval(ArithKind::Mul, IntTy::U32, 1, 0xDEAD_BEEF),
            0xDEAD_BEEF
        );
    }

    #[test]
    fn div_rem_match_native_for_reference_edges() {
        assert_eq!(eval(ArithKind::UDiv, IntTy::U8, 255, 8), 31);
        assert_eq!(eval(ArithKind::URem, IntTy::U8, 255, 8), 7);
        assert_eq!(
            eval(ArithKind::UDiv, IntTy::U32, 0xffff_ffff, 3),
            0x5555_5555
        );
        assert_eq!(
            eval(ArithKind::UDiv, IntTy::U64, u64::MAX, 1 << 32),
            0xffff_ffff
        );
        assert_eq!(
            eval(ArithKind::URem, IntTy::U64, u64::MAX, 1 << 32),
            0xffff_ffff
        );
        assert_eq!(eval(ArithKind::UDiv, IntTy::U64, u64::MAX, 1), u64::MAX);
        assert_eq!(eval(ArithKind::URem, IntTy::U64, u64::MAX, 1), 0);
        assert_eq!(eval(ArithKind::UDiv, IntTy::U8, 0, 7), 0);
        assert_eq!(eval(ArithKind::URem, IntTy::U8, 0, 7), 0);
    }

    #[test]
    fn mul_exhaustive_u8_and_signed_edges() {
        let (mul_u8, idx) = helper_module(ArithKind::Mul, IntTy::U8);
        for a in 0..=255u64 {
            for b in 0..=255u64 {
                check_mul_in(&mul_u8, idx, IntTy::U8, a, b);
            }
        }
        let edges_i8 = [-128i8, -127, -64, -7, -1, 0, 1, 7, 64, 126, 127];
        for &a in &edges_i8 {
            for &b in &edges_i8 {
                check_mul_in(
                    &mul_u8,
                    idx,
                    IntTy::I8,
                    (a as u64) & 0xFF,
                    (b as u64) & 0xFF,
                );
            }
        }
        let (mul_u16, idx16) = helper_module(ArithKind::Mul, IntTy::U16);
        let edges_i16 = [
            i16::MIN,
            i16::MIN + 1,
            -257,
            -128,
            -1,
            0,
            1,
            127,
            257,
            i16::MAX - 1,
            i16::MAX,
        ];
        for &a in &edges_i16 {
            for &b in &edges_i16 {
                check_mul_in(
                    &mul_u16,
                    idx16,
                    IntTy::I16,
                    (a as u64) & 0xFFFF,
                    (b as u64) & 0xFFFF,
                );
            }
        }
    }

    #[test]
    fn div_rem_exhaustive_u8_and_i8() {
        let (udiv_u8, idx) = helper_module(ArithKind::UDiv, IntTy::U8);
        let (urem_u8, _) = helper_module(ArithKind::URem, IntTy::U8);
        for b in 1..=255u64 {
            for a in 0..=255u64 {
                check_div_rem_in(&udiv_u8, &urem_u8, idx, IntTy::U8, a, b);
            }
        }
        let (sdiv_i8, sidx) = signed_div_rem_module(IntTy::I8, false);
        let (srem_i8, _) = signed_div_rem_module(IntTy::I8, true);
        for b in -128..=127i64 {
            if b == 0 {
                continue;
            }
            for a in -128..=127i64 {
                check_sdiv_srem_in(&sdiv_i8, &srem_i8, sidx, IntTy::I8, a, b);
            }
        }
    }

    #[test]
    fn mul_div_rem_match_native_at_all_widths() {
        let edges_u16 = [0u64, 1, 2, 3, 255, 256, 257, 32767, 32768, 65534, 65535];
        let edges_i16 = [
            i16::MIN as i64,
            i16::MIN as i64 + 1,
            -257,
            -256,
            -128,
            -7,
            -1,
            0,
            1,
            7,
            127,
            256,
            257,
            i16::MAX as i64 - 1,
            i16::MAX as i64,
        ];
        let edges_u32 = [
            0u64,
            1,
            3,
            7,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
        ];
        let edges_i32 = [
            i32::MIN as i64,
            i32::MIN as i64 + 1,
            -100_003,
            -7,
            -1,
            0,
            1,
            7,
            100_003,
            i32::MAX as i64 - 1,
            i32::MAX as i64,
        ];
        let edges_u64 = [
            0u64,
            1,
            2,
            3,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFF,
            u64::MAX,
            u64::MAX - 1,
        ];
        let edges_i64 = [
            i64::MIN,
            i64::MIN + 1,
            -1_000_000_007,
            -7,
            -1,
            0,
            1,
            7,
            1_000_000_007,
            i64::MAX - 1,
            i64::MAX,
        ];

        let (mul_u16, idx) = helper_module(ArithKind::Mul, IntTy::U16);
        let (udiv_u16, _) = helper_module(ArithKind::UDiv, IntTy::U16);
        let (urem_u16, _) = helper_module(ArithKind::URem, IntTy::U16);
        for &a in &edges_u16 {
            for &b in &edges_u16 {
                check_mul_in(&mul_u16, idx, IntTy::U16, a, b);
                if b != 0 {
                    check_div_rem_in(&udiv_u16, &urem_u16, idx, IntTy::U16, a, b);
                }
            }
        }
        let (sdiv_i16, sidx) = signed_div_rem_module(IntTy::I16, false);
        let (srem_i16, _) = signed_div_rem_module(IntTy::I16, true);
        for &a in &edges_i16 {
            for &b in &edges_i16 {
                if b != 0 {
                    check_sdiv_srem_in(&sdiv_i16, &srem_i16, sidx, IntTy::I16, a, b);
                }
            }
        }

        let (mul_u32, _) = helper_module(ArithKind::Mul, IntTy::U32);
        let (udiv_u32, _) = helper_module(ArithKind::UDiv, IntTy::U32);
        let (urem_u32, _) = helper_module(ArithKind::URem, IntTy::U32);
        for &a in &edges_u32 {
            for &b in &edges_u32 {
                check_mul_in(&mul_u32, idx, IntTy::U32, a, b);
                if b != 0 {
                    check_div_rem_in(&udiv_u32, &urem_u32, idx, IntTy::U32, a, b);
                }
            }
        }
        let (sdiv_i32, _) = signed_div_rem_module(IntTy::I32, false);
        let (srem_i32, _) = signed_div_rem_module(IntTy::I32, true);
        for &a in &edges_i32 {
            for &b in &edges_i32 {
                if b != 0 {
                    check_sdiv_srem_in(&sdiv_i32, &srem_i32, sidx, IntTy::I32, a, b);
                }
            }
        }

        let (mul_u64, _) = helper_module(ArithKind::Mul, IntTy::U64);
        let (udiv_u64, _) = helper_module(ArithKind::UDiv, IntTy::U64);
        let (urem_u64, _) = helper_module(ArithKind::URem, IntTy::U64);
        for &a in &edges_u64 {
            for &b in &edges_u64 {
                check_mul_in(&mul_u64, idx, IntTy::U64, a, b);
                if b != 0 {
                    check_div_rem_in(&udiv_u64, &urem_u64, idx, IntTy::U64, a, b);
                }
            }
        }
        let (sdiv_i64, _) = signed_div_rem_module(IntTy::I64, false);
        let (srem_i64, _) = signed_div_rem_module(IntTy::I64, true);
        for &a in &edges_i64 {
            for &b in &edges_i64 {
                if b != 0 {
                    check_sdiv_srem_in(&sdiv_i64, &srem_i64, sidx, IntTy::I64, a, b);
                }
            }
        }

        // A deterministic sweep across a wide 64-bit range, including divisors that
        // exercise every partial-remainder top-bit case.
        let mut x: u64 = 0x0123_4567_89AB_CDEF;
        for _ in 0..64 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let y = x.rotate_left(17) ^ 0xDEAD_BEEF_CAFE_F00D;
            check_mul_in(&mul_u64, idx, IntTy::U64, x, y);
            if y != 0 {
                check_div_rem_in(&udiv_u64, &urem_u64, idx, IntTy::U64, x, y);
                check_sdiv_srem_in(&sdiv_i64, &srem_i64, sidx, IntTy::I64, x as i64, y as i64);
            }
        }
    }
}
