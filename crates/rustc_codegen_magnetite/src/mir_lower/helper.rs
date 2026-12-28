//! Calls of the arithmetic helpers that a constant settles.
//!
//! The lowering multiplies and divides by a constant it can see with shifts, additions
//! and subtractions, and calls a helper that runs a step per bit otherwise. A constant
//! that shows only once a body has replaced its call, a loop is written out or a slot of
//! the frame is kept in a value reaches the helper as an argument. `known` finds such an
//! argument, and the call is then written here as the lowering would have written it.

use magnetite_ir_v2::{BinOpV2, CastOp, InstrV2, IntTy};

use crate::arith_helpers::ArithKind;
use crate::const_arith::{self, MulStep, Op};

/// A helper: what it works out, on values of which type.
pub(super) type Helper = (ArithKind, IntTy);

/// Instructions under construction among the values of a function.
struct Writer<'a> {
    types: &'a mut Vec<IntTy>,
    instrs: Vec<InstrV2>,
}

impl Writer<'_> {
    fn value(&mut self, ty: IntTy) -> u32 {
        self.types.push(ty);
        self.types.len() as u32 - 1
    }

    fn constant(&mut self, ty: IntTy, val: u64) -> u32 {
        let dst = self.value(ty);
        self.instrs.push(InstrV2::Const { dst, ty, val });
        dst
    }

    fn binary(&mut self, op: BinOpV2, op_ty: IntTy, lhs: u32, rhs: u32) -> u32 {
        let dst = self.value(op.result_ty(op_ty));
        self.instrs.push(InstrV2::Binary {
            dst,
            op,
            op_ty,
            lhs,
            rhs,
        });
        dst
    }

    fn shifted(&mut self, op: BinOpV2, ty: IntTy, val: u32, by: u32) -> u32 {
        if by == 0 {
            return val;
        }
        if by >= ty.bit_width() {
            return self.constant(ty, 0);
        }
        let by = self.constant(ty, u64::from(by));
        self.binary(op, ty, val, by)
    }

    /// `src` of the unsigned type `from` as the unsigned type `to`.
    fn cast(&mut self, src: u32, from: IntTy, to: IntTy) -> u32 {
        if from == to {
            return src;
        }
        let op = if from.bit_width() < to.bit_width() {
            CastOp::ZExt
        } else {
            CastOp::Trunc
        };
        let dst = self.value(to);
        self.instrs.push(InstrV2::Cast {
            dst,
            op,
            src_ty: from,
            dst_ty: to,
            src,
        });
        dst
    }

    /// `val * factor`, unless the helper is the shorter code.
    fn product(&mut self, ty: IntTy, val: u32, factor: u64) -> Option<u32> {
        let factor = factor & ty.mask();
        if factor == 0 {
            return Some(self.constant(ty, 0));
        }
        let steps = const_arith::mul_chain(factor, ty.bit_width());
        if ty.is_64() && const_arith::mul_cost(&steps) > super::MAX_WIDE_MUL_STEPS {
            return None;
        }
        let mut product = val;
        for step in steps {
            product = match step {
                MulStep::Shl(k) => self.shifted(BinOpV2::Shl, ty, product, k),
                MulStep::AddX => self.binary(BinOpV2::Add, ty, product, val),
                MulStep::SubX => self.binary(BinOpV2::Sub, ty, product, val),
                MulStep::AddShl(k) => {
                    let shifted = self.shifted(BinOpV2::Shl, ty, product, k);
                    self.binary(BinOpV2::Add, ty, product, shifted)
                }
                MulStep::ShlSub(k) => {
                    let shifted = self.shifted(BinOpV2::Shl, ty, product, k);
                    self.binary(BinOpV2::Sub, ty, shifted, product)
                }
                MulStep::XSub => self.binary(BinOpV2::Sub, ty, val, product),
                MulStep::Neg => {
                    let zero = self.constant(ty, 0);
                    self.binary(BinOpV2::Sub, ty, zero, product)
                }
            };
        }
        Some(product)
    }

    /// `val / divisor`, or what the division leaves, where `const_arith` can.
    fn quotient(&mut self, ty: IntTy, val: u32, divisor: u64, remainder: bool) -> Option<u32> {
        let divisor = divisor & ty.mask();
        if ty.is_64() || divisor == 0 {
            return None;
        }
        if divisor.is_power_of_two() {
            return Some(if remainder {
                let low = self.constant(ty, divisor - 1);
                self.binary(BinOpV2::And, ty, val, low)
            } else {
                self.shifted(BinOpV2::ShrU, ty, val, divisor.trailing_zeros())
            });
        }
        let program = const_arith::div_program(divisor as u32, ty.bit_width(), remainder)?;
        let word = IntTy::U32;
        let mut values = vec![self.cast(val, ty, word)];
        for op in &program.ops {
            let value = match *op {
                Op::Add(a, b) => self.binary(BinOpV2::Add, word, values[a], values[b]),
                Op::Sub(a, b) => self.binary(BinOpV2::Sub, word, values[a], values[b]),
                Op::And(a, b) => self.binary(BinOpV2::And, word, values[a], values[b]),
                Op::GeU(a, b) => self.binary(BinOpV2::GeU, word, values[a], values[b]),
                Op::Const(c) => self.constant(word, u64::from(c)),
                Op::Shl(a, k) => self.shifted(BinOpV2::Shl, word, values[a], k),
                Op::Shr(a, k) => self.shifted(BinOpV2::ShrU, word, values[a], k),
            };
            values.push(value);
        }
        Some(self.cast(values[program.result], word, ty))
    }
}

/// The instructions that give `dst` what a call of `helper` with `args` returns, where
/// the constant `consts` has for one of them makes the call needless. Their new values
/// join `types`.
pub(super) fn in_place(
    types: &mut Vec<IntTy>,
    helper: Helper,
    dst: u32,
    args: &[u32],
    consts: &[Option<u64>],
) -> Option<Vec<InstrV2>> {
    let (kind, ty) = helper;
    let (&[lhs, rhs], &[left, right]) = (args, consts) else {
        return None;
    };
    let before = types.len();
    let mut writer = Writer {
        types,
        instrs: Vec::new(),
    };
    let result = match (kind, left, right) {
        (ArithKind::Mul, _, Some(factor)) => writer.product(ty, lhs, factor),
        (ArithKind::Mul, Some(factor), None) => writer.product(ty, rhs, factor),
        (ArithKind::UDiv, _, Some(divisor)) => writer.quotient(ty, lhs, divisor, false),
        (ArithKind::URem, _, Some(divisor)) => writer.quotient(ty, lhs, divisor, true),
        _ => None,
    };
    let Some(result) = result else {
        writer.types.truncate(before);
        return None;
    };
    writer.instrs.push(InstrV2::Copy { dst, src: result });
    Some(writer.instrs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arith_helpers::ArithHelpers;
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, BlockV2, FunctionV2, ModuleV2, TermV2,
        MINI_IR_V2_FEATURE_TRAP, MINI_IR_V2_VERSION,
    };

    /// A module whose first function calls the `kind` helper of `ty` on its argument and
    /// `constant`, the constant first if `swapped`; and the same with the call in place.
    fn modules(helper: Helper, constant: u64, swapped: bool) -> Option<[ModuleV2; 2]> {
        let (kind, ty) = helper;
        let mut helpers = ArithHelpers::new(1);
        let callee = helpers.get_or_insert(kind, ty.bit_width());
        let (functions, ..) = helpers.finish();
        let (arg, k, dst) = (0, 1, 2);
        let args = if swapped { vec![k, arg] } else { vec![arg, k] };
        let konst = InstrV2::Const {
            dst: k,
            ty,
            val: constant,
        };
        let caller = |types: Vec<IntTy>, instrs: Vec<InstrV2>| FunctionV2 {
            name: b"f".to_vec(),
            param_count: 1,
            value_types: types,
            ret_ty: ty,
            blocks: vec![BlockV2 {
                params: vec![arg],
                instrs,
                term: TermV2::Return { val: dst },
            }],
        };
        let traps = |f: &FunctionV2| f.blocks.iter().any(|b| b.term == TermV2::Trap);
        let flags = match functions.iter().any(traps) {
            true => MINI_IR_V2_FEATURE_TRAP,
            false => 0,
        };
        let module = |f: FunctionV2| ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: flags,
            mem_size: 0,
            entry_func: 0,
            functions: [vec![f], functions.clone()].concat(),
        };
        let call = InstrV2::Call {
            dst,
            callee,
            args: args.clone(),
        };
        let mut types = vec![ty; 3];
        let consts: Vec<Option<u64>> = args.iter().map(|a| (*a == k).then_some(constant)).collect();
        let instrs = in_place(&mut types, helper, dst, &args, &consts)?;
        let called = module(caller(vec![ty; 3], vec![konst.clone(), call]));
        let placed = module(caller(types, [vec![konst], instrs].concat()));
        assert!(validate_v2_module(&called), "{helper:?} {constant}");
        assert!(
            validate_v2_module(&placed),
            "{helper:?} {constant} in place"
        );
        Some([called, placed])
    }

    fn telling(ty: IntTy) -> Vec<u64> {
        let mut values = vec![0, 1, 2, 3, 5, 7, 9, 10, 100, 255, 256, 1000, 0x7FFF, 0xFFFF];
        values.extend([0x1_0000, 0x1234_5678, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF]);
        values.extend([0x1_0000_0001, 0x1234_5678_9ABC_DEF0, u64::MAX]);
        values.iter().map(|v| v & ty.mask()).collect()
    }

    #[test]
    fn a_call_in_place_returns_what_the_helper_does() {
        let mut placed = 0;
        for ty in [IntTy::U8, IntTy::U16, IntTy::U32, IntTy::U64] {
            for kind in [ArithKind::Mul, ArithKind::UDiv, ArithKind::URem] {
                for constant in telling(ty) {
                    for swapped in [false, true] {
                        let Some([called, in_place]) = modules((kind, ty), constant, swapped)
                        else {
                            continue;
                        };
                        placed += 1;
                        for x in telling(ty) {
                            let run = |m: &ModuleV2| {
                                eval_v2_module(m, 0, &[x], &[], 1_000_000).map(|o| o.value)
                            };
                            let (want, got) = (run(&called), run(&in_place));
                            assert_eq!(got.ok(), want.ok(), "{kind:?} {ty:?} {x} {constant}");
                        }
                    }
                }
            }
        }
        assert!(placed > 200, "{placed}");
    }

    #[test]
    fn a_division_by_zero_or_of_a_constant_stays_a_call() {
        assert!(modules((ArithKind::UDiv, IntTy::U32), 0, false).is_none());
        assert!(modules((ArithKind::URem, IntTy::U32), 0, false).is_none());
        assert!(modules((ArithKind::UDiv, IntTy::U32), 7, true).is_none());
        assert!(modules((ArithKind::UDiv, IntTy::U64), 7, false).is_none());
        assert!(modules((ArithKind::MulOverflow, IntTy::U32), 7, false).is_none());
    }
}
