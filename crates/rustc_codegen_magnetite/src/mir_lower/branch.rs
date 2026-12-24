//! Branches on the value a comparison tests.
//!
//! A branch goes one way when its condition is zero and the other way when it is not. A
//! condition that compares a value with zero is that value, then, and one that compares
//! two values for equality is their exclusive or, which is zero exactly when they are
//! equal. Either saves the instruction that turned the difference into a zero or a one.

use magnetite_ir_v2::{BinOpV2, BlockV2, FunctionV2, InstrV2, TermV2};

/// The instruction of `block` that defines `value`.
fn defining(block: &BlockV2, value: u32) -> Option<usize> {
    let defines = |instr: &InstrV2| match instr {
        InstrV2::Const { dst, .. }
        | InstrV2::Copy { dst, .. }
        | InstrV2::Cast { dst, .. }
        | InstrV2::Load { dst, .. }
        | InstrV2::Binary { dst, .. }
        | InstrV2::Call { dst, .. } => *dst == value,
        InstrV2::Store { .. } => false,
    };
    block.instrs.iter().position(defines)
}

/// The constant `value` is, if an instruction of `block` says so.
fn constant(block: &BlockV2, value: u32) -> Option<u64> {
    match block.instrs[defining(block, value)?] {
        InstrV2::Const { val, .. } => Some(val),
        _ => None,
    }
}

/// Whether `value` is zero or one: the result of a comparison, or a lowest bit.
fn is_flag(block: &BlockV2, value: u32) -> bool {
    match defining(block, value).map(|at| &block.instrs[at]) {
        Some(InstrV2::Binary { op, lhs, rhs, .. }) => {
            let one = |v: &u32| constant(block, *v) == Some(1);
            op.is_comparison() || (*op == BinOpV2::And && (one(lhs) || one(rhs)))
        }
        _ => false,
    }
}

/// How often `block` reads `value`.
fn reads(block: &BlockV2, value: u32) -> usize {
    let in_instr = |instr: &InstrV2| match instr {
        InstrV2::Const { .. } => 0,
        InstrV2::Copy { src, .. } | InstrV2::Cast { src, .. } | InstrV2::Load { addr: src, .. } => {
            usize::from(*src == value)
        }
        InstrV2::Binary { lhs, rhs, .. } => usize::from(*lhs == value) + usize::from(*rhs == value),
        InstrV2::Store { addr, val, .. } => {
            usize::from(*addr == value) + usize::from(*val == value)
        }
        InstrV2::Call { args, .. } => args.iter().filter(|a| **a == value).count(),
    };
    let at_end = match &block.term {
        TermV2::Jump { args, .. } => args.iter().filter(|a| **a == value).count(),
        TermV2::BrIf {
            cond,
            then_args,
            else_args,
            ..
        } => {
            let args = then_args.iter().chain(else_args);
            usize::from(*cond == value) + args.filter(|a| **a == value).count()
        }
        TermV2::Return { val } => usize::from(*val == value),
        TermV2::Trap => 0,
    };
    block.instrs.iter().map(in_instr).sum::<usize>() + at_end
}

/// Makes each branch of `f` test the value its condition was worked out from, where that
/// takes fewer instructions. Returns whether any branch changed.
pub(super) fn test_values(f: &mut FunctionV2) -> bool {
    let mut changed = false;
    for block in &mut f.blocks {
        // Each step leaves the branch going where it went.
        loop {
            let TermV2::BrIf { cond, .. } = block.term else {
                break;
            };
            let Some(at) = defining(block, cond) else {
                break;
            };
            let InstrV2::Binary {
                dst,
                op,
                op_ty,
                lhs,
                rhs,
            } = block.instrs[at]
            else {
                break;
            };
            let zero = |v: u32| constant(block, v) == Some(0);
            // The value to test, and whether the branch goes the other way on it.
            let (tested, other_way) = match op {
                BinOpV2::Eq | BinOpV2::Ne if zero(rhs) => (lhs, op == BinOpV2::Eq),
                BinOpV2::Eq | BinOpV2::Ne if zero(lhs) => (rhs, op == BinOpV2::Eq),
                BinOpV2::Eq | BinOpV2::Ne if reads(block, cond) == 1 => {
                    block.instrs[at] = InstrV2::Binary {
                        dst,
                        op: BinOpV2::Xor,
                        op_ty,
                        lhs,
                        rhs,
                    };
                    f.value_types[dst as usize] = op_ty;
                    (dst, op == BinOpV2::Eq)
                }
                // Nothing is below zero: what is above it is what is not it.
                BinOpV2::GtU if zero(rhs) => (lhs, false),
                BinOpV2::LtU if zero(lhs) => (rhs, false),
                BinOpV2::LeU if zero(rhs) => (lhs, true),
                BinOpV2::GeU if zero(lhs) => (rhs, true),
                // The other value of a flag.
                BinOpV2::Xor if is_flag(block, lhs) && constant(block, rhs) == Some(1) => {
                    (lhs, true)
                }
                _ => break,
            };
            let TermV2::BrIf {
                cond,
                then_target,
                then_args,
                else_target,
                else_args,
            } = &mut block.term
            else {
                break;
            };
            *cond = tested;
            if other_way {
                std::mem::swap(then_target, else_target);
                std::mem::swap(then_args, else_args);
            }
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, IntTy, ModuleV2, MINI_IR_V2_VERSION,
    };

    const U32: IntTy = IntTy::U32;

    /// `(a, b) -> then 1, else 2`, on a condition `build` writes from the values 0 and 1.
    fn branching(build: impl Fn(&mut Vec<InstrV2>, &mut Vec<IntTy>) -> u32) -> ModuleV2 {
        let mut types = vec![U32, U32];
        let mut instrs = Vec::new();
        let cond = build(&mut instrs, &mut types);
        let entry = BlockV2 {
            params: vec![0, 1],
            instrs,
            term: TermV2::BrIf {
                cond,
                then_target: 1,
                then_args: vec![],
                else_target: 2,
                else_args: vec![],
            },
        };
        let mut result = |val: u64| {
            types.push(U32);
            let dst = types.len() as u32 - 1;
            BlockV2 {
                params: vec![],
                instrs: vec![InstrV2::Const { dst, ty: U32, val }],
                term: TermV2::Return { val: dst },
            }
        };
        let blocks = vec![entry, result(1), result(2)];
        let f = FunctionV2 {
            name: b"f".to_vec(),
            value_types: types,
            param_count: 2,
            ret_ty: U32,
            blocks,
        };
        ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: 0,
            mem_size: 0,
            entry_func: 0,
            functions: vec![f],
        }
    }

    fn push(instrs: &mut Vec<InstrV2>, types: &mut Vec<IntTy>, ty: IntTy) -> u32 {
        let _ = instrs;
        types.push(ty);
        types.len() as u32 - 1
    }

    fn binary(
        (instrs, types): (&mut Vec<InstrV2>, &mut Vec<IntTy>),
        op: BinOpV2,
        op_ty: IntTy,
        lhs: u32,
        rhs: u32,
    ) -> u32 {
        let dst = push(instrs, types, op.result_ty(op_ty));
        instrs.push(InstrV2::Binary {
            dst,
            op,
            op_ty,
            lhs,
            rhs,
        });
        dst
    }

    fn constant_of(instrs: &mut Vec<InstrV2>, types: &mut Vec<IntTy>, val: u64) -> u32 {
        let dst = push(instrs, types, U32);
        instrs.push(InstrV2::Const { dst, ty: U32, val });
        dst
    }

    /// Checks that the branch of `before` goes the same way afterwards for a grid of
    /// arguments, and returns the instructions its first block is left with.
    fn tested(before: &ModuleV2) -> usize {
        assert!(validate_v2_module(before));
        let mut after = before.clone();
        test_values(&mut after.functions[0]);
        super::super::prune::drop_unread(&mut after.functions[0]);
        assert!(validate_v2_module(&after));
        let values = [0u32, 1, 2, 5, 0x8000_0000, u32::MAX];
        for a in values {
            for b in values {
                let run = |m: &ModuleV2| {
                    let args = [u64::from(a), u64::from(b)];
                    eval_v2_module(m, 0, &args, &[], 100)
                        .expect("returns")
                        .value
                };
                assert_eq!(run(&after), run(before), "({a}, {b})");
            }
        }
        after.functions[0].blocks[0].instrs.len()
    }

    #[test]
    fn a_comparison_with_zero_is_the_value() {
        for op in [BinOpV2::Eq, BinOpV2::Ne] {
            let before = branching(|instrs, types| {
                let zero = constant_of(instrs, types, 0);
                binary((instrs, types), op, U32, 0, zero)
            });
            assert_eq!(tested(&before), 0);
            let before = branching(|instrs, types| {
                let zero = constant_of(instrs, types, 0);
                binary((instrs, types), op, U32, zero, 1)
            });
            assert_eq!(tested(&before), 0);
        }
    }

    #[test]
    fn an_unsigned_comparison_with_zero_is_the_value() {
        for op in [BinOpV2::GtU, BinOpV2::LeU] {
            let before = branching(|instrs, types| {
                let zero = constant_of(instrs, types, 0);
                binary((instrs, types), op, U32, 0, zero)
            });
            assert_eq!(tested(&before), 0);
        }
        for op in [BinOpV2::LtU, BinOpV2::GeU] {
            let before = branching(|instrs, types| {
                let zero = constant_of(instrs, types, 0);
                binary((instrs, types), op, U32, zero, 1)
            });
            assert_eq!(tested(&before), 0);
        }
        // Zero on the other side settles nothing about the value.
        for op in [BinOpV2::LtU, BinOpV2::GeU] {
            let before = branching(|instrs, types| {
                let zero = constant_of(instrs, types, 0);
                binary((instrs, types), op, U32, 0, zero)
            });
            assert_eq!(tested(&before), 2);
        }
    }

    #[test]
    fn a_comparison_of_two_values_is_their_exclusive_or() {
        for op in [BinOpV2::Eq, BinOpV2::Ne] {
            let before = branching(|instrs, types| binary((instrs, types), op, U32, 0, 1));
            assert_eq!(tested(&before), 1);
        }
    }

    #[test]
    fn a_flag_compared_or_flipped_is_the_flag() {
        // `(a & 1) == 1`, `(a < b) != 1`, `(a < b) ^ 1`, `((a & 1) == 0) == 0`.
        let bit = |instrs: &mut Vec<InstrV2>, types: &mut Vec<IntTy>| {
            let one = constant_of(instrs, types, 1);
            (binary((instrs, types), BinOpV2::And, U32, 0, one), one)
        };
        let before = branching(|instrs, types| {
            let (bit, one) = bit(instrs, types);
            binary((instrs, types), BinOpV2::Eq, U32, bit, one)
        });
        assert_eq!(tested(&before), 2);
        for op in [BinOpV2::Ne, BinOpV2::Xor] {
            let before = branching(|instrs, types| {
                let less = binary((instrs, types), BinOpV2::LtU, U32, 0, 1);
                let one = constant_of(instrs, types, 1);
                binary((instrs, types), op, U32, less, one)
            });
            assert_eq!(tested(&before), 1);
        }
        let before = branching(|instrs, types| {
            let (bit, _) = bit(instrs, types);
            let zero = constant_of(instrs, types, 0);
            let clear = binary((instrs, types), BinOpV2::Eq, U32, bit, zero);
            binary((instrs, types), BinOpV2::Eq, U32, clear, zero)
        });
        assert_eq!(tested(&before), 2);
    }

    #[test]
    fn a_condition_read_elsewhere_stays() {
        // The comparison is also what the function hands on.
        let mut before = branching(|instrs, types| binary((instrs, types), BinOpV2::Eq, U32, 0, 1));
        let f = &mut before.functions[0];
        let TermV2::BrIf {
            cond, then_args, ..
        } = &mut f.blocks[0].term
        else {
            panic!("the first block branches");
        };
        then_args.push(*cond);
        f.value_types.push(U32);
        let param = f.value_types.len() as u32 - 1;
        f.blocks[1].params.push(param);
        f.blocks[1].term = TermV2::Return { val: param };
        assert_eq!(tested(&before), 1);
        let mut after = before.clone();
        test_values(&mut after.functions[0]);
        assert_eq!(after, before);
    }
}
