//! Values nothing reads.
//!
//! The passes before this one leave values behind: the address of a slot that is kept in
//! a value now, the copy that stands where a load was, a stack pointer handed from block
//! to block for a frame nothing is stored in. A block parameter nothing reads still costs
//! a move on every jump to the block, so the parameters go with the instructions.

use std::collections::HashMap;

use magnetite_ir_v2::{FunctionV2, InstrV2, TermV2};

/// The values `instr` reads.
fn read_by(instr: &mut InstrV2) -> Vec<&mut u32> {
    match instr {
        InstrV2::Const { .. } => Vec::new(),
        InstrV2::Copy { src, .. } | InstrV2::Cast { src, .. } | InstrV2::Load { addr: src, .. } => {
            vec![src]
        }
        InstrV2::Binary { lhs, rhs, .. } => vec![lhs, rhs],
        InstrV2::Store { addr, val, .. } => vec![addr, val],
        InstrV2::Call { args, .. } => args.iter_mut().collect(),
    }
}

/// The value `instr` defines, if dropping the instruction changes nothing else: a load
/// can fail and a call can do anything.
fn only_defines(instr: &InstrV2) -> Option<u32> {
    match instr {
        InstrV2::Const { dst, .. }
        | InstrV2::Copy { dst, .. }
        | InstrV2::Cast { dst, .. }
        | InstrV2::Binary { dst, .. } => Some(*dst),
        InstrV2::Load { .. } | InstrV2::Store { .. } | InstrV2::Call { .. } => None,
    }
}

/// The blocks `term` goes to, with the arguments it gives each.
fn edges(term: &mut TermV2) -> Vec<(u32, &mut Vec<u32>)> {
    match term {
        TermV2::Jump { target, args } => vec![(*target, args)],
        TermV2::BrIf {
            then_target,
            then_args,
            else_target,
            else_args,
            ..
        } => vec![(*then_target, then_args), (*else_target, else_args)],
        TermV2::Return { .. } | TermV2::Trap => Vec::new(),
    }
}

/// Reads the source of each copy in place of the copy.
fn read_through_copies(f: &mut FunctionV2) {
    for block in &mut f.blocks {
        let mut source: HashMap<u32, u32> = HashMap::new();
        let through = |source: &HashMap<u32, u32>, v: &mut u32| *v = *source.get(v).unwrap_or(v);
        for instr in &mut block.instrs {
            read_by(instr).into_iter().for_each(|v| through(&source, v));
            if let InstrV2::Copy { dst, src } = instr {
                source.insert(*dst, *src);
            }
        }
        match &mut block.term {
            TermV2::Return { val } => through(&source, val),
            TermV2::BrIf { cond, .. } => through(&source, cond),
            TermV2::Jump { .. } | TermV2::Trap => {}
        }
        for (_, args) in edges(&mut block.term) {
            args.iter_mut().for_each(|v| through(&source, v));
        }
    }
}

/// Drops the instructions and block parameters of `f` whose values nothing reads.
pub(super) fn drop_unread(f: &mut FunctionV2) {
    read_through_copies(f);
    let mut read = vec![false; f.value_types.len()];
    // The parameters of the function are its signature.
    f.blocks[0]
        .params
        .iter()
        .for_each(|p| read[*p as usize] = true);
    let params: Vec<Vec<u32>> = f.blocks.iter().map(|b| b.params.clone()).collect();
    loop {
        let mut changed = false;
        let mut mark = |read: &mut Vec<bool>, v: u32| {
            changed |= !std::mem::replace(&mut read[v as usize], true);
        };
        for block in f.blocks.iter_mut().rev() {
            match &block.term {
                TermV2::Return { val } => mark(&mut read, *val),
                TermV2::BrIf { cond, .. } => mark(&mut read, *cond),
                TermV2::Jump { .. } | TermV2::Trap => {}
            }
            for (target, args) in edges(&mut block.term) {
                for (param, arg) in params[target as usize].iter().zip(args.iter()) {
                    if read[*param as usize] {
                        mark(&mut read, *arg);
                    }
                }
            }
            for instr in block.instrs.iter_mut().rev() {
                if only_defines(instr).is_none_or(|dst| read[dst as usize]) {
                    read_by(instr).into_iter().for_each(|v| mark(&mut read, *v));
                }
            }
        }
        if !changed {
            break;
        }
    }
    let stays: Vec<Vec<bool>> = f
        .blocks
        .iter()
        .map(|b| b.params.iter().map(|p| read[*p as usize]).collect())
        .collect();
    for block in &mut f.blocks {
        block
            .instrs
            .retain(|i| only_defines(i).is_none_or(|dst| read[dst as usize]));
        block.params.retain(|p| read[*p as usize]);
        for (target, args) in edges(&mut block.term) {
            let mut stay = stays[target as usize].iter();
            args.retain(|_| *stay.next().unwrap());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetite_ir_v2::{BinOpV2, BlockV2, IntTy};

    #[test]
    fn a_parameter_only_handed_on_goes_with_what_fed_it() {
        // Block 1 takes a counter and a value it only hands back to itself.
        let binary = |dst, op, lhs, rhs| InstrV2::Binary {
            dst,
            op,
            op_ty: IntTy::U32,
            lhs,
            rhs,
        };
        let entry = BlockV2 {
            params: vec![0],
            instrs: vec![
                InstrV2::Const {
                    dst: 1,
                    ty: IntTy::U32,
                    val: 7,
                },
                binary(2, BinOpV2::Add, 0, 1),
                InstrV2::Copy { dst: 3, src: 0 },
            ],
            term: TermV2::Jump {
                target: 1,
                args: vec![3, 2],
            },
        };
        let again = BlockV2 {
            params: vec![4, 5],
            instrs: vec![
                InstrV2::Const {
                    dst: 6,
                    ty: IntTy::U32,
                    val: 1,
                },
                binary(7, BinOpV2::Sub, 4, 6),
                binary(8, BinOpV2::Xor, 5, 6),
            ],
            term: TermV2::BrIf {
                cond: 7,
                then_target: 1,
                then_args: vec![7, 8],
                else_target: 2,
                else_args: vec![7],
            },
        };
        let done = BlockV2 {
            params: vec![9],
            instrs: Vec::new(),
            term: TermV2::Return { val: 9 },
        };
        let mut f = FunctionV2 {
            name: b"f".to_vec(),
            value_types: vec![IntTy::U32; 10],
            param_count: 1,
            ret_ty: IntTy::U32,
            blocks: vec![entry, again, done],
        };
        drop_unread(&mut f);
        assert!(f.blocks[0].instrs.is_empty());
        assert_eq!(
            f.blocks[0].term,
            TermV2::Jump {
                target: 1,
                args: vec![0]
            }
        );
        assert_eq!(f.blocks[1].params, [4]);
        assert_eq!(f.blocks[1].instrs.len(), 2);
        let TermV2::BrIf { then_args, .. } = &f.blocks[1].term else {
            panic!("the loop still branches");
        };
        assert_eq!(then_args, &[7]);
    }
}
