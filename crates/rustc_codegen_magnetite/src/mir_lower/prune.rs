//! Values nothing reads.
//!
//! The passes before this one leave values behind: the address of a slot that is kept in
//! a value now, the copy that stands where a load was, a stack pointer handed from block
//! to block for a frame nothing is stored in. A block parameter nothing reads still costs
//! a move on every jump to the block, so the parameters go with the instructions, and so
//! does a parameter that is given the same value as another on every edge.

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

/// Reads, in place of a block parameter that every edge into the block gives the value it
/// gives an earlier parameter, that parameter. Returns whether anything read one.
fn read_one_of_a_kind(f: &mut FunctionV2) -> bool {
    // What each edge into a block gives it, and whether the edge is from the block.
    let mut given: Vec<Vec<(bool, Vec<u32>)>> = vec![Vec::new(); f.blocks.len()];
    for (from, block) in f.blocks.iter_mut().enumerate() {
        for (target, args) in edges(&mut block.term) {
            given[target as usize].push((target as usize == from, args.clone()));
        }
    }
    let mut any = false;
    // The parameters of the first block are those of the function.
    for (block, given) in f.blocks.iter_mut().zip(&given).skip(1) {
        let mut first: HashMap<u32, u32> = HashMap::new();
        for (q, &later) in block.params.iter().enumerate() {
            // An edge from the block may hand each parameter on as it is.
            let same = |p: usize| {
                let earlier = block.params[p];
                let ty = |v: u32| f.value_types[v as usize];
                let alike = |(own, args): &(bool, Vec<u32>)| {
                    args[p] == args[q] || (*own && (args[p], args[q]) == (earlier, later))
                };
                ty(earlier) == ty(later) && !first.contains_key(&earlier) && given.iter().all(alike)
            };
            if let Some(p) = (0..q).find(|&p| same(p)).filter(|_| !given.is_empty()) {
                first.insert(later, block.params[p]);
            }
        }
        if first.is_empty() {
            continue;
        }
        let mut one = |v: &mut u32| {
            if let Some(&earlier) = first.get(v) {
                *v = earlier;
                any = true;
            }
        };
        for instr in &mut block.instrs {
            read_by(instr).into_iter().for_each(&mut one);
        }
        match &mut block.term {
            TermV2::Return { val } => one(val),
            TermV2::BrIf { cond, .. } => one(cond),
            TermV2::Jump { .. } | TermV2::Trap => {}
        }
        for (_, args) in edges(&mut block.term) {
            args.iter_mut().for_each(&mut one);
        }
    }
    any
}

/// Drops the instructions and block parameters of `f` whose values nothing reads, and
/// the parameters that only say again what another says.
pub(super) fn drop_unread(f: &mut FunctionV2) {
    read_through_copies(f);
    while read_one_of_a_kind(f) {
        drop(f);
    }
    drop(f);
}

fn drop(f: &mut FunctionV2) {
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

/// Takes the stores out of `functions` if none of them loads: memory that is theirs alone
/// is then never read. Whether it did.
pub(super) fn drop_stores_never_loaded(functions: &mut [FunctionV2]) -> bool {
    let loads = |f: &FunctionV2| {
        let mut instrs = f.blocks.iter().flat_map(|b| &b.instrs);
        instrs.any(|instr| matches!(instr, InstrV2::Load { .. }))
    };
    if functions.iter().any(loads) {
        return false;
    }
    for f in functions {
        for block in &mut f.blocks {
            let stores = |instr: &InstrV2| matches!(instr, InstrV2::Store { .. });
            block.instrs.retain(|instr| !stores(instr));
        }
        drop_unread(f);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetite_ir_v2::{BinOpV2, BlockV2, IntTy, MemWidth};

    /// `f(a)`: stores `a` at 8 and returns it, or the word at 8 if `loads`.
    fn storing(loads: bool) -> FunctionV2 {
        let width = MemWidth::Word;
        let mut instrs = vec![
            InstrV2::Const {
                dst: 1,
                ty: IntTy::U32,
                val: 8,
            },
            InstrV2::Store {
                width,
                addr: 1,
                val: 0,
            },
        ];
        if loads {
            instrs.push(InstrV2::Load {
                dst: 2,
                width,
                signed: false,
                dst_ty: IntTy::U32,
                addr: 1,
            });
        }
        let entry = BlockV2 {
            params: vec![0],
            instrs,
            term: TermV2::Return {
                val: if loads { 2 } else { 0 },
            },
        };
        FunctionV2 {
            name: b"f".to_vec(),
            value_types: vec![IntTy::U32; 3],
            param_count: 1,
            ret_ty: IntTy::U32,
            blocks: vec![entry],
        }
    }

    #[test]
    fn stores_go_only_where_no_function_loads() {
        let stores = |functions: &[FunctionV2]| {
            let instrs = functions.iter().flat_map(|f| &f.blocks[0].instrs);
            instrs
                .filter(|instr| matches!(instr, InstrV2::Store { .. }))
                .count()
        };
        let mut none_loads = [storing(false), storing(false)];
        assert!(drop_stores_never_loaded(&mut none_loads));
        assert_eq!(stores(&none_loads), 0);
        // The address went with the store that read it.
        assert!(none_loads[0].blocks[0].instrs.is_empty());
        let mut one_loads = [storing(false), storing(true)];
        assert!(!drop_stores_never_loaded(&mut one_loads));
        assert_eq!(stores(&one_loads), 2);
    }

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
    #[test]
    fn parameters_given_the_same_value_are_one() {
        // `(x, n)`: a pointer walked in two copies and a counter. The loop hands one copy
        // on as it is and steps the other the same way; a third parameter only looks the
        // same on the way in.
        let binary = |dst, op, lhs, rhs| InstrV2::Binary {
            dst,
            op,
            op_ty: IntTy::U32,
            lhs,
            rhs,
        };
        let entry = BlockV2 {
            params: vec![0, 1],
            instrs: Vec::new(),
            term: TermV2::Jump {
                target: 1,
                args: vec![0, 0, 0, 1],
            },
        };
        let round = BlockV2 {
            params: vec![2, 3, 4, 5],
            instrs: vec![
                InstrV2::Const {
                    dst: 6,
                    ty: IntTy::U32,
                    val: 1,
                },
                binary(7, BinOpV2::Add, 2, 6),
                binary(8, BinOpV2::Add, 3, 4),
                binary(9, BinOpV2::Sub, 5, 6),
                binary(10, BinOpV2::Xor, 4, 8),
            ],
            term: TermV2::BrIf {
                cond: 9,
                then_target: 1,
                then_args: vec![7, 7, 10, 9],
                else_target: 2,
                else_args: vec![8],
            },
        };
        let done = BlockV2 {
            params: vec![11],
            instrs: Vec::new(),
            term: TermV2::Return { val: 11 },
        };
        let mut f = FunctionV2 {
            name: b"f".to_vec(),
            value_types: vec![IntTy::U32; 12],
            param_count: 2,
            ret_ty: IntTy::U32,
            blocks: vec![entry, round, done],
        };
        let module = |f: &FunctionV2| magnetite_ir_v2::ModuleV2 {
            version: magnetite_ir_v2::MINI_IR_V2_VERSION,
            feature_flags: 0,
            mem_size: 0,
            entry_func: 0,
            functions: vec![f.clone()],
        };
        let before = module(&f);
        drop_unread(&mut f);
        let after = module(&f);
        assert!(magnetite_ir_v2::validate_v2_module(&after));
        assert_eq!(f.blocks[1].params, [2, 4, 5]);
        for x in [0u64, 5, 0xFFFF_FFFF] {
            for n in [1u64, 2, 9] {
                let run = |m| magnetite_ir_v2::eval_v2_module(m, 0, &[x, n], &[], 10_000).ok();
                let value =
                    |outcome: Option<magnetite_ir_v2::EvalOutcomeV2>| outcome.map(|o| o.value);
                assert_eq!(value(run(&after)), value(run(&before)), "({x}, {n})");
            }
        }
    }
}
