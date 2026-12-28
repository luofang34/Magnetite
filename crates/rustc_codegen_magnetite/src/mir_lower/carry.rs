//! What the block before has worked out.
//!
//! A block reads its parameters and what it makes itself. A block that one edge leads to
//! therefore makes again what the block before that edge made: the address that block
//! compared a load from, and the load. This pass hands such a value on as a parameter,
//! which is the register it is in already.

use std::collections::{HashMap, HashSet};

use magnetite_ir_v2::{BinOpV2, BlockV2, FunctionV2, InstrV2, TermV2};

/// What an operation reads, as the block before knows it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Read {
    Const(u8, u64),
    Value(u32),
}

/// An operation and what it reads: its kind, the operation, its types.
type Made = (u8, u8, u8, u8, Read, Read);

/// What `instr` makes of what it reads, if it is an operation that gives the same from
/// the same; a load is one while memory is as it was.
fn made(instr: &InstrV2, read: impl Fn(u32) -> Option<Read>) -> Option<Made> {
    Some(match *instr {
        InstrV2::Binary {
            op,
            op_ty,
            lhs,
            rhs,
            ..
        } => {
            let (mut lhs, mut rhs) = (read(lhs)?, read(rhs)?);
            let either_way = matches!(
                op,
                BinOpV2::Add
                    | BinOpV2::And
                    | BinOpV2::Or
                    | BinOpV2::Xor
                    | BinOpV2::Eq
                    | BinOpV2::Ne
            );
            if either_way && lhs > rhs {
                (lhs, rhs) = (rhs, lhs);
            }
            (0, op as u8, op_ty as u8, 0, lhs, rhs)
        }
        InstrV2::Cast {
            op,
            src_ty,
            dst_ty,
            src,
            ..
        } => {
            let src = read(src)?;
            (1, op as u8, src_ty as u8, dst_ty as u8, src, src)
        }
        InstrV2::Load {
            width,
            signed,
            dst_ty,
            addr,
            ..
        } => {
            let addr = read(addr)?;
            (
                LOAD,
                width as u8,
                u8::from(signed),
                dst_ty as u8,
                addr,
                addr,
            )
        }
        _ => return None,
    })
}

/// The kind of a load.
const LOAD: u8 = 2;

/// Whether `instr` may leave memory other than it was.
fn writes(instr: &InstrV2) -> bool {
    matches!(instr, InstrV2::Store { .. } | InstrV2::Call { .. })
}

/// The operations whose values `block` holds as it ends, with the constants it made.
fn held(block: &BlockV2) -> (HashMap<Made, u32>, HashMap<u32, Read>) {
    let mut consts = HashMap::new();
    let mut holds: HashMap<Made, u32> = HashMap::new();
    for instr in &block.instrs {
        if let InstrV2::Const { dst, ty, val } = *instr {
            consts.insert(dst, Read::Const(ty as u8, val));
        }
        if writes(instr) {
            holds.retain(|made, _| made.0 != LOAD);
        }
        let read = |value: u32| Some(consts.get(&value).copied().unwrap_or(Read::Value(value)));
        let dst = match *instr {
            InstrV2::Binary { dst, .. } | InstrV2::Cast { dst, .. } | InstrV2::Load { dst, .. } => {
                dst
            }
            _ => continue,
        };
        if let Some(made) = made(instr, read) {
            holds.entry(made).or_insert(dst);
        }
    }
    (holds, consts)
}

/// The arguments of the edge of `term` that `then` names.
fn args_mut(term: &mut TermV2, then: bool) -> &mut Vec<u32> {
    match term {
        TermV2::Jump { args, .. } => args,
        TermV2::BrIf {
            then_args,
            else_args,
            ..
        } => {
            if then {
                then_args
            } else {
                else_args
            }
        }
        TermV2::Return { .. } | TermV2::Trap => unreachable!("an edge leaves a jump or a branch"),
    }
}

/// Adds what `instr` reads to `read`.
fn reads(instr: &InstrV2, read: &mut HashSet<u32>) {
    match instr {
        InstrV2::Const { .. } => {}
        InstrV2::Copy { src, .. } | InstrV2::Cast { src, .. } | InstrV2::Load { addr: src, .. } => {
            read.insert(*src);
        }
        InstrV2::Binary { lhs, rhs, .. } => read.extend([*lhs, *rhs]),
        InstrV2::Store { addr, val, .. } => read.extend([*addr, *val]),
        InstrV2::Call { args, .. } => read.extend(args),
    }
}

/// What the end of a block reads.
fn read_at_end(term: &TermV2) -> HashSet<u32> {
    match term {
        TermV2::Jump { args, .. } => args.iter().copied().collect(),
        TermV2::BrIf {
            cond,
            then_args,
            else_args,
            ..
        } => {
            let args = then_args.iter().chain(else_args);
            args.copied().chain([*cond]).collect()
        }
        TermV2::Return { val } => HashSet::from([*val]),
        TermV2::Trap => HashSet::new(),
    }
}

/// For each block that one edge leads to, from another block, the block that edge leaves
/// and the way its branch went. A call leads to the first block.
pub(super) fn only_edges(f: &FunctionV2) -> Vec<Option<(usize, bool)>> {
    let mut into: Vec<Vec<(usize, bool)>> = vec![Vec::new(); f.blocks.len()];
    for (from, block) in f.blocks.iter().enumerate() {
        match &block.term {
            TermV2::Jump { target, .. } => into[*target as usize].push((from, true)),
            TermV2::BrIf {
                then_target,
                else_target,
                ..
            } => {
                into[*then_target as usize].push((from, true));
                into[*else_target as usize].push((from, false));
            }
            TermV2::Return { .. } | TermV2::Trap => {}
        }
    }
    let only = |(b, into): (usize, &Vec<(usize, bool)>)| match into.as_slice() {
        &[(from, then)] if b != 0 && from != b => Some((from, then)),
        _ => None,
    };
    into.iter().enumerate().map(only).collect()
}

/// The arguments of the edge of `term` that `then` names.
pub(super) fn args_of(term: &TermV2, then: bool) -> &[u32] {
    match term {
        TermV2::Jump { args, .. } => args,
        TermV2::BrIf { then_args, .. } if then => then_args,
        TermV2::BrIf { else_args, .. } => else_args,
        TermV2::Return { .. } | TermV2::Trap => &[],
    }
}

/// Hands on to each block that one edge leads to what the block before it has made and
/// it makes again. Whether anything was handed on.
pub(super) fn hand_on(f: &mut FunctionV2) -> bool {
    let into = only_edges(f);
    let mut handed = false;
    for b in 0..f.blocks.len() {
        let Some((from, then)) = into[b] else {
            continue;
        };
        let (holds, consts) = held(&f.blocks[from]);
        let came = args_of(&f.blocks[from].term, then);
        let block = &f.blocks[b];
        // What the block before knows a value of this block as.
        let mut known: HashMap<u32, Read> = HashMap::new();
        for (param, arg) in block.params.iter().zip(came) {
            known.insert(
                *param,
                consts.get(arg).copied().unwrap_or(Read::Value(*arg)),
            );
        }
        let mut again: Vec<Option<u32>> = vec![None; block.instrs.len()];
        let mut written = false;
        for (at, instr) in block.instrs.iter().enumerate() {
            written |= writes(instr);
            let dst = match *instr {
                InstrV2::Const { dst, ty, val } => {
                    known.insert(dst, Read::Const(ty as u8, val));
                    continue;
                }
                InstrV2::Copy { dst, src } => {
                    if let Some(&read) = known.get(&src) {
                        known.insert(dst, read);
                    }
                    continue;
                }
                InstrV2::Load { .. } if written => continue,
                InstrV2::Binary { dst, .. }
                | InstrV2::Cast { dst, .. }
                | InstrV2::Load { dst, .. } => dst,
                InstrV2::Store { .. } | InstrV2::Call { .. } => continue,
            };
            let found = made(instr, |value| known.get(&value).copied());
            if let Some(&value) = found.and_then(|made| holds.get(&made)) {
                known.insert(dst, Read::Value(value));
                again[at] = Some(value);
            }
        }
        // What the end of the block and the instructions that stay read.
        let mut read = read_at_end(&block.term);
        for (instr, again) in block.instrs.iter().zip(&again) {
            if again.is_none() {
                reads(instr, &mut read);
            }
        }
        let constant = |value: &u32| matches!(known.get(value), Some(Read::Const(..)));
        let mut stays = vec![true; block.instrs.len()];
        let mut passed = Vec::new();
        for (at, instr) in block.instrs.iter().enumerate().rev() {
            let Some(value) = again[at] else {
                continue;
            };
            let (InstrV2::Binary { dst, .. }
            | InstrV2::Cast { dst, .. }
            | InstrV2::Load { dst, .. }) = instr
            else {
                continue;
            };
            if !read.contains(dst) {
                stays[at] = false;
                continue;
            }
            // A value and a constant make it in one instruction, which a parameter may
            // cost too, and a register besides.
            let cheap =
                matches!(instr, InstrV2::Binary { lhs, rhs, .. } if constant(lhs) || constant(rhs));
            if cheap {
                reads(instr, &mut read);
            } else {
                stays[at] = false;
                passed.push((*dst, value));
            }
        }
        if stays.iter().all(|stays| *stays) {
            continue;
        }
        passed.reverse();
        let block = &mut f.blocks[b];
        let mut stays = stays.into_iter();
        block.instrs.retain(|_| stays.next().unwrap_or(true));
        block.params.extend(passed.iter().map(|&(dst, _)| dst));
        let args = args_mut(&mut f.blocks[from].term, then);
        args.extend(passed.iter().map(|&(_, value)| value));
        handed = true;
    }
    handed
}

#[cfg(test)]
mod tests {
    use super::super::prune;
    use super::*;
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, IntTy, MemWidth, ModuleV2, MINI_IR_V2_VERSION,
    };

    const U32: IntTy = IntTy::U32;
    const MEM: u32 = 256;

    /// A function `(a, b) -> U32` under construction.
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

        fn value(&mut self) -> u32 {
            self.types.push(U32);
            self.types.len() as u32 - 1
        }

        /// A new block of `params` parameters; its index and the parameters.
        fn block(&mut self, params: usize) -> (usize, Vec<u32>) {
            let params: Vec<u32> = (0..params).map(|_| self.value()).collect();
            self.blocks.push(BlockV2 {
                params: params.clone(),
                instrs: Vec::new(),
                term: TermV2::Trap,
            });
            (self.blocks.len() - 1, params)
        }

        fn op(&mut self, block: usize, op: BinOpV2, lhs: u32, rhs: u32) -> u32 {
            let dst = self.value();
            self.blocks[block].instrs.push(InstrV2::Binary {
                dst,
                op,
                op_ty: U32,
                lhs,
                rhs,
            });
            dst
        }

        fn op_const(&mut self, block: usize, op: BinOpV2, lhs: u32, val: u64) -> u32 {
            let rhs = self.value();
            let instr = InstrV2::Const {
                dst: rhs,
                ty: U32,
                val,
            };
            self.blocks[block].instrs.push(instr);
            self.op(block, op, lhs, rhs)
        }

        /// An address inside memory that depends on `value`, a multiple of four.
        fn inside(&mut self, block: usize, value: u32) -> u32 {
            self.op_const(block, BinOpV2::And, value, 0x7C)
        }

        fn word(&mut self, block: usize, addr: u32) -> u32 {
            let dst = self.value();
            self.blocks[block].instrs.push(InstrV2::Load {
                dst,
                width: MemWidth::Word,
                signed: false,
                dst_ty: U32,
                addr,
            });
            dst
        }

        fn store(&mut self, block: usize, addr: u32, val: u32) {
            let width = MemWidth::Word;
            let instr = InstrV2::Store { width, addr, val };
            self.blocks[block].instrs.push(instr);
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
                param_count: 2,
                value_types: self.types,
                ret_ty: U32,
                blocks: self.blocks,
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

    /// `before` with what its blocks make again handed on; checked to return what
    /// `before` does and to leave memory as it does, on a grid of arguments.
    fn handed(before: &ModuleV2) -> ModuleV2 {
        assert!(validate_v2_module(before));
        let mut after = before.clone();
        for f in &mut after.functions {
            hand_on(f);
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

    fn loads(m: &ModuleV2, block: usize) -> usize {
        let instrs = m.functions[0].blocks[block].instrs.iter();
        instrs
            .filter(|instr| matches!(instr, InstrV2::Load { .. }))
            .count()
    }

    /// A block that loads the word `a` names and branches on it to a block of `(a, b)`
    /// and to one that returns; the three blocks and the parameters of the second.
    /// `between` adds to the first block after its load.
    fn compared(between: impl Fn(&mut Build, usize, &[u32])) -> (Build, usize, Vec<u32>) {
        let mut b = Build::new();
        let (first, params) = b.block(2);
        let (second, in_second) = b.block(2);
        let (third, in_third) = b.block(1);
        let addr = b.inside(first, params[0]);
        let word = b.word(first, addr);
        between(&mut b, first, &params);
        let below = b.op(first, BinOpV2::LtU, params[1], word);
        b.branch(first, below, (second, &params), (third, &params[1..]));
        b.ret(third, in_third[0]);
        (b, second, in_second)
    }

    #[test]
    fn a_load_the_block_before_made_is_handed_on() {
        // `if b < *p { *p += b }`
        let (mut b, second, params) = compared(|_, _, _| {});
        let addr = b.inside(second, params[0]);
        let word = b.word(second, addr);
        let sum = b.op(second, BinOpV2::Add, word, params[1]);
        b.store(second, addr, sum);
        b.ret(second, sum);
        let after = handed(&b.module());
        assert_eq!(loads(&after, second), 0);
        // The address is one instruction from `a`, and is made again.
        assert_eq!(after.functions[0].blocks[second].params.len(), 3);
    }

    #[test]
    fn a_store_after_the_load_keeps_the_load_of_the_block_after() {
        // `let was = *p; *q = a; if b < was { *p }`, where `q` may be `p`.
        let (mut b, second, params) = compared(|b, first, params| {
            let other = b.inside(first, params[1]);
            b.store(first, other, params[0]);
        });
        let addr = b.inside(second, params[0]);
        let word = b.word(second, addr);
        b.ret(second, word);
        assert_eq!(loads(&handed(&b.module()), second), 1);
    }

    #[test]
    fn a_store_in_the_block_keeps_the_load_after_it() {
        // `if b < *p { *q = a; *p }`
        let (mut b, second, params) = compared(|_, _, _| {});
        let other = b.inside(second, params[1]);
        b.store(second, other, params[0]);
        let addr = b.inside(second, params[0]);
        let word = b.word(second, addr);
        b.ret(second, word);
        assert_eq!(loads(&handed(&b.module()), second), 1);
    }

    #[test]
    fn what_two_values_make_is_handed_on_and_what_a_constant_makes_is_not() {
        let mut b = Build::new();
        let (first, params) = b.block(2);
        let (second, in_second) = b.block(2);
        let (third, in_third) = b.block(1);
        let sum = b.op(first, BinOpV2::Add, params[0], params[1]);
        let more = b.op_const(first, BinOpV2::Add, params[0], 8);
        let both = b.op(first, BinOpV2::Xor, sum, more);
        b.branch(first, both, (second, &params), (third, &[both]));
        b.ret(third, in_third[0]);
        let sum = b.op(second, BinOpV2::Add, in_second[1], in_second[0]);
        let more = b.op_const(second, BinOpV2::Add, in_second[0], 8);
        let both = b.op(second, BinOpV2::Sub, sum, more);
        b.ret(second, both);
        let after = handed(&b.module());
        let block = &after.functions[0].blocks[second];
        let adds = |instr: &&InstrV2| {
            let add = BinOpV2::Add;
            matches!(instr, InstrV2::Binary { op, .. } if *op == add)
        };
        assert_eq!(block.instrs.iter().filter(adds).count(), 1);
        // `b` went into the sum alone.
        assert_eq!(block.params.len(), 2);
    }

    #[test]
    fn a_block_two_edges_lead_to_makes_its_own() {
        let mut b = Build::new();
        let (first, params) = b.block(2);
        let (second, in_second) = b.block(2);
        let (third, in_third) = b.block(2);
        let addr = b.inside(first, params[0]);
        let word = b.word(first, addr);
        let below = b.op(first, BinOpV2::LtU, params[1], word);
        b.branch(first, below, (second, &params), (third, &params));
        // The other way writes the word first.
        let addr = b.inside(third, in_third[0]);
        b.store(third, addr, in_third[1]);
        b.jump(third, second, &in_third);
        let addr = b.inside(second, in_second[0]);
        let word = b.word(second, addr);
        b.ret(second, word);
        assert_eq!(loads(&handed(&b.module()), second), 1);
    }
}
