//! Loops that go round a known number of times, written out.
//!
//! A loop over an array of eight elements tests its index eight times and its end once,
//! and every address in it is worked out from the index. Where the values that decide how
//! often a loop goes round are constants on the way in, this pass writes the rounds out one
//! after another instead: each round is a copy of the loop's blocks in which what the
//! constants settle is a constant and a branch they settle is a jump, and the round that
//! leaves the loop without going back to its head is the last. The loop itself is then out
//! of reach, and the copies are straight code whose addresses the later passes can follow.
//!
//! A value is known here as a constant or as another value plus a constant, so a pointer
//! stepped through an array is settled against the array's end though neither is a number.
//! A loop is left as it is when a round settles no branch, or when the rounds or the
//! instructions written pass a limit.

use std::collections::{BTreeSet, HashMap};

use magnetite_ir_v2::{eval_binop_v2, eval_cast_v2, BinOpV2, BlockV2, FunctionV2, InstrV2, TermV2};

use super::frame::{Indexed, StackInfo};
use super::inline::{join_blocks, map_instr, targets};
use super::known::back_edges;

/// Rounds past which a loop is not written out.
const MAX_ROUNDS: usize = 16;

/// Instructions past which the rounds of one loop are not written out.
const MAX_WRITTEN: usize = 256;

/// Loops of one function that are tried.
const MAX_LOOPS: usize = 16;

/// Blocks with one way in that are followed back from a loop for what is known on entry.
const MAX_BEFORE: usize = 4;

/// What a value is: a constant, or the value named plus a constant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Known {
    Const(u64),
    Sum(u32, u64),
}

type Knowledge = HashMap<u32, Known>;

fn know(known: &Knowledge, value: u32) -> Known {
    known.get(&value).copied().unwrap_or(Known::Sum(value, 0))
}

/// What `instr` makes of values known as `known` says, if that is more than nothing.
fn made(instr: &InstrV2, known: &Knowledge) -> Option<Known> {
    use Known::{Const, Sum};
    match *instr {
        InstrV2::Const { ty, val, .. } => Some(Const(val & ty.mask())),
        InstrV2::Copy { src, .. } => Some(know(known, src)),
        InstrV2::Binary {
            op,
            op_ty,
            lhs,
            rhs,
            ..
        } => {
            let mask = op_ty.mask();
            match (op, know(known, lhs), know(known, rhs)) {
                (_, Const(a), Const(b)) => Some(Const(eval_binop_v2(op, op_ty, a, b))),
                (BinOpV2::Add, Sum(of, a), Const(b)) | (BinOpV2::Add, Const(b), Sum(of, a)) => {
                    Some(Sum(of, a.wrapping_add(b) & mask))
                }
                (BinOpV2::Sub, Sum(of, a), Const(b)) => Some(Sum(of, a.wrapping_sub(b) & mask)),
                (BinOpV2::Sub, Sum(of, a), Sum(other, b)) if of == other => {
                    Some(Const(a.wrapping_sub(b) & mask))
                }
                (BinOpV2::Eq, Sum(of, a), Sum(other, b)) if of == other => {
                    Some(Const(u64::from(a == b)))
                }
                (BinOpV2::Ne, Sum(of, a), Sum(other, b)) if of == other => {
                    Some(Const(u64::from(a != b)))
                }
                _ => None,
            }
        }
        InstrV2::Cast {
            op,
            src_ty,
            dst_ty,
            src,
            ..
        } => match know(known, src) {
            Const(val) => Some(Const(eval_cast_v2(op, src_ty, dst_ty, val))),
            Sum(..) => None,
        },
        InstrV2::Load { .. } | InstrV2::Store { .. } | InstrV2::Call { .. } => None,
    }
}

/// What every edge into a block gives each of its parameters, where they agree.
type Given = Option<Vec<Option<Known>>>;

fn give(given: &mut Given, args: &[u32], known: &Knowledge) {
    let args = args.iter().map(|&arg| know(known, arg));
    match given {
        None => *given = Some(args.map(Some).collect()),
        Some(agreed) => {
            for (agreed, arg) in agreed.iter_mut().zip(args) {
                if *agreed != Some(arg) {
                    *agreed = None;
                }
            }
        }
    }
}

/// The edges of `term`, as the block each goes to and what it passes.
fn edges(term: &TermV2) -> Vec<(usize, &[u32])> {
    match term {
        TermV2::Jump { target, args } => vec![(*target as usize, args)],
        TermV2::BrIf {
            then_target,
            then_args,
            else_target,
            else_args,
            ..
        } => vec![
            (*then_target as usize, then_args),
            (*else_target as usize, else_args),
        ],
        TermV2::Return { .. } | TermV2::Trap => Vec::new(),
    }
}

/// What is known of the values of `block` where it ends. A block with one way in knows
/// what the block before it passed; `root`, the stack pointer, is never a number.
fn known_at_end(
    f: &FunctionV2,
    block: usize,
    ways_in: &[Vec<usize>],
    root: Option<u32>,
    before: usize,
) -> Knowledge {
    let mut known = Knowledge::new();
    if block != 0 {
        if let ([from], true) = (&ways_in[block][..], before > 0) {
        let earlier = known_at_end(f, *from, ways_in, root, before - 1);
        let mut given = None;
        for (target, args) in edges(&f.blocks[*from].term) {
            if target == block {
                give(&mut given, args, &earlier);
            }
        }
        let given = given.unwrap_or_default();
            for (&param, given) in f.blocks[block].params.iter().zip(given) {
                known.extend(given.map(|given| (param, given)));
            }
        }
    }
    for instr in &f.blocks[block].instrs {
        let dst = match instr {
            InstrV2::Const { dst, .. } if Some(*dst) == root => continue,
            InstrV2::Const { dst, .. }
            | InstrV2::Copy { dst, .. }
            | InstrV2::Binary { dst, .. }
            | InstrV2::Cast { dst, .. } => *dst,
            InstrV2::Load { .. } | InstrV2::Store { .. } | InstrV2::Call { .. } => continue,
        };
        known.extend(made(instr, &known).map(|value| (dst, value)));
    }
    known
}

/// A loop: the block every way round it passes, and all its blocks, the head first and
/// each of the others after the blocks of the loop that go to it.
struct Loop {
    head: usize,
    blocks: Vec<usize>,
    /// The blocks outside it that go to its head.
    before: Vec<usize>,
}

/// The loops of `f` that hold no other loop and that only their head leads into.
fn loops(f: &FunctionV2, ways_in: &[Vec<usize>]) -> Vec<Loop> {
    let back = back_edges(f);
    let heads: BTreeSet<usize> = back.iter().map(|&(_, head)| head).collect();
    let mut found = Vec::new();
    for &head in &heads {
        let mut body = BTreeSet::from([head]);
        let mut pending: Vec<usize> = back.iter().filter(|e| e.1 == head).map(|e| e.0).collect();
        while let Some(block) = pending.pop() {
            if body.insert(block) {
                pending.extend(&ways_in[block]);
            }
        }
        let inner = body.iter().any(|b| *b != head && heads.contains(b));
        let side_door = body
            .iter()
            .any(|b| *b != head && ways_in[*b].iter().any(|from| !body.contains(from)));
        if inner || side_door || body.contains(&0) {
            continue;
        }
        // Depth first from the head, each block after all that lead to it.
        let mut blocks = Vec::new();
        let mut seen = BTreeSet::from([head]);
        let inside = |block: usize| {
            let next = targets(&f.blocks[block].term).into_iter();
            next.map(|t| t as usize)
                .filter(|t| *t != head && body.contains(t))
                .collect::<Vec<_>>()
        };
        let mut path = vec![(head, inside(head))];
        while let Some((block, left)) = path.last_mut() {
            match left.pop() {
                Some(next) if seen.insert(next) => path.push((next, inside(next))),
                Some(_) => {}
                None => {
                    blocks.push(*block);
                    path.pop();
                }
            }
        }
        blocks.reverse();
        let before = ways_in[head].iter().copied();
        found.push(Loop {
            head,
            before: before.filter(|from| !body.contains(from)).collect(),
            blocks,
        });
    }
    found
}

/// The rounds of a loop as they are written: new blocks that follow the function's own.
struct Rounds {
    first: usize,
    blocks: Vec<BlockV2>,
    /// The values of each block written and the copies made of them.
    copies: Vec<Vec<(u32, u32)>>,
    written: usize,
}

impl Rounds {
    fn block(&mut self) -> usize {
        self.blocks.push(BlockV2 {
            params: Vec::new(),
            instrs: Vec::new(),
            term: TermV2::Trap,
        });
        self.first + self.blocks.len() - 1
    }
}

fn fresh(f: &mut FunctionV2, like: u32) -> u32 {
    let ty = f.value_types[like as usize];
    f.value_types.push(ty);
    f.value_types.len() as u32 - 1
}

/// Writes a copy of block `at` of `f` for a round in which its parameters are `given`.
/// Returns the copy with the blocks of `f` it goes to still named, what it knows of its
/// values, and whether it settled its branch.
fn copy_block(
    f: &mut FunctionV2,
    at: usize,
    given: &[Option<Known>],
    rounds: &mut Rounds,
) -> (BlockV2, Knowledge, bool) {
    let old = f.blocks[at].clone();
    let mut copy_of: HashMap<u32, u32> = HashMap::new();
    let mut known = Knowledge::new();
    // The value a sum made in this block adds a constant to, and the constant.
    let mut sums: HashMap<u32, (u32, u64)> = HashMap::new();
    let mut copies = Vec::new();
    let mut copy = |f: &mut FunctionV2, value: u32, copy_of: &mut HashMap<u32, u32>| {
        let new = fresh(f, value);
        copy_of.insert(value, new);
        copies.push((value, new));
        new
    };
    let mut params = Vec::with_capacity(old.params.len());
    for (&param, given) in old.params.iter().zip(given) {
        let new = copy(f, param, &mut copy_of);
        known.extend(given.map(|given| (new, given)));
        params.push(new);
    }
    let mut instrs = Vec::with_capacity(old.instrs.len());
    for instr in &old.instrs {
        let dst = match instr {
            InstrV2::Const { dst, .. }
            | InstrV2::Copy { dst, .. }
            | InstrV2::Binary { dst, .. }
            | InstrV2::Cast { dst, .. }
            | InstrV2::Load { dst, .. }
            | InstrV2::Call { dst, .. } => Some(copy(f, *dst, &mut copy_of)),
            InstrV2::Store { .. } => None,
        };
        let instr = map_instr(instr, &|v| copy_of[&v]);
        let value = made(&instr, &known);
        let (Some(dst), Some(value)) = (dst, value) else {
            rounds.written += 1;
            instrs.push(instr);
            continue;
        };
        known.insert(dst, value);
        let ty = f.value_types[dst as usize];
        if let Known::Const(val) = value {
            instrs.push(InstrV2::Const { dst, ty, val });
            continue;
        }
        rounds.written += 1;
        // A constant added to a sum of this block is added to what the sum added to: the
        // address of an element is then its array's plus one constant, as the lowering
        // forms it when it knows the index.
        let added = match instr {
            InstrV2::Binary {
                op: op @ (BinOpV2::Add | BinOpV2::Sub),
                lhs,
                rhs,
                ..
            } => match (op, know(&known, lhs), know(&known, rhs)) {
                (BinOpV2::Add, _, Known::Const(by)) => Some((lhs, by)),
                (BinOpV2::Add, Known::Const(by), _) => Some((rhs, by)),
                (BinOpV2::Sub, _, Known::Const(by)) => Some((lhs, by.wrapping_neg())),
                _ => None,
            },
            _ => None,
        };
        let Some((to, by)) = added else {
            instrs.push(instr);
            continue;
        };
        let Some(&(base, before)) = sums.get(&to) else {
            sums.insert(dst, (to, by & ty.mask()));
            instrs.push(instr);
            continue;
        };
        let by = before.wrapping_add(by) & ty.mask();
        sums.insert(dst, (base, by));
        if by == 0 {
            instrs.push(InstrV2::Copy { dst, src: base });
            continue;
        }
        f.value_types.push(ty);
        let constant = f.value_types.len() as u32 - 1;
        instrs.push(InstrV2::Const {
            dst: constant,
            ty,
            val: by,
        });
        instrs.push(InstrV2::Binary {
            dst,
            op: BinOpV2::Add,
            op_ty: ty,
            lhs: base,
            rhs: constant,
        });
    }
    let copied = |args: &[u32]| args.iter().map(|arg| copy_of[arg]).collect::<Vec<u32>>();
    let mut settled = false;
    let term = match &old.term {
        TermV2::Jump { target, args } => TermV2::Jump {
            target: *target,
            args: copied(args),
        },
        TermV2::BrIf {
            cond,
            then_target,
            then_args,
            else_target,
            else_args,
        } => match know(&known, copy_of[cond]) {
            Known::Const(taken) => {
                settled = true;
                let (target, args) = if taken != 0 {
                    (then_target, then_args)
                } else {
                    (else_target, else_args)
                };
                TermV2::Jump {
                    target: *target,
                    args: copied(args),
                }
            }
            Known::Sum(..) => TermV2::BrIf {
                cond: copy_of[cond],
                then_target: *then_target,
                then_args: copied(then_args),
                else_target: *else_target,
                else_args: copied(else_args),
            },
        },
        TermV2::Return { val } => TermV2::Return { val: copy_of[val] },
        TermV2::Trap => TermV2::Trap,
    };
    rounds.written += 1;
    rounds.copies.push(copies);
    let block = BlockV2 {
        params,
        instrs,
        term,
    };
    (block, known, settled)
}

/// Writes out the rounds of `lp` after the blocks of `f` and leads the ways into the loop
/// to them. Returns whether it did; `f` is as it was if not.
fn write_out(f: &mut FunctionV2, info: &mut StackInfo, lp: &Loop, ways_in: &[Vec<usize>]) -> bool {
    let types_before = f.value_types.len();
    let mut entering: Given = None;
    for &from in &lp.before {
        let known = known_at_end(f, from, ways_in, info.root, MAX_BEFORE);
        for (target, args) in edges(&f.blocks[from].term) {
            if target == lp.head {
                give(&mut entering, args, &known);
            }
        }
    }
    let mut rounds = Rounds {
        first: f.blocks.len(),
        blocks: Vec::new(),
        copies: Vec::new(),
        written: 0,
    };
    let mut head_at = rounds.block();
    let mut done = false;
    for _ in 0..MAX_ROUNDS {
        // Where the copy of each block of this round is, and what its parameters are given.
        let mut copy_at: HashMap<usize, usize> = HashMap::from([(lp.head, head_at)]);
        let mut given: HashMap<usize, Given> = HashMap::from([(lp.head, entering.take())]);
        let mut next_head = None;
        let mut settled = false;
        for &at in &lp.blocks {
            let Some(&copy) = copy_at.get(&at) else {
                continue;
            };
            let params = f.blocks[at].params.len();
            let agreed = given.remove(&at).flatten();
            let agreed = agreed.unwrap_or_else(|| vec![None; params]);
            let (mut block, known, branch_settled) = copy_block(f, at, &agreed, &mut rounds);
            settled |= branch_settled;
            let mut lead = |target: &mut u32, args: &[u32]| {
                let old = *target as usize;
                let to = if old == lp.head {
                    give(&mut entering, args, &known);
                    *next_head.get_or_insert_with(|| rounds.block())
                } else if lp.blocks.contains(&old) {
                    give(given.entry(old).or_default(), args, &known);
                    *copy_at.entry(old).or_insert_with(|| rounds.block())
                } else {
                    old
                };
                *target = to as u32;
            };
            match &mut block.term {
                TermV2::Jump { target, args } => lead(target, args),
                TermV2::BrIf {
                    then_target,
                    then_args,
                    else_target,
                    else_args,
                    ..
                } => {
                    lead(then_target, then_args);
                    lead(else_target, else_args);
                }
                TermV2::Return { .. } | TermV2::Trap => {}
            }
            rounds.blocks[copy - rounds.first] = block;
        }
        match next_head {
            None => {
                done = true;
                break;
            }
            Some(next) if settled && rounds.written <= MAX_WRITTEN => head_at = next,
            Some(_) => break,
        }
    }
    if !done {
        f.value_types.truncate(types_before);
        return false;
    }
    let (first, head) = (rounds.first as u32, lp.head as u32);
    for (at, block) in f.blocks.iter_mut().enumerate() {
        if lp.blocks.contains(&at) {
            continue;
        }
        match &mut block.term {
            TermV2::Jump { target, .. } if *target == head => *target = first,
            TermV2::BrIf {
                then_target,
                else_target,
                ..
            } => {
                for target in [then_target, else_target] {
                    if *target == head {
                        *target = first;
                    }
                }
            }
            _ => {}
        }
    }
    f.blocks.extend(rounds.blocks);
    // A copy of a stack pointer is a stack pointer, with the same slots, and a copy of a
    // sum that indexes an array indexes the same array from the copy of its address.
    for copies in rounds.copies {
        let copy_of = |value: u32| copies.iter().find(|c| c.0 == value).map(|c| c.1);
        for &(value, copy) in &copies {
            if info.taken.contains(&value) {
                info.taken.push(copy);
            }
            let slots: Vec<_> = info
                .slots
                .iter()
                .filter(|s| s.0 == value)
                .copied()
                .collect();
            let slots = slots.into_iter().map(|(_, from, to)| (copy, from, to));
            info.slots.extend(slots);
            let sums = info.indexed.iter().filter(|i| i.sum == value);
            let sums: Vec<Indexed> = sums.copied().collect();
            for indexed in sums {
                info.indexed.push(Indexed {
                    sum: copy,
                    base: copy_of(indexed.base).unwrap_or(indexed.base),
                    ..indexed
                });
            }
        }
    }
    true
}

/// Writes out the loops of `f` whose rounds the constants on the way in count. Returns
/// whether there was one.
pub(super) fn write_out_loops(f: &mut FunctionV2, info: &mut StackInfo) -> bool {
    let mut written = false;
    for _ in 0..MAX_LOOPS {
        let mut ways_in = vec![Vec::new(); f.blocks.len()];
        for (at, block) in f.blocks.iter().enumerate() {
            for target in targets(&block.term) {
                if !ways_in[target as usize].contains(&at) {
                    ways_in[target as usize].push(at);
                }
            }
        }
        let found = loops(f, &ways_in);
        if !found.iter().any(|lp| write_out(f, info, lp, &ways_in)) {
            break;
        }
        // The loop is out of reach now, and a loop around it holds none.
        join_blocks(f, info);
        written = true;
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, IntTy, MemWidth, ModuleV2, MINI_IR_V2_VERSION,
    };

    const U32: IntTy = IntTy::U32;
    const MEM: u32 = 256;

    /// A function `(a, b) -> U32` under construction: instructions go to the block last
    /// entered.
    struct Build {
        types: Vec<IntTy>,
        blocks: Vec<BlockV2>,
        at: usize,
    }

    impl Build {
        fn new() -> Build {
            let mut build = Build {
                types: Vec::new(),
                blocks: Vec::new(),
                at: 0,
            };
            build.block(2);
            build
        }

        fn value(&mut self) -> u32 {
            self.types.push(U32);
            self.types.len() as u32 - 1
        }

        /// A new block of `params` parameters, and those.
        fn block(&mut self, params: usize) -> (u32, Vec<u32>) {
            let params: Vec<u32> = (0..params).map(|_| self.value()).collect();
            self.blocks.push(BlockV2 {
                params: params.clone(),
                instrs: Vec::new(),
                term: TermV2::Trap,
            });
            (self.blocks.len() as u32 - 1, params)
        }

        fn enter(&mut self, block: u32) {
            self.at = block as usize;
        }

        fn konst(&mut self, val: u64) -> u32 {
            let dst = self.value();
            let instr = InstrV2::Const { dst, ty: U32, val };
            self.blocks[self.at].instrs.push(instr);
            dst
        }

        fn op(&mut self, op: BinOpV2, lhs: u32, rhs: u32) -> u32 {
            let dst = self.value();
            self.blocks[self.at].instrs.push(InstrV2::Binary {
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

        fn word(&mut self, addr: u32) -> u32 {
            let dst = self.value();
            self.blocks[self.at].instrs.push(InstrV2::Load {
                dst,
                width: MemWidth::Word,
                signed: false,
                dst_ty: U32,
                addr,
            });
            dst
        }

        fn store(&mut self, addr: u32, val: u32) {
            let width = MemWidth::Word;
            let instr = InstrV2::Store { width, addr, val };
            self.blocks[self.at].instrs.push(instr);
        }

        fn jump(&mut self, target: u32, args: &[u32]) {
            let args = args.to_vec();
            self.blocks[self.at].term = TermV2::Jump { target, args };
        }

        fn branch(&mut self, cond: u32, then: (u32, &[u32]), other: (u32, &[u32])) {
            self.blocks[self.at].term = TermV2::BrIf {
                cond,
                then_target: then.0,
                then_args: then.1.to_vec(),
                else_target: other.0,
                else_args: other.1.to_vec(),
            };
        }

        fn ret(&mut self, val: u32) {
            self.blocks[self.at].term = TermV2::Return { val };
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

    /// `before` with its loops written out; checked to return what `before` does and to
    /// leave memory as it does, on a grid of arguments.
    fn written(before: &ModuleV2) -> ModuleV2 {
        assert!(validate_v2_module(before));
        let mut after = before.clone();
        write_out_loops(&mut after.functions[0], &mut StackInfo::default());
        assert!(validate_v2_module(&after));
        let mem: Vec<u8> = (0..MEM).map(|at| (at * 29 + 5) as u8).collect();
        let values = [0u32, 1, 2, 3, 4, 7, 8, 60, 127, 0x8000_0004, u32::MAX];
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

    fn loops_left(m: &ModuleV2) -> usize {
        back_edges(&m.functions[0]).len()
    }

    /// `for i in from..to { mem[base + 4 * i] = a + i }`, then two of the words stored;
    /// `to` is a constant or what `bound` makes of `b`.
    fn fill(from: u64, to: Result<u64, u64>) -> ModuleV2 {
        let mut b = Build::new();
        let base = b.op_const(BinOpV2::And, 1, 0x3C);
        let first = b.konst(from);
        let end = match to {
            Ok(to) => b.konst(to),
            Err(mask) => b.op_const(BinOpV2::And, 1, mask),
        };
        let (head, at_head) = b.block(4);
        let (body, in_body) = b.block(4);
        let (after, at_end) = b.block(2);
        b.jump(head, &[0, base, first, end]);
        b.enter(head);
        let more = b.op(BinOpV2::LtU, at_head[2], at_head[3]);
        b.branch(more, (body, &at_head), (after, &at_head[..2]));
        b.enter(body);
        let scaled = b.op_const(BinOpV2::Shl, in_body[2], 2);
        let element = b.op(BinOpV2::Add, in_body[1], scaled);
        let value = b.op(BinOpV2::Add, in_body[0], in_body[2]);
        b.store(element, value);
        let next = b.op_const(BinOpV2::Add, in_body[2], 1);
        b.jump(head, &[in_body[0], in_body[1], next, in_body[3]]);
        b.enter(after);
        let third = b.op_const(BinOpV2::Add, at_end[1], 12);
        let third = b.word(third);
        let last = b.op_const(BinOpV2::Add, at_end[1], 28);
        let last = b.word(last);
        let both = b.op(BinOpV2::Xor, third, last);
        b.ret(both);
        b.module()
    }

    #[test]
    fn a_loop_constants_count_is_written_out() {
        let before = fill(0, Ok(8));
        assert_eq!(loops_left(&before), 1);
        let after = written(&before);
        assert_eq!(loops_left(&after), 0);
        // The rounds are one block with what went before and what follows, and the index
        // of each round is a constant.
        let f = &after.functions[0];
        assert_eq!(f.blocks.len(), 1);
        let stores = |i: &&InstrV2| matches!(i, InstrV2::Store { .. });
        assert_eq!(f.blocks[0].instrs.iter().filter(stores).count(), 8);
        let shifts = |i: &&InstrV2| {
            matches!(
                i,
                InstrV2::Binary {
                    op: BinOpV2::Shl,
                    ..
                }
            )
        };
        assert_eq!(f.blocks[0].instrs.iter().filter(shifts).count(), 0);
    }

    #[test]
    fn a_loop_that_never_goes_round_is_its_way_out() {
        let after = written(&fill(5, Ok(5)));
        assert_eq!(loops_left(&after), 0);
        let stores = |i: &&InstrV2| matches!(i, InstrV2::Store { .. });
        assert_eq!(
            after.functions[0].blocks[0]
                .instrs
                .iter()
                .filter(stores)
                .count(),
            0
        );
    }

    #[test]
    fn a_loop_an_argument_counts_stays() {
        let before = fill(0, Err(7));
        assert_eq!(written(&before), before);
    }

    #[test]
    fn a_loop_of_too_many_rounds_stays() {
        let before = fill(0, Ok(MAX_ROUNDS as u64));
        assert_eq!(written(&before), before);
        let after = written(&fill(1, Ok(MAX_ROUNDS as u64)));
        assert_eq!(loops_left(&after), 0);
    }

    #[test]
    fn a_pointer_stepped_to_its_end_counts_the_rounds() {
        // `for p in (base..base + 16).step_by(4) { sum += *p }`: neither end is a number.
        let mut b = Build::new();
        let base = b.op_const(BinOpV2::And, 1, 0x7C);
        let end = b.op_const(BinOpV2::Add, base, 16);
        let (head, at_head) = b.block(3);
        let (body, in_body) = b.block(3);
        let (after, at_end) = b.block(1);
        b.jump(head, &[0, base, end]);
        b.enter(head);
        let done = b.op(BinOpV2::Eq, at_head[1], at_head[2]);
        b.branch(done, (after, &at_head[..1]), (body, &at_head));
        b.enter(body);
        let word = b.word(in_body[1]);
        let sum = b.op(BinOpV2::Add, in_body[0], word);
        let next = b.op_const(BinOpV2::Add, in_body[1], 4);
        b.jump(head, &[sum, next, in_body[2]]);
        b.enter(after);
        b.ret(at_end[0]);
        let after = written(&b.module());
        assert_eq!(loops_left(&after), 0);
        let f = &after.functions[0];
        assert_eq!(f.blocks.len(), 1);
        let loads = |i: &&InstrV2| matches!(i, InstrV2::Load { .. });
        assert_eq!(f.blocks[0].instrs.iter().filter(loads).count(), 4);
    }

    #[test]
    fn a_way_out_early_is_kept_in_every_round() {
        // `for i in 0..4 { if mem[4 * i] & 7 == a { break } sum += i }`: the memory the test
        // runs on leaves in the second round when `a` is 1.
        let mut b = Build::new();
        let zero = b.konst(0);
        let (head, at_head) = b.block(3);
        let (body, in_body) = b.block(3);
        let (rest, in_rest) = b.block(3);
        let (after, at_end) = b.block(1);
        b.jump(head, &[0, zero, zero]);
        b.enter(head);
        let more = b.op_const(BinOpV2::LtU, at_head[1], 4);
        b.branch(more, (body, &at_head), (after, &at_head[2..]));
        b.enter(body);
        let addr = b.op_const(BinOpV2::Shl, in_body[1], 2);
        let word = b.word(addr);
        let low = b.op_const(BinOpV2::And, word, 7);
        let found = b.op(BinOpV2::Eq, low, in_body[0]);
        b.branch(found, (after, &in_body[2..]), (rest, &in_body));
        b.enter(rest);
        let sum = b.op(BinOpV2::Add, in_rest[2], in_rest[1]);
        let next = b.op_const(BinOpV2::Add, in_rest[1], 1);
        b.jump(head, &[in_rest[0], next, sum]);
        b.enter(after);
        b.ret(at_end[0]);
        let before = b.module();
        let after = written(&before);
        assert_eq!(loops_left(&after), 0);
        let branches = |b: &&BlockV2| matches!(b.term, TermV2::BrIf { .. });
        assert_eq!(after.functions[0].blocks.iter().filter(branches).count(), 4);
    }

    #[test]
    fn a_loop_in_a_loop_is_written_out_first() {
        // `for i in 0..3 { for j in 0..3 { mem[base + 4 * (i + j)] += a } }`
        let mut b = Build::new();
        let base = b.op_const(BinOpV2::And, 1, 0x3C);
        let zero = b.konst(0);
        let (outer, at_outer) = b.block(3);
        let (enter, entering) = b.block(3);
        let (inner, at_inner) = b.block(4);
        let (body, in_body) = b.block(4);
        let (next, in_next) = b.block(3);
        let (after, _) = b.block(0);
        b.jump(outer, &[0, base, zero]);
        b.enter(outer);
        let more = b.op_const(BinOpV2::LtU, at_outer[2], 3);
        b.branch(more, (enter, &at_outer), (after, &[]));
        b.enter(enter);
        let from = b.konst(0);
        b.jump(inner, &[entering[0], entering[1], entering[2], from]);
        b.enter(inner);
        let more = b.op_const(BinOpV2::LtU, at_inner[3], 3);
        b.branch(more, (body, &at_inner), (next, &at_inner[..3]));
        b.enter(body);
        let index = b.op(BinOpV2::Add, in_body[2], in_body[3]);
        let scaled = b.op_const(BinOpV2::Shl, index, 2);
        let element = b.op(BinOpV2::Add, in_body[1], scaled);
        let word = b.word(element);
        let sum = b.op(BinOpV2::Add, word, in_body[0]);
        b.store(element, sum);
        let step = b.op_const(BinOpV2::Add, in_body[3], 1);
        b.jump(inner, &[in_body[0], in_body[1], in_body[2], step]);
        b.enter(next);
        let step = b.op_const(BinOpV2::Add, in_next[2], 1);
        b.jump(outer, &[in_next[0], in_next[1], step]);
        b.enter(after);
        let done = b.konst(7);
        b.ret(done);
        let before = b.module();
        assert_eq!(loops_left(&before), 2);
        let after = written(&before);
        assert_eq!(loops_left(&after), 0);
        let stores = |i: &&InstrV2| matches!(i, InstrV2::Store { .. });
        let all = after.functions[0].blocks.iter().flat_map(|b| &b.instrs);
        assert_eq!(all.filter(stores).count(), 9);
    }

    /// A sum that indexes an array does in every round written out, from the copy the
    /// round has of the address.
    #[test]
    fn a_sum_that_indexes_does_in_each_round() {
        let mut b = Build::new();
        let first = b.konst(0);
        let (head, at_head) = b.block(3);
        let (after, at_end) = b.block(1);
        b.jump(head, &[0, 1, first]);
        b.enter(head);
        let base = b.op_const(BinOpV2::And, at_head[1], 0x30);
        let index = b.op(BinOpV2::Xor, at_head[0], at_head[2]);
        let index = b.op_const(BinOpV2::And, index, 12);
        let sum = b.op(BinOpV2::Add, base, index);
        let word = b.word(sum);
        let total = b.op(BinOpV2::Add, at_head[0], word);
        let next = b.op_const(BinOpV2::Add, at_head[2], 1);
        let more = b.op_const(BinOpV2::LtU, next, 3);
        b.branch(more, (head, &[total, at_head[1], next]), (after, &[total]));
        b.enter(after);
        b.ret(at_end[0]);
        let before = b.module();
        written(&before);

        let indexed = Indexed {
            sum,
            base,
            array: (0, 16),
            stride: 4,
        };
        let mut info = StackInfo {
            indexed: vec![indexed],
            ..StackInfo::default()
        };
        let mut f = before.functions[0].clone();
        assert!(write_out_loops(&mut f, &mut info));
        assert_eq!(info.indexed.len(), 4);
        for copy in &info.indexed[1..] {
            assert_eq!((copy.array, copy.stride), (indexed.array, indexed.stride));
            let made = f
                .blocks
                .iter()
                .flat_map(|b| &b.instrs)
                .find_map(|i| match *i {
                    InstrV2::Binary { dst, op, lhs, .. } if dst == copy.sum => Some((op, lhs)),
                    _ => None,
                });
            assert_eq!(made, Some((BinOpV2::Add, copy.base)));
            assert_ne!((copy.sum, copy.base), (sum, base));
        }
    }

    #[test]
    fn block_zero_entry_is_not_assumed_from_its_back_edge() {
        // B0(p0, p1) -> B1(p0, p1); B1 is an inner loop with back-edge B2 -> B1;
        // B3 is the outer latch jumping back to B0(0, 1) when p0 == 0.
        let mut b = Build::new();
        let (inner, at_inner) = b.block(2);
        let (step, in_step) = b.block(2);
        let (latch, at_latch) = b.block(1);
        let (done, at_done) = b.block(1);
        b.jump(inner, &[0, 1]);
        b.enter(inner);
        let same = b.op(BinOpV2::Eq, at_inner[0], at_inner[1]);
        b.branch(same, (latch, &[at_inner[0]]), (step, &at_inner));
        b.enter(step);
        let next = b.op_const(BinOpV2::Add, in_step[0], 1);
        b.jump(inner, &[next, in_step[1]]);
        b.enter(latch);
        let c0 = b.konst(0);
        let c1 = b.konst(1);
        let again = b.op(BinOpV2::Eq, at_latch[0], c0);
        b.branch(again, (0, &[c0, c1]), (done, &[at_latch[0]]));
        b.enter(done);
        b.ret(at_done[0]);
        let before = b.module();
        assert!(validate_v2_module(&before));
        let mut after = before.clone();
        write_out_loops(&mut after.functions[0], &mut StackInfo::default());
        assert!(validate_v2_module(&after));
        let mem = vec![0u8; MEM as usize];
        let run = |m: &ModuleV2| eval_v2_module(m, 0, &[5, 5], &mem, 10_000).unwrap().value;
        assert_eq!(run(&after), run(&before));
    }

    #[test]
    fn unmasked_narrow_const_is_masked_before_branching() {
        let mut b = Build::new();
        let cond = b.types.len() as u32;
        b.types.push(magnetite_ir_v2::IntTy::U8);
        b.blocks[0].instrs.push(InstrV2::Const {
            dst: cond,
            ty: magnetite_ir_v2::IntTy::U8,
            val: 0x100,
        });
        let zero = b.konst(0);
        let (head, at_head) = b.block(2);
        let (body, in_body) = b.block(2);
        let (done, at_done) = b.block(1);
        b.blocks[head as usize].params[0] = cond_param(&mut b.types);
        let head_cond = b.blocks[head as usize].params[0];
        let head_i = at_head[1];
        b.blocks[body as usize].params[0] = cond_param(&mut b.types);
        let body_cond = b.blocks[body as usize].params[0];
        let body_i = in_body[1];
        b.jump(head, &[cond, zero]);
        b.enter(head);
        let early = b.konst(100);
        b.branch(
            head_cond,
            (done, &[early]),
            (body, &[head_cond, head_i]),
        );
        b.enter(body);
        let more = b.op_const(BinOpV2::LtU, body_i, 1);
        let next = b.op_const(BinOpV2::Add, body_i, 1);
        let late = b.konst(200);
        b.branch(more, (head, &[body_cond, next]), (done, &[late]));
        b.enter(done);
        b.ret(at_done[0]);

        fn cond_param(types: &mut Vec<magnetite_ir_v2::IntTy>) -> u32 {
            types.push(magnetite_ir_v2::IntTy::U8);
            types.len() as u32 - 1
        }
        let before = b.module();
        let after = written(&before);
        assert_eq!(loops_left(&after), 0);
    }
}
