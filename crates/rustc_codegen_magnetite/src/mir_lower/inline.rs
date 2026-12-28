//! Calls replaced by the bodies they call.
//!
//! A call costs a frame on either side of it, and the lowering leaves many small
//! functions: an accessor, a closure, a generated dispatcher, the function behind a
//! public one. The body of a small function that does not call itself takes the place of
//! each call of it, and so does the body of any such function that is called once.
//!
//! A block sees only its own values, so a call inside a block splits it where the body
//! has several blocks: the values the rest of the block reads become parameters of every
//! block of the body, which hands them on, and of the block that holds the rest.

use std::collections::HashMap;

use magnetite_ir_v2::{BlockV2, FunctionV2, InstrV2, IntTy, TermV2};

use super::frame::{takes_sp, StackInfo};

/// Instructions up to which a function is small: its body replaces every call of it.
const SMALL: usize = 24;

/// Values of the caller that a body of several blocks may hand on to the rest of the
/// calling block. Each is one more parameter of every block of the body.
const MAX_CARRIED: usize = 12;

/// Instructions past which a function takes no more bodies in.
const MAX_GROWN: usize = 4096;

/// `instr` with `map` applied to every value it names.
pub(super) fn map_instr(instr: &InstrV2, map: &impl Fn(u32) -> u32) -> InstrV2 {
    let mut instr = instr.clone();
    match &mut instr {
        InstrV2::Const { dst, .. } => *dst = map(*dst),
        InstrV2::Copy { dst, src }
        | InstrV2::Cast { dst, src, .. }
        | InstrV2::Load { dst, addr: src, .. } => {
            *dst = map(*dst);
            *src = map(*src);
        }
        InstrV2::Binary { dst, lhs, rhs, .. } => {
            *dst = map(*dst);
            *lhs = map(*lhs);
            *rhs = map(*rhs);
        }
        InstrV2::Store { addr, val, .. } => {
            *addr = map(*addr);
            *val = map(*val);
        }
        InstrV2::Call { dst, args, .. } => {
            *dst = map(*dst);
            args.iter_mut().for_each(|a| *a = map(*a));
        }
    }
    instr
}

/// `term` with `map` applied to every value it names and `block` to every block.
pub(super) fn map_term(
    term: &TermV2,
    map: &impl Fn(u32) -> u32,
    block: &impl Fn(u32) -> u32,
) -> TermV2 {
    let mut term = term.clone();
    match &mut term {
        TermV2::Jump { target, args } => {
            *target = block(*target);
            args.iter_mut().for_each(|a| *a = map(*a));
        }
        TermV2::BrIf {
            cond,
            then_target,
            then_args,
            else_target,
            else_args,
        } => {
            *cond = map(*cond);
            *then_target = block(*then_target);
            *else_target = block(*else_target);
            then_args
                .iter_mut()
                .chain(else_args)
                .for_each(|a| *a = map(*a));
        }
        TermV2::Return { val } => *val = map(*val),
        TermV2::Trap => {}
    }
    term
}

/// The value `instr` defines.
fn defined(instr: &InstrV2) -> Option<u32> {
    match instr {
        InstrV2::Const { dst, .. }
        | InstrV2::Copy { dst, .. }
        | InstrV2::Cast { dst, .. }
        | InstrV2::Load { dst, .. }
        | InstrV2::Binary { dst, .. }
        | InstrV2::Call { dst, .. } => Some(*dst),
        InstrV2::Store { .. } => None,
    }
}

/// The values `instr` reads.
pub(super) fn read_by(instr: &InstrV2) -> Vec<u32> {
    match instr {
        InstrV2::Const { .. } => Vec::new(),
        InstrV2::Copy { src, .. } | InstrV2::Cast { src, .. } | InstrV2::Load { addr: src, .. } => {
            vec![*src]
        }
        InstrV2::Binary { lhs, rhs, .. } => vec![*lhs, *rhs],
        InstrV2::Store { addr, val, .. } => vec![*addr, *val],
        InstrV2::Call { args, .. } => args.clone(),
    }
}

/// The values `term` reads.
pub(super) fn read_at_end(term: &TermV2) -> Vec<u32> {
    match term {
        TermV2::Jump { args, .. } => args.clone(),
        TermV2::BrIf {
            cond,
            then_args,
            else_args,
            ..
        } => {
            let args = then_args.iter().chain(else_args);
            [*cond].into_iter().chain(args.copied()).collect()
        }
        TermV2::Return { val } => vec![*val],
        TermV2::Trap => Vec::new(),
    }
}

/// The blocks `term` goes on to.
pub(super) fn targets(term: &TermV2) -> Vec<u32> {
    match term {
        TermV2::Jump { target, .. } => vec![*target],
        TermV2::BrIf {
            then_target,
            else_target,
            ..
        } => vec![*then_target, *else_target],
        TermV2::Return { .. } | TermV2::Trap => Vec::new(),
    }
}

/// Joins every block to the only block that jumps to it, and drops the blocks nothing
/// reaches: the body of a function is then as few blocks as its branches need.
pub(super) fn join_blocks(f: &mut FunctionV2, info: &mut StackInfo) {
    let count = f.blocks.len();
    // Which blocks the entry reaches, and how many of their ends go to each block.
    let survey = |f: &FunctionV2| {
        let (mut reached, mut ends) = (vec![false; count], vec![0u32; count]);
        let mut pending = vec![0usize];
        reached[0] = true;
        while let Some(at) = pending.pop() {
            for target in targets(&f.blocks[at].term) {
                ends[target as usize] += 1;
                if !std::mem::replace(&mut reached[target as usize], true) {
                    pending.push(target as usize);
                }
            }
        }
        (reached, ends)
    };
    let (mut reached, ends) = survey(f);
    for at in 0..count {
        // Each block it takes in may end in a jump to the next.
        while reached[at] {
            let TermV2::Jump { target, args } = &f.blocks[at].term else {
                break;
            };
            let (target, args) = (*target as usize, args.clone());
            if target == 0 || target == at || ends[target] != 1 {
                break;
            }
            reached[target] = false;
            let joined = std::mem::replace(
                &mut f.blocks[target],
                BlockV2 {
                    params: Vec::new(),
                    instrs: Vec::new(),
                    term: TermV2::Trap,
                },
            );
            let given: HashMap<u32, u32> = joined.params.iter().copied().zip(args).collect();
            let map = |v: u32| *given.get(&v).unwrap_or(&v);
            let instrs = joined.instrs.iter().map(|i| map_instr(i, &map));
            f.blocks[at].instrs.extend(instrs);
            f.blocks[at].term = map_term(&joined.term, &map, &|b| b);
            info.rename(&map);
        }
    }
    let mut new_index = Vec::with_capacity(count);
    let mut kept = 0u32;
    for &stays in &reached {
        new_index.push(kept);
        kept += u32::from(stays);
    }
    let mut stays = reached.iter();
    f.blocks.retain(|_| *stays.next().unwrap());
    for block in &mut f.blocks {
        block.term = map_term(&block.term, &|v| v, &|b| new_index[b as usize]);
    }
}

fn size(f: &FunctionV2) -> usize {
    f.blocks.iter().map(|b| b.instrs.len()).sum()
}

/// Whether a block of `f` goes back to itself or to a block before it. A function
/// without such an end has no loop.
fn goes_back(f: &FunctionV2) -> bool {
    let mut blocks = f.blocks.iter().enumerate();
    blocks.any(|(at, b)| targets(&b.term).iter().any(|t| *t as usize <= at))
}

/// Replaces instruction `at` of block `block` of `caller`, a call of `callee`, by the body
/// of `callee`. Returns the block and the instruction at which what followed the call now
/// starts, or `None`, with `caller` as it was, where the body cannot go there.
fn inline_at(
    (caller, info): (&mut FunctionV2, &mut StackInfo),
    block: usize,
    at: usize,
    (callee, callee_info): (&FunctionV2, &StackInfo),
) -> Option<(usize, usize)> {
    let InstrV2::Call { dst, args, .. } = caller.blocks[block].instrs[at].clone() else {
        return None;
    };
    // The values of the body come after those of the caller.
    let base = caller.value_types.len() as u32;
    let straight = match &callee.blocks[..] {
        [body] if matches!(body.term, TermV2::Return { .. } | TermV2::Trap) => Some(body),
        _ => None,
    };
    if let Some(body) = straight {
        let given: HashMap<u32, u32> = body.params.iter().copied().zip(args).collect();
        let map = |v: u32| *given.get(&v).unwrap_or(&(base + v));
        let inlined: Vec<InstrV2> = body.instrs.iter().map(|i| map_instr(i, &map)).collect();
        let calling = &mut caller.blocks[block];
        let rest = calling.instrs.split_off(at + 1);
        calling.instrs.pop();
        calling.instrs.extend(inlined);
        let resumes = calling.instrs.len();
        if let TermV2::Return { val } = body.term {
            // What the call returned is the value the body ends in.
            let result = map(val);
            let dst_map = |v: u32| if v == dst { result } else { v };
            calling
                .instrs
                .extend(rest.iter().map(|i| map_instr(i, &dst_map)));
            calling.term = map_term(&calling.term, &dst_map, &|b| b);
            info.rename(&dst_map);
        } else {
            calling.term = TermV2::Trap;
        }
        caller.value_types.extend(&callee.value_types);
        info.take_in(callee_info, &map);
        return Some((block, resumes));
    }

    // The values of the calling block that what follows the call reads.
    let calling = &caller.blocks[block];
    let before = calling.instrs[..at].iter().filter_map(defined);
    let known: Vec<u32> = calling.params.iter().copied().chain(before).collect();
    let after = calling.instrs[at + 1..].iter().flat_map(read_by);
    let after: Vec<u32> = after.chain(read_at_end(&calling.term)).collect();
    let carried: Vec<u32> = known.into_iter().filter(|v| after.contains(v)).collect();
    if carried.len() > MAX_CARRIED {
        return None;
    }
    // A call a block ends in, whose result the caller returns, needs no rest of the block.
    let last = calling.instrs.len() == at + 1 && calling.term == (TermV2::Return { val: dst });
    caller.value_types.extend(&callee.value_types);
    // Every block that takes them as parameters has its own values for them.
    let handed_on = |caller: &mut FunctionV2| -> Vec<u32> {
        let first = caller.value_types.len() as u32;
        let types: Vec<IntTy> = carried
            .iter()
            .map(|v| caller.value_types[*v as usize])
            .collect();
        caller.value_types.extend(types);
        (first..first + carried.len() as u32).collect()
    };
    // The blocks of the body follow the calling block, and the rest of it follows them.
    let inserted = callee.blocks.len() + usize::from(!last);
    let moved = |b: u32| {
        if b as usize > block {
            b + inserted as u32
        } else {
            b
        }
    };
    let first = block as u32 + 1;
    let rest_at = first + callee.blocks.len() as u32;
    let in_body = |v: u32| base + v;
    let mut blocks = Vec::with_capacity(inserted);
    for body in &callee.blocks {
        let own = handed_on(caller);
        let with_own = |args: &[u32]| own.iter().chain(args).copied().collect::<Vec<u32>>();
        let term = match map_term(&body.term, &in_body, &|b| first + b) {
            TermV2::Jump { target, args } => TermV2::Jump {
                target,
                args: with_own(&args),
            },
            TermV2::BrIf {
                cond,
                then_target,
                then_args,
                else_target,
                else_args,
            } => TermV2::BrIf {
                cond,
                then_target,
                then_args: with_own(&then_args),
                else_target,
                else_args: with_own(&else_args),
            },
            TermV2::Return { val } if last => TermV2::Return { val },
            TermV2::Return { val } => TermV2::Jump {
                target: rest_at,
                args: with_own(&[val]),
            },
            TermV2::Trap => TermV2::Trap,
        };
        let params: Vec<u32> = body.params.iter().map(|p| in_body(*p)).collect();
        blocks.push(BlockV2 {
            params: with_own(&params),
            instrs: body.instrs.iter().map(|i| map_instr(i, &in_body)).collect(),
            term,
        });
    }
    let calling = &mut caller.blocks[block];
    let rest = calling.instrs.split_off(at + 1);
    calling.instrs.pop();
    let entry = TermV2::Jump {
        target: first,
        args: carried.iter().copied().chain(args).collect(),
    };
    let term = std::mem::replace(&mut calling.term, entry);
    // The ends written above name the blocks as they will be numbered; those already
    // there, and the end of the rest, name them as they were.
    for (index, existing) in caller.blocks.iter_mut().enumerate() {
        if index != block {
            existing.term = map_term(&existing.term, &|v| v, &moved);
        }
    }
    if !last {
        let own = handed_on(caller);
        let renamed: HashMap<u32, u32> = carried.iter().copied().zip(own.iter().copied()).collect();
        let map = |v: u32| *renamed.get(&v).unwrap_or(&v);
        blocks.push(BlockV2 {
            params: own.into_iter().chain([dst]).collect(),
            instrs: rest.iter().map(|i| map_instr(i, &map)).collect(),
            term: map_term(&term, &map, &moved),
        });
        info.rename(&map);
    }
    caller.blocks.splice(block + 1..block + 1, blocks);
    info.take_in(callee_info, &in_body);
    Some((rest_at as usize, 0))
}

/// The functions `f` calls, once for each call.
fn callees(f: &FunctionV2) -> impl Iterator<Item = u32> + '_ {
    let instrs = f.blocks.iter().flat_map(|b| &b.instrs);
    instrs.filter_map(|i| match i {
        InstrV2::Call { callee, .. } => Some(*callee),
        _ => None,
    })
}

/// The functions in an order that has each after the functions it calls, as far as
/// calls that go around in a circle allow, and whether each can reach itself by calls.
fn bottom_up(functions: &[FunctionV2]) -> (Vec<usize>, Vec<bool>) {
    let calls: Vec<Vec<usize>> = functions
        .iter()
        .map(|f| callees(f).map(|c| c as usize).collect())
        .collect();
    let mut order = Vec::with_capacity(functions.len());
    let mut seen = vec![false; functions.len()];
    for start in 0..functions.len() {
        if std::mem::replace(&mut seen[start], true) {
            continue;
        }
        // Depth first without recursion: a function, and the next of its calls to follow.
        let mut path = vec![(start, 0)];
        while let Some((f, next)) = path.last_mut() {
            let (f, next) = (*f, std::mem::replace(next, *next + 1));
            match calls[f].get(next) {
                Some(&callee) => {
                    if !std::mem::replace(&mut seen[callee], true) {
                        path.push((callee, 0));
                    }
                }
                None => {
                    order.push(f);
                    path.pop();
                }
            }
        }
    }
    let circular = (0..functions.len()).map(|f| {
        let mut reached = vec![false; functions.len()];
        let mut pending = calls[f].clone();
        while let Some(at) = pending.pop() {
            if at == f {
                return true;
            }
            if !std::mem::replace(&mut reached[at], true) {
                pending.extend(&calls[at]);
            }
        }
        false
    });
    let circular = circular.collect();
    (order, circular)
}

/// Whether the calls of a function are replaced by its body.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Policy {
    /// Where the body is small or the call is the only one, and the function has no loop.
    Sized,
    /// Wherever the body can go.
    #[cfg(test)]
    Always,
}

/// Replaces calls of the functions marked in `may` by the bodies they call, by `policy`,
/// and joins the blocks of every function. Returns which functions nothing calls any
/// more, other than those `kept`.
pub(super) fn inline_calls(
    functions: &mut [FunctionV2],
    stack: &mut [StackInfo],
    kept: &[bool],
    may: &[bool],
    policy: Policy,
) -> Vec<bool> {
    let (order, circular) = bottom_up(functions);
    let mut call_count = vec![0usize; functions.len()];
    for f in functions.iter() {
        callees(f).for_each(|c| call_count[c as usize] += 1);
    }
    for &index in &order {
        join_blocks(&mut functions[index], &mut stack[index]);
        let mut caller = functions[index].clone();
        let mut info = stack[index].clone();
        let (mut block, mut at) = (0, 0);
        while block < caller.blocks.len() {
            let Some(instr) = caller.blocks[block].instrs.get(at) else {
                (block, at) = (block + 1, 0);
                continue;
            };
            let target = match instr {
                InstrV2::Call { callee, .. } => Some(*callee as usize),
                _ => None,
            };
            // A function earlier in the order has taken its own bodies in already. One
            // that starts its own stack is not for another function to run on.
            let fits_stack =
                |t: &usize| stack[*t].root.is_none() || takes_sp(&functions[*t], &stack[*t]);
            let body = target.filter(|t| may[*t] && *t != index && !circular[*t] && fits_stack(t));
            let body = body
                .map(|t| (t, &functions[t]))
                .filter(|(t, body)| match policy {
                    Policy::Sized => {
                        let only_call = call_count[*t] == 1 && !kept[*t];
                        let fits = size(&caller) + size(body) <= MAX_GROWN;
                        fits && (only_call || (size(body) <= SMALL && !goes_back(body)))
                    }
                    #[cfg(test)]
                    Policy::Always => true,
                });
            let resumed = body.and_then(|(t, body)| {
                inline_at((&mut caller, &mut info), block, at, (body, &stack[t]))
            });
            (block, at) = resumed.unwrap_or((block, at + 1));
        }
        join_blocks(&mut caller, &mut info);
        functions[index] = caller;
        stack[index] = info;
    }
    // What is still called, from a function that stays.
    let mut stays = kept.to_vec();
    let mut pending: Vec<usize> = (0..functions.len()).filter(|f| kept[*f]).collect();
    while let Some(f) = pending.pop() {
        for callee in callees(&functions[f]) {
            if !std::mem::replace(&mut stays[callee as usize], true) {
                pending.push(callee as usize);
            }
        }
    }
    stays.iter().map(|stays| !stays).collect()
}

/// Drops the functions marked in `dropped` from the module's functions and from the tables
/// that run beside them, and renumbers the calls of those that stay.
pub(super) fn drop_functions(
    dropped: &[bool],
    functions: &mut Vec<FunctionV2>,
    stack: &mut Vec<StackInfo>,
    names: &mut Vec<String>,
    param_types: &mut Vec<Vec<IntTy>>,
    ret_types: &mut Vec<IntTy>,
) {
    let mut new_index = Vec::with_capacity(functions.len());
    let mut kept = 0u32;
    for &gone in dropped {
        new_index.push(kept);
        kept += u32::from(!gone);
    }
    fn retain<T>(items: &mut Vec<T>, dropped: &[bool]) {
        let mut gone = dropped.iter();
        items.retain(|_| !*gone.next().unwrap());
    }
    retain(functions, dropped);
    retain(stack, dropped);
    retain(names, dropped);
    retain(param_types, dropped);
    retain(ret_types, dropped);
    for instr in functions
        .iter_mut()
        .flat_map(|f| &mut f.blocks)
        .flat_map(|b| &mut b.instrs)
    {
        if let InstrV2::Call { callee, .. } = instr {
            *callee = new_index[*callee as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arith_helpers::{ArithHelpers, ArithKind};
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, BinOpV2, ModuleV2, MINI_IR_V2_FEATURE_TRAP,
        MINI_IR_V2_VERSION,
    };

    const U32: IntTy = IntTy::U32;

    fn binary(dst: u32, op: BinOpV2, lhs: u32, rhs: u32) -> InstrV2 {
        InstrV2::Binary {
            dst,
            op,
            op_ty: U32,
            lhs,
            rhs,
        }
    }

    fn call(dst: u32, callee: u32, args: &[u32]) -> InstrV2 {
        InstrV2::Call {
            dst,
            callee,
            args: args.to_vec(),
        }
    }

    fn function(params: u32, values: u32, blocks: Vec<BlockV2>) -> FunctionV2 {
        FunctionV2 {
            name: b"f".to_vec(),
            value_types: vec![U32; values as usize],
            param_count: params,
            ret_ty: U32,
            blocks,
        }
    }

    /// `(a, b) -> a * b + (a / (b | 1)) - a % (b | 1)`, by three loops, with a value of
    /// its own read on both sides of each call. Functions 1 to 3 are the loops.
    fn caller() -> FunctionV2 {
        let instrs = vec![
            InstrV2::Const {
                dst: 2,
                ty: U32,
                val: 1,
            },
            binary(3, BinOpV2::Or, 1, 2),
            binary(4, BinOpV2::Xor, 0, 1),
            call(5, 1, &[0, 1]),
            binary(6, BinOpV2::Add, 5, 4),
            call(7, 2, &[0, 3]),
            binary(8, BinOpV2::Add, 6, 7),
            call(9, 3, &[0, 3]),
            binary(10, BinOpV2::Sub, 8, 9),
            binary(11, BinOpV2::Xor, 10, 4),
            call(12, 4, &[11, 6]),
        ];
        let block = BlockV2 {
            params: vec![0, 1],
            instrs,
            term: TermV2::Return { val: 12 },
        };
        function(2, 13, vec![block])
    }

    /// `(a, b) -> a < b ? a - b : twice(a) + b`, in three blocks. Function 5 is `twice`.
    fn branching() -> FunctionV2 {
        let entry = BlockV2 {
            params: vec![0, 1],
            instrs: vec![binary(2, BinOpV2::LtU, 0, 1)],
            term: TermV2::BrIf {
                cond: 2,
                then_target: 1,
                then_args: vec![0, 1],
                else_target: 2,
                else_args: vec![1, 0],
            },
        };
        let below = BlockV2 {
            params: vec![3, 4],
            instrs: vec![binary(5, BinOpV2::Sub, 3, 4)],
            term: TermV2::Return { val: 5 },
        };
        let above = BlockV2 {
            params: vec![6, 7],
            instrs: vec![call(8, 5, &[7]), binary(9, BinOpV2::Add, 8, 6)],
            term: TermV2::Return { val: 9 },
        };
        function(2, 10, vec![entry, below, above])
    }

    /// `a -> a + a`, in one block.
    fn twice() -> FunctionV2 {
        let block = BlockV2 {
            params: vec![0],
            instrs: vec![binary(1, BinOpV2::Add, 0, 0)],
            term: TermV2::Return { val: 1 },
        };
        function(1, 2, vec![block])
    }

    fn module() -> ModuleV2 {
        let mut helpers = ArithHelpers::new(1);
        for kind in [ArithKind::Mul, ArithKind::UDiv, ArithKind::URem] {
            helpers.get_or_insert(kind, 32);
        }
        let (helpers, ..) = helpers.finish();
        let mut functions = vec![caller()];
        functions.extend(helpers);
        functions.extend([branching(), twice()]);
        ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: MINI_IR_V2_FEATURE_TRAP,
            mem_size: 0,
            entry_func: 0,
            functions,
        }
    }

    fn run(module: &ModuleV2, args: &[u32]) -> u64 {
        let args: Vec<u64> = args.iter().map(|a| u64::from(*a)).collect();
        let outcome = eval_v2_module(module, 0, &args, &[], 100_000);
        outcome.expect("the function returns").value
    }

    #[test]
    fn a_function_computes_the_same_with_its_calls_replaced() {
        let before = module();
        assert!(validate_v2_module(&before));
        for policy in [Policy::Sized, Policy::Always] {
            let mut after = before.clone();
            let kept = [true, true, true, true, false, false];
            let mut stack = vec![StackInfo::default(); kept.len()];
            let may = vec![true; kept.len()];
            let dropped = inline_calls(&mut after.functions, &mut stack, &kept, &may, policy);
            assert!(validate_v2_module(&after));
            assert_eq!(dropped, [false, false, false, false, true, true]);
            // The loops stay calls, unless asked for: they are neither small and
            // straight nor called once by nothing but this function.
            let calls = callees(&after.functions[0]).count();
            assert_eq!(calls, if policy == Policy::Sized { 3 } else { 0 });
            let values = [
                0u32,
                1,
                2,
                3,
                7,
                10,
                255,
                1000,
                65_537,
                0x8000_0000,
                u32::MAX,
            ];
            for a in values {
                for b in values {
                    assert_eq!(run(&after, &[a, b]), run(&before, &[a, b]), "({a}, {b})");
                }
            }
        }
    }

    #[test]
    fn a_function_that_calls_itself_stays_a_call() {
        // `a -> a == 0 ? 0 : self(a - 1) + twice(a)`, with `twice` as function 1.
        let entry = BlockV2 {
            params: vec![0],
            instrs: vec![
                InstrV2::Const {
                    dst: 1,
                    ty: U32,
                    val: 0,
                },
                binary(2, BinOpV2::Eq, 0, 1),
            ],
            term: TermV2::BrIf {
                cond: 2,
                then_target: 1,
                then_args: vec![1],
                else_target: 2,
                else_args: vec![0],
            },
        };
        let done = BlockV2 {
            params: vec![3],
            instrs: Vec::new(),
            term: TermV2::Return { val: 3 },
        };
        let again = BlockV2 {
            params: vec![4],
            instrs: vec![
                InstrV2::Const {
                    dst: 5,
                    ty: U32,
                    val: 1,
                },
                binary(6, BinOpV2::Sub, 4, 5),
                call(7, 0, &[6]),
                call(8, 1, &[4]),
                binary(9, BinOpV2::Add, 7, 8),
            ],
            term: TermV2::Return { val: 9 },
        };
        let mut module = module();
        module.functions = vec![function(1, 10, vec![entry, done, again]), twice()];
        let before = module.clone();
        let mut stack = vec![StackInfo::default(); 2];
        let kept = [true, false];
        let dropped = inline_calls(
            &mut module.functions,
            &mut stack,
            &kept,
            &vec![true; kept.len()],
            Policy::Always,
        );
        assert!(validate_v2_module(&module));
        assert_eq!(dropped, [false, true]);
        assert_eq!(callees(&module.functions[0]).collect::<Vec<_>>(), [0]);
        for a in 0..20 {
            assert_eq!(run(&module, &[a]), run(&before, &[a]));
            assert_eq!(run(&module, &[a]), u64::from(a * (a + 1)));
        }
    }
}
