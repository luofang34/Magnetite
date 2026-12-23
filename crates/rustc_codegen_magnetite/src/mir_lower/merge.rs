//! Entry wrappers folded into the bodies behind them.
//!
//! A public function that needs a stack or static data is lowered as a body, which calls
//! inside the module reach, and a wrapper that sets either up and calls the body. Where
//! nothing else calls the body, the two are one function here, and a call from outside the
//! module pays for one frame instead of two.

use magnetite_ir_v2::{BlockV2, FunctionV2, InstrV2, IntTy, TermV2};

/// `instr` with every value moved up by `by`.
fn shift_instr(instr: &InstrV2, by: u32) -> InstrV2 {
    let mut instr = instr.clone();
    match &mut instr {
        InstrV2::Const { dst, .. } => *dst += by,
        InstrV2::Copy { dst, src }
        | InstrV2::Cast { dst, src, .. }
        | InstrV2::Load { dst, addr: src, .. } => {
            *dst += by;
            *src += by;
        }
        InstrV2::Binary { dst, lhs, rhs, .. } => {
            *dst += by;
            *lhs += by;
            *rhs += by;
        }
        InstrV2::Store { addr, val, .. } => {
            *addr += by;
            *val += by;
        }
        InstrV2::Call { dst, args, .. } => {
            *dst += by;
            args.iter_mut().for_each(|a| *a += by);
        }
    }
    instr
}

/// `term` with every value moved up by `by`, and every block by one.
fn shift_term(term: &TermV2, by: u32) -> TermV2 {
    let mut term = term.clone();
    match &mut term {
        TermV2::Jump { target, args } => {
            *target += 1;
            args.iter_mut().for_each(|a| *a += by);
        }
        TermV2::BrIf {
            cond,
            then_target,
            then_args,
            else_target,
            else_args,
        } => {
            *cond += by;
            *then_target += 1;
            *else_target += 1;
            then_args.iter_mut().chain(else_args).for_each(|a| *a += by);
        }
        TermV2::Return { val } => *val += by,
        TermV2::Trap => {}
    }
    term
}

/// `wrapper` with the blocks of `body` in place of its call of function `body_idx`, if that
/// call is all the wrapper ends in.
fn fold(wrapper: &FunctionV2, body: &FunctionV2, body_idx: u32) -> Option<FunctionV2> {
    let [block] = &wrapper.blocks[..] else {
        return None;
    };
    let (InstrV2::Call { dst, callee, args }, before) = block.instrs.split_last()? else {
        return None;
    };
    if *callee != body_idx || block.term != (TermV2::Return { val: *dst }) {
        return None;
    }
    let by = wrapper.value_types.len() as u32;
    let mut value_types = wrapper.value_types.clone();
    value_types.extend(&body.value_types);
    let mut blocks = vec![BlockV2 {
        params: block.params.clone(),
        instrs: before.to_vec(),
        term: TermV2::Jump {
            target: 1,
            args: args.clone(),
        },
    }];
    blocks.extend(body.blocks.iter().map(|b| BlockV2 {
        params: b.params.iter().map(|p| p + by).collect(),
        instrs: b.instrs.iter().map(|i| shift_instr(i, by)).collect(),
        term: shift_term(&b.term, by),
    }));
    Some(FunctionV2 {
        name: wrapper.name.clone(),
        value_types,
        param_count: wrapper.param_count,
        ret_ty: wrapper.ret_ty,
        blocks,
    })
}

fn callees(f: &mut FunctionV2) -> impl Iterator<Item = &mut u32> {
    let instrs = f.blocks.iter_mut().flat_map(|b| &mut b.instrs);
    instrs.filter_map(|i| match i {
        InstrV2::Call { callee, .. } => Some(callee),
        _ => None,
    })
}

/// Fold each `(wrapper, body)` pair of function indices whose body nothing else calls, and
/// drop the body from the module's functions and from the tables that run beside them.
pub(super) fn fold_wrappers(
    pairs: &[(usize, usize)],
    functions: &mut Vec<FunctionV2>,
    names: &mut Vec<String>,
    param_types: &mut Vec<Vec<IntTy>>,
    ret_types: &mut Vec<IntTy>,
) {
    let mut callers = vec![0u32; functions.len()];
    for f in functions.iter_mut() {
        callees(f).for_each(|c| callers[*c as usize] += 1);
    }
    let mut dropped = vec![false; functions.len()];
    for &(wrapper, body) in pairs {
        if callers[body] != 1 {
            continue;
        }
        if let Some(folded) = fold(&functions[wrapper], &functions[body], body as u32) {
            functions[wrapper] = folded;
            dropped[body] = true;
        }
    }

    drop_functions(&dropped, functions, names, param_types, ret_types);
}

/// Drops the functions marked in `dropped` from the module's functions and from the tables
/// that run beside them, and renumbers the calls of those that stay.
pub(super) fn drop_functions(
    dropped: &[bool],
    functions: &mut Vec<FunctionV2>,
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
    retain(names, dropped);
    retain(param_types, dropped);
    retain(ret_types, dropped);
    for f in functions.iter_mut() {
        callees(f).for_each(|c| *c = new_index[*c as usize]);
    }
}
