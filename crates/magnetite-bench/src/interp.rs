//! Iterative `MiniIR v2` reference interpreter.
//!
//! `magnetite_ir_v2::eval_v2_module` is written in the recursive style its Lean extraction
//! needs, so its native stack grows with every executed block. Benchmark inputs run for
//! millions of blocks; this loop-based evaluator reuses the reference crate's operator
//! semantics (`eval_binop_v2`, `eval_cast_v2`, `mask_val`, `sext_to_u64`) and is checked
//! against `eval_v2_module` itself on short runs by `tests/gap.rs`.

use magnetite_ir_v2::{
    eval_binop_v2, eval_cast_v2, mask_val, sext_to_u64, FunctionV2, InstrV2, MemWidth, ModuleV2,
    TermV2,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterpError {
    Trapped,
    MemoryFault,
    StepLimit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterpOutcome {
    pub value: u64,
    pub mem: Vec<u8>,
    /// Executed blocks plus function entries: the quantity `eval_v2_module` charges as fuel.
    pub fuel_used: u64,
}

fn load(mem: &[u8], addr: u32, width: MemWidth) -> Result<u64, InterpError> {
    let n = width.bytes() as usize;
    let a = addr as usize;
    if addr % width.bytes() != 0 || n > mem.len() || a > mem.len() - n {
        return Err(InterpError::MemoryFault);
    }
    let mut acc = 0u64;
    for i in 0..n {
        acc |= u64::from(mem[a + i]) << (8 * i);
    }
    Ok(acc)
}

fn store(mem: &mut [u8], addr: u32, width: MemWidth, val: u64) -> Result<(), InterpError> {
    let n = width.bytes() as usize;
    let a = addr as usize;
    if addr % width.bytes() != 0 || n > mem.len() || a > mem.len() - n {
        return Err(InterpError::MemoryFault);
    }
    for i in 0..n {
        mem[a + i] = (val >> (8 * i)) as u8;
    }
    Ok(())
}

struct Frame<'m> {
    f: &'m FunctionV2,
    env: Vec<u64>,
    block: usize,
    /// Index of the next instruction to execute in `block`.
    pc: usize,
    /// Destination value in the caller for this frame's return value.
    ret_dst: u32,
}

fn enter<'m>(f: &'m FunctionV2, args: &[u64], ret_dst: u32) -> Frame<'m> {
    let mut env = vec![0u64; f.value_types.len()];
    for (&p, &a) in f.blocks[0].params.iter().zip(args) {
        env[p as usize] = mask_val(f.value_types[p as usize], a);
    }
    Frame {
        f,
        env,
        block: 0,
        pc: 0,
        ret_dst,
    }
}

/// Evaluate `m.functions[func]` on `args` over `init_mem`, for at most `max_fuel` fuel.
pub fn interp(
    m: &ModuleV2,
    func: usize,
    args: &[u64],
    init_mem: &[u8],
    max_fuel: u64,
) -> Result<InterpOutcome, InterpError> {
    let mut mem = init_mem.to_vec();
    let mut fuel_used = 1u64;
    let mut stack: Vec<Frame> = vec![enter(&m.functions[func], args, 0)];

    loop {
        let fr = stack.last_mut().unwrap();
        let blk = &fr.f.blocks[fr.block];
        if fr.pc < blk.instrs.len() {
            let instr = &blk.instrs[fr.pc];
            fr.pc += 1;
            match instr {
                InstrV2::Const { dst, ty, val } => fr.env[*dst as usize] = mask_val(*ty, *val),
                InstrV2::Copy { dst, src } => fr.env[*dst as usize] = fr.env[*src as usize],
                InstrV2::Binary {
                    dst,
                    op,
                    op_ty,
                    lhs,
                    rhs,
                } => {
                    fr.env[*dst as usize] =
                        eval_binop_v2(*op, *op_ty, fr.env[*lhs as usize], fr.env[*rhs as usize]);
                }
                InstrV2::Cast {
                    dst,
                    op,
                    src_ty,
                    dst_ty,
                    src,
                } => {
                    fr.env[*dst as usize] =
                        eval_cast_v2(*op, *src_ty, *dst_ty, fr.env[*src as usize]);
                }
                InstrV2::Load {
                    dst,
                    width,
                    signed,
                    dst_ty,
                    addr,
                } => {
                    let raw = load(&mem, fr.env[*addr as usize] as u32, *width)?;
                    fr.env[*dst as usize] = if *signed {
                        mask_val(*dst_ty, sext_to_u64(width.as_int_ty(), raw))
                    } else {
                        mask_val(*dst_ty, raw)
                    };
                }
                InstrV2::Store { width, addr, val } => {
                    store(
                        &mut mem,
                        fr.env[*addr as usize] as u32,
                        *width,
                        fr.env[*val as usize],
                    )?;
                }
                InstrV2::Call { dst, callee, args } => {
                    let call_args: Vec<u64> = args.iter().map(|&a| fr.env[a as usize]).collect();
                    fuel_used += 1;
                    if fuel_used > max_fuel {
                        return Err(InterpError::StepLimit);
                    }
                    let frame = enter(&m.functions[*callee as usize], &call_args, *dst);
                    stack.push(frame);
                }
            }
            continue;
        }

        let (target, args) = match &blk.term {
            TermV2::Return { val } => {
                let value = mask_val(fr.f.ret_ty, fr.env[*val as usize]);
                let ret_dst = fr.ret_dst;
                stack.pop();
                match stack.last_mut() {
                    Some(caller) => {
                        caller.env[ret_dst as usize] = value;
                        continue;
                    }
                    None => {
                        return Ok(InterpOutcome {
                            value,
                            mem,
                            fuel_used,
                        })
                    }
                }
            }
            TermV2::Trap => return Err(InterpError::Trapped),
            TermV2::Jump { target, args } => (*target, args),
            TermV2::BrIf {
                cond,
                then_target,
                then_args,
                else_target,
                else_args,
            } => {
                if fr.env[*cond as usize] != 0 {
                    (*then_target, then_args)
                } else {
                    (*else_target, else_args)
                }
            }
        };
        fuel_used += 1;
        if fuel_used > max_fuel {
            return Err(InterpError::StepLimit);
        }
        let vals: Vec<u64> = args.iter().map(|&a| fr.env[a as usize]).collect();
        let next = &fr.f.blocks[target as usize];
        let mut env = vec![0u64; fr.f.value_types.len()];
        for (&p, &v) in next.params.iter().zip(&vals) {
            env[p as usize] = mask_val(fr.f.value_types[p as usize], v);
        }
        fr.env = env;
        fr.block = target as usize;
        fr.pc = 0;
    }
}
