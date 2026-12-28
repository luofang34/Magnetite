use std::collections::{HashMap, HashSet};

use magnetite_ir_v2::{
    mask_val, BinOpV2, BlockV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth, ModuleV2, TermV2,
};
use magnetite_v2_validator::{
    encode_a64_bytes, is_callee_saved_reg_a64, A64Instr, AArch64BlockPlan, AArch64FuncPlan,
    AArch64Plan, AArch64ValLoc, A64_REG_SP as REG_SP, COND_EQ, COND_GE, COND_GT, COND_HI, COND_HS,
    COND_LE, COND_LO, COND_LS, COND_LT, COND_NE, REG_FP, REG_LR, REG_X0, REG_X1, REG_X10, REG_X11,
    REG_X12, REG_X13, REG_X14, REG_X15, REG_X16, REG_X17, REG_X19, REG_X2, REG_X20, REG_X21,
    REG_X22, REG_X23, REG_X24, REG_X25, REG_X26, REG_X27, REG_X28, REG_X3, REG_X4, REG_X5, REG_X6,
    REG_X7, REG_X8, REG_X9, REG_ZR,
};

#[derive(Clone, Copy, Debug)]
pub struct AArch64CodegenOpts {
    pub enable_regalloc: bool,
    pub enable_peephole: bool,
}

impl Default for AArch64CodegenOpts {
    fn default() -> Self {
        Self {
            enable_regalloc: true,
            enable_peephole: true,
        }
    }
}

/// Dedicated scratch registers never assigned to SSA values.
pub(crate) const SCRATCH_A: u8 = REG_X9;
pub(crate) const SCRATCH_B: u8 = REG_X10;
pub(crate) const SCRATCH_TMP: u8 = REG_X11;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValSrc {
    Loc(AArch64ValLoc),
    Imm(u64),
}

#[derive(Clone, Copy, Debug)]
enum PatchKind {
    JumpBlock {
        func_idx: usize,
        target_block: usize,
    },
    CallFunc {
        callee: usize,
    },
    CbzToElseStub {
        func_idx: usize,
        block_idx: usize,
        sf: bool,
        rt: u8,
    },
}

struct Patch {
    instr_idx: usize,
    kind: PatchKind,
}

fn callee_saved_pool(has_mem: bool) -> Vec<u8> {
    if has_mem {
        vec![
            REG_X19, REG_X20, REG_X21, REG_X22, REG_X23, REG_X24, REG_X25, REG_X26, REG_X27,
        ]
    } else {
        vec![
            REG_X19, REG_X20, REG_X21, REG_X22, REG_X23, REG_X24, REG_X25, REG_X26, REG_X27,
            REG_X28,
        ]
    }
}

fn caller_saved_pool() -> Vec<u8> {
    // Excludes X9/X10/X11 (scratch), X18 (Darwin platform reg), X29 (FP), X30 (LR).
    vec![
        REG_X0, REG_X1, REG_X2, REG_X3, REG_X4, REG_X5, REG_X6, REG_X7, REG_X8, REG_X12, REG_X13,
        REG_X14, REG_X15, REG_X16, REG_X17,
    ]
}

pub(crate) fn emit_mov64(out: &mut Vec<A64Instr>, rd: u8, rs: u8) {
    if rd != rs && rd != REG_ZR {
        out.push(A64Instr::OrrReg {
            sf: true,
            rd,
            rn: REG_ZR,
            rm: rs,
        });
    }
}

pub(crate) fn emit_const(out: &mut Vec<A64Instr>, rd: u8, val: u64) {
    if rd == REG_ZR {
        return;
    }
    let sf = (val >> 32) != 0;
    let chunks = if sf { 4u8 } else { 2u8 };
    let mut emitted_movz = false;
    for hw in 0..chunks {
        let imm16 = ((val >> ((hw as u32) * 16)) & 0xFFFF) as u16;
        if imm16 != 0 {
            if !emitted_movz {
                out.push(A64Instr::Movz { sf, rd, imm16, hw });
                emitted_movz = true;
            } else {
                out.push(A64Instr::Movk { sf, rd, imm16, hw });
            }
        }
    }
    if !emitted_movz {
        out.push(A64Instr::Movz {
            sf: false,
            rd,
            imm16: 0,
            hw: 0,
        });
    }
}

fn emit_load_src(out: &mut Vec<A64Instr>, dst_reg: u8, src: ValSrc) {
    match src {
        ValSrc::Loc(AArch64ValLoc::Reg64(r)) => emit_mov64(out, dst_reg, r),
        ValSrc::Loc(AArch64ValLoc::Spill64(slot)) => out.push(A64Instr::LdrXImm {
            rt: dst_reg,
            rn: REG_SP,
            imm12: slot as u16,
        }),
        ValSrc::Imm(c) => emit_const(out, dst_reg, c),
    }
}

fn emit_store_loc(out: &mut Vec<A64Instr>, dst: AArch64ValLoc, src_reg: u8) {
    match dst {
        AArch64ValLoc::Reg64(r) => emit_mov64(out, r, src_reg),
        AArch64ValLoc::Spill64(slot) => out.push(A64Instr::StrXImm {
            rt: src_reg,
            rn: REG_SP,
            imm12: slot as u16,
        }),
    }
}

fn ensure_reg(out: &mut Vec<A64Instr>, src: ValSrc, scratch: u8) -> u8 {
    match src {
        ValSrc::Loc(AArch64ValLoc::Reg64(r)) => r,
        _ => {
            emit_load_src(out, scratch, src);
            scratch
        }
    }
}

/// Emit parallel assignments `dst[i] <- src[i]`, resolving permutations and cycles via `SCRATCH_A`/`SCRATCH_B`.
pub(crate) fn emit_parallel_moves(out: &mut Vec<A64Instr>, moves: &[(ValSrc, AArch64ValLoc)]) {
    let mut loc_moves: Vec<(AArch64ValLoc, AArch64ValLoc)> = Vec::new();
    let mut imm_moves: Vec<(u64, AArch64ValLoc)> = Vec::new();

    for &(src, dst) in moves {
        match src {
            ValSrc::Loc(s) => {
                if s != dst {
                    loc_moves.push((s, dst));
                }
            }
            ValSrc::Imm(c) => {
                imm_moves.push((c, dst));
            }
        }
    }

    while !loc_moves.is_empty() {
        let mut ready_idx = None;
        for (idx, &(_, dst)) in loc_moves.iter().enumerate() {
            let dst_needed = loc_moves.iter().any(|&(s, _)| s == dst);
            if !dst_needed {
                ready_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = ready_idx {
            let (src, dst) = loc_moves.remove(idx);
            match (src, dst) {
                (AArch64ValLoc::Reg64(sr), AArch64ValLoc::Reg64(dr)) => emit_mov64(out, dr, sr),
                (AArch64ValLoc::Spill64(ss), AArch64ValLoc::Reg64(dr)) => {
                    out.push(A64Instr::LdrXImm {
                        rt: dr,
                        rn: REG_SP,
                        imm12: ss as u16,
                    });
                }
                (AArch64ValLoc::Reg64(sr), AArch64ValLoc::Spill64(ds)) => {
                    out.push(A64Instr::StrXImm {
                        rt: sr,
                        rn: REG_SP,
                        imm12: ds as u16,
                    });
                }
                (AArch64ValLoc::Spill64(ss), AArch64ValLoc::Spill64(ds)) => {
                    out.push(A64Instr::LdrXImm {
                        rt: SCRATCH_B,
                        rn: REG_SP,
                        imm12: ss as u16,
                    });
                    out.push(A64Instr::StrXImm {
                        rt: SCRATCH_B,
                        rn: REG_SP,
                        imm12: ds as u16,
                    });
                }
            }
        } else {
            let (cycle_src, _) = loc_moves[0];
            emit_load_src(out, SCRATCH_A, ValSrc::Loc(cycle_src));
            for (s, _) in loc_moves.iter_mut() {
                if *s == cycle_src {
                    *s = AArch64ValLoc::Reg64(SCRATCH_A);
                }
            }
        }
    }

    for (c, dst) in imm_moves {
        match dst {
            AArch64ValLoc::Reg64(dr) => emit_const(out, dr, c),
            AArch64ValLoc::Spill64(ds) => {
                if c == 0 {
                    out.push(A64Instr::StrXImm {
                        rt: REG_ZR,
                        rn: REG_SP,
                        imm12: ds as u16,
                    });
                } else {
                    emit_const(out, SCRATCH_B, c);
                    out.push(A64Instr::StrXImm {
                        rt: SCRATCH_B,
                        rn: REG_SP,
                        imm12: ds as u16,
                    });
                }
            }
        }
    }
}

fn emit_mask_narrow(out: &mut Vec<A64Instr>, ty: IntTy, rd: u8, rs: u8) {
    match ty {
        IntTy::U8 | IntTy::I8 => {
            out.push(A64Instr::Movz {
                sf: false,
                rd: SCRATCH_TMP,
                imm16: 0xFF,
                hw: 0,
            });
            out.push(A64Instr::AndReg {
                sf: false,
                rd,
                rn: rs,
                rm: SCRATCH_TMP,
            });
        }
        IntTy::U16 | IntTy::I16 => {
            out.push(A64Instr::Movz {
                sf: false,
                rd: SCRATCH_TMP,
                imm16: 0xFFFF,
                hw: 0,
            });
            out.push(A64Instr::AndReg {
                sf: false,
                rd,
                rn: rs,
                rm: SCRATCH_TMP,
            });
        }
        _ => emit_mov64(out, rd, rs),
    }
}

fn emit_shift_mask(out: &mut Vec<A64Instr>, ty: IntTy, rd: u8, rs: u8) -> u8 {
    match ty {
        IntTy::U8 | IntTy::I8 => {
            out.push(A64Instr::Movz {
                sf: false,
                rd: SCRATCH_TMP,
                imm16: 7,
                hw: 0,
            });
            out.push(A64Instr::AndReg {
                sf: false,
                rd,
                rn: rs,
                rm: SCRATCH_TMP,
            });
            rd
        }
        IntTy::U16 | IntTy::I16 => {
            out.push(A64Instr::Movz {
                sf: false,
                rd: SCRATCH_TMP,
                imm16: 15,
                hw: 0,
            });
            out.push(A64Instr::AndReg {
                sf: false,
                rd,
                rn: rs,
                rm: SCRATCH_TMP,
            });
            rd
        }
        _ => rs,
    }
}

fn emit_sext32_if_narrow(out: &mut Vec<A64Instr>, ty: IntTy, rd: u8, rs: u8) -> u8 {
    match ty {
        IntTy::U8 | IntTy::I8 => {
            out.push(A64Instr::Sbfm {
                sf: false,
                rd,
                rn: rs,
                immr: 0,
                imms: 7,
            });
            rd
        }
        IntTy::U16 | IntTy::I16 => {
            out.push(A64Instr::Sbfm {
                sf: false,
                rd,
                rn: rs,
                immr: 0,
                imms: 15,
            });
            rd
        }
        _ => rs,
    }
}

fn emit_binop(
    out: &mut Vec<A64Instr>,
    op: BinOpV2,
    op_ty: IntTy,
    a_src: ValSrc,
    b_src: ValSrc,
    dst: AArch64ValLoc,
) {
    let sf = op_ty.is_64();
    let rd = match dst {
        AArch64ValLoc::Reg64(r) => r,
        AArch64ValLoc::Spill64(_) => SCRATCH_A,
    };
    let ra = ensure_reg(out, a_src, SCRATCH_A);
    let rb = ensure_reg(out, b_src, SCRATCH_B);

    match op {
        BinOpV2::Add => {
            out.push(A64Instr::AddReg {
                sf,
                rd,
                rn: ra,
                rm: rb,
            });
            if !sf {
                emit_mask_narrow(out, op_ty, rd, rd);
            }
        }
        BinOpV2::Sub => {
            out.push(A64Instr::SubReg {
                sf,
                rd,
                rn: ra,
                rm: rb,
            });
            if !sf {
                emit_mask_narrow(out, op_ty, rd, rd);
            }
        }
        BinOpV2::And => {
            out.push(A64Instr::AndReg {
                sf,
                rd,
                rn: ra,
                rm: rb,
            });
        }
        BinOpV2::Or => {
            out.push(A64Instr::OrrReg {
                sf,
                rd,
                rn: ra,
                rm: rb,
            });
        }
        BinOpV2::Xor => {
            out.push(A64Instr::EorReg {
                sf,
                rd,
                rn: ra,
                rm: rb,
            });
        }
        BinOpV2::Shl => {
            let sh = emit_shift_mask(out, op_ty, SCRATCH_B, rb);
            out.push(A64Instr::Lslv {
                sf,
                rd,
                rn: ra,
                rm: sh,
            });
            if !sf {
                emit_mask_narrow(out, op_ty, rd, rd);
            }
        }
        BinOpV2::ShrU => {
            let sh = emit_shift_mask(out, op_ty, SCRATCH_B, rb);
            out.push(A64Instr::Lsrv {
                sf,
                rd,
                rn: ra,
                rm: sh,
            });
        }
        BinOpV2::ShrS => {
            let sa = if sf {
                ra
            } else {
                emit_sext32_if_narrow(out, op_ty, SCRATCH_A, ra)
            };
            let sh = emit_shift_mask(out, op_ty, SCRATCH_B, rb);
            out.push(A64Instr::Asrv {
                sf,
                rd,
                rn: sa,
                rm: sh,
            });
            if !sf {
                emit_mask_narrow(out, op_ty, rd, rd);
            }
        }
        BinOpV2::Eq
        | BinOpV2::Ne
        | BinOpV2::LtU
        | BinOpV2::LeU
        | BinOpV2::GtU
        | BinOpV2::GeU => {
            let inv_cond = match op {
                BinOpV2::Eq => COND_NE,
                BinOpV2::Ne => COND_EQ,
                BinOpV2::LtU => COND_HS,
                BinOpV2::LeU => COND_HI,
                BinOpV2::GtU => COND_LS,
                BinOpV2::GeU => COND_LO,
                _ => unreachable!(),
            };
            out.push(A64Instr::SubsReg {
                sf,
                rd: REG_ZR,
                rn: ra,
                rm: rb,
            });
            out.push(A64Instr::Csinc {
                sf: false,
                rd,
                rn: REG_ZR,
                rm: REG_ZR,
                cond: inv_cond,
            });
        }
        BinOpV2::LtS | BinOpV2::LeS | BinOpV2::GtS | BinOpV2::GeS => {
            let sa = if sf {
                ra
            } else {
                emit_sext32_if_narrow(out, op_ty, SCRATCH_A, ra)
            };
            let sb = if sf {
                rb
            } else {
                emit_sext32_if_narrow(out, op_ty, SCRATCH_B, rb)
            };
            let inv_cond = match op {
                BinOpV2::LtS => COND_GE,
                BinOpV2::LeS => COND_GT,
                BinOpV2::GtS => COND_LE,
                BinOpV2::GeS => COND_LT,
                _ => unreachable!(),
            };
            out.push(A64Instr::SubsReg {
                sf,
                rd: REG_ZR,
                rn: sa,
                rm: sb,
            });
            out.push(A64Instr::Csinc {
                sf: false,
                rd,
                rn: REG_ZR,
                rm: REG_ZR,
                cond: inv_cond,
            });
        }
    }

    emit_store_loc(out, dst, rd);
}

fn emit_cast(
    out: &mut Vec<A64Instr>,
    op: CastOp,
    src_ty: IntTy,
    dst_ty: IntTy,
    src: ValSrc,
    dst: AArch64ValLoc,
) {
    let rd = match dst {
        AArch64ValLoc::Reg64(r) => r,
        AArch64ValLoc::Spill64(_) => SCRATCH_A,
    };
    let rs = ensure_reg(out, src, SCRATCH_A);
    match op {
        CastOp::ZExt | CastOp::Bitcast => {
            emit_mov64(out, rd, rs);
        }
        CastOp::SExt => {
            if dst_ty.is_64() {
                let imms = match src_ty {
                    IntTy::U8 | IntTy::I8 => 7,
                    IntTy::U16 | IntTy::I16 => 15,
                    IntTy::U32 | IntTy::I32 => 31,
                    _ => unreachable!(),
                };
                out.push(A64Instr::Sbfm {
                    sf: true,
                    rd,
                    rn: rs,
                    immr: 0,
                    imms,
                });
            } else {
                let imms = match src_ty {
                    IntTy::U8 | IntTy::I8 => 7,
                    IntTy::U16 | IntTy::I16 => 15,
                    _ => unreachable!(),
                };
                out.push(A64Instr::Sbfm {
                    sf: false,
                    rd,
                    rn: rs,
                    immr: 0,
                    imms,
                });
                emit_mask_narrow(out, dst_ty, rd, rd);
            }
        }
        CastOp::Trunc => match dst_ty {
            IntTy::U8 | IntTy::I8 | IntTy::U16 | IntTy::I16 => {
                emit_mask_narrow(out, dst_ty, rd, rs);
            }
            IntTy::U32 | IntTy::I32 => {
                out.push(A64Instr::OrrReg {
                    sf: false,
                    rd,
                    rn: REG_ZR,
                    rm: rs,
                });
            }
            _ => unreachable!(),
        },
    }
    emit_store_loc(out, dst, rd);
}

fn mark_loc_used(loc: AArch64ValLoc, used_callee: &mut HashSet<u8>, max_spill: &mut u32) {
    match loc {
        AArch64ValLoc::Reg64(r) => {
            if is_callee_saved_reg_a64(r) {
                used_callee.insert(r);
            }
        }
        AArch64ValLoc::Spill64(s) => {
            *max_spill = (*max_spill).max(s + 1);
        }
    }
}

fn alloc_block_param_locs(
    f: &FunctionV2,
    has_mem: bool,
    opts: AArch64CodegenOpts,
    used_callee: &mut HashSet<u8>,
    max_spill: &mut u32,
) -> Vec<Vec<AArch64ValLoc>> {
    let cs_pool = callee_saved_pool(has_mem);
    let mut all_locs = Vec::with_capacity(f.blocks.len());
    for block in &f.blocks {
        let mut locs = Vec::with_capacity(block.params.len());
        let mut next_reg_idx = 0usize;
        let mut next_spill = 0u32;
        for _ in &block.params {
            let loc = if opts.enable_regalloc && next_reg_idx < cs_pool.len() {
                let r = cs_pool[next_reg_idx];
                next_reg_idx += 1;
                AArch64ValLoc::Reg64(r)
            } else {
                let s = next_spill;
                next_spill += 1;
                AArch64ValLoc::Spill64(s)
            };
            mark_loc_used(loc, used_callee, max_spill);
            locs.push(loc);
        }
        all_locs.push(locs);
    }
    all_locs
}

struct BlockAlloc {
    val_loc: HashMap<u32, AArch64ValLoc>,
    inline_consts: HashMap<u32, u64>,
}

fn record_uses_instr(instr: &InstrV2, idx: usize, last_use: &mut HashMap<u32, usize>) {
    let mut touch = |v: u32| {
        let e = last_use.entry(v).or_insert(idx);
        if idx > *e {
            *e = idx;
        }
    };
    match instr {
        InstrV2::Const { .. } => {}
        InstrV2::Copy { src, .. } => touch(*src),
        InstrV2::Binary { lhs, rhs, .. } => {
            touch(*lhs);
            touch(*rhs);
        }
        InstrV2::Cast { src, .. } => touch(*src),
        InstrV2::Load { addr, .. } => touch(*addr),
        InstrV2::Store { addr, val, .. } => {
            touch(*addr);
            touch(*val);
        }
        InstrV2::Call { args, .. } => {
            for &a in args {
                touch(a);
            }
        }
    }
}

fn alloc_block_values(
    block: &BlockV2,
    param_locs: &[AArch64ValLoc],
    has_mem: bool,
    opts: AArch64CodegenOpts,
    used_callee: &mut HashSet<u8>,
    max_spill: &mut u32,
) -> BlockAlloc {
    let term_idx = block.instrs.len();
    let mut last_use: HashMap<u32, usize> = HashMap::new();
    let mut call_indices: Vec<usize> = Vec::new();

    for (idx, instr) in block.instrs.iter().enumerate() {
        record_uses_instr(instr, idx, &mut last_use);
        if matches!(instr, InstrV2::Call { .. }) {
            call_indices.push(idx);
        }
    }
    match &block.term {
        TermV2::Jump { args, .. } => {
            for &a in args {
                last_use.insert(a, term_idx);
            }
        }
        TermV2::BrIf {
            cond,
            then_args,
            else_args,
            ..
        } => {
            last_use.insert(*cond, term_idx);
            for &a in then_args {
                last_use.insert(a, term_idx);
            }
            for &a in else_args {
                last_use.insert(a, term_idx);
            }
        }
        TermV2::Return { val } => {
            last_use.insert(*val, term_idx);
        }
        TermV2::Trap => {}
    }

    let mut val_loc: HashMap<u32, AArch64ValLoc> = HashMap::new();
    let mut inline_consts: HashMap<u32, u64> = HashMap::new();
    let mut active: Vec<(usize, AArch64ValLoc)> = Vec::new();
    let mut busy_regs: HashSet<u8> = HashSet::new();
    let mut busy_spills: HashSet<u32> = HashSet::new();

    for (&p, &loc) in block.params.iter().zip(param_locs.iter()) {
        val_loc.insert(p, loc);
        let end = last_use.get(&p).copied().unwrap_or(0);
        if end > 0 || block.instrs.is_empty() {
            active.push((end, loc));
            match loc {
                AArch64ValLoc::Reg64(r) => {
                    busy_regs.insert(r);
                }
                AArch64ValLoc::Spill64(s) => {
                    busy_spills.insert(s);
                }
            }
        }
    }

    let cs_pool = callee_saved_pool(has_mem);
    let temp_pool = caller_saved_pool();

    for (idx, instr) in block.instrs.iter().enumerate() {
        active.retain(|&(end, loc)| {
            if end < idx {
                match loc {
                    AArch64ValLoc::Reg64(r) => {
                        busy_regs.remove(&r);
                    }
                    AArch64ValLoc::Spill64(s) => {
                        busy_spills.remove(&s);
                    }
                }
                false
            } else {
                true
            }
        });

        let dst = match instr {
            InstrV2::Const { dst, ty, val } => {
                if opts.enable_peephole {
                    inline_consts.insert(*dst, mask_val(*ty, *val));
                    continue;
                }
                *dst
            }
            InstrV2::Copy { dst, .. }
            | InstrV2::Binary { dst, .. }
            | InstrV2::Cast { dst, .. }
            | InstrV2::Load { dst, .. }
            | InstrV2::Call { dst, .. } => *dst,
            InstrV2::Store { .. } => continue,
        };

        let end = last_use.get(&dst).copied().unwrap_or(idx);
        let crosses_call = call_indices.iter().any(|&ci| ci > idx && ci <= end);

        let loc = if opts.enable_regalloc {
            let candidates: Vec<u8> = if crosses_call {
                cs_pool.clone()
            } else {
                let mut v = temp_pool.clone();
                v.extend_from_slice(&cs_pool);
                v
            };
            if let Some(&r) = candidates.iter().find(|r| !busy_regs.contains(r)) {
                AArch64ValLoc::Reg64(r)
            } else {
                let mut s = 0u32;
                while busy_spills.contains(&s) {
                    s += 1;
                }
                AArch64ValLoc::Spill64(s)
            }
        } else {
            let mut s = 0u32;
            while busy_spills.contains(&s) {
                s += 1;
            }
            AArch64ValLoc::Spill64(s)
        };

        mark_loc_used(loc, used_callee, max_spill);
        val_loc.insert(dst, loc);
        if end >= idx {
            active.push((end, loc));
            match loc {
                AArch64ValLoc::Reg64(r) => {
                    busy_regs.insert(r);
                }
                AArch64ValLoc::Spill64(s) => {
                    busy_spills.insert(s);
                }
            }
        }
    }

    BlockAlloc {
        val_loc,
        inline_consts,
    }
}

fn val_src(alloc: &BlockAlloc, v: u32) -> ValSrc {
    if let Some(&c) = alloc.inline_consts.get(&v) {
        ValSrc::Imm(c)
    } else {
        ValSrc::Loc(alloc.val_loc[&v])
    }
}

/// Untrusted MiniIR v2 -> AArch64 (`A64`) register-allocating codegen.
/// Output is always checked by `magnetite_v2_validator::validate_aarch64_v2`.
pub fn codegen_aarch64_v2(
    m: &ModuleV2,
    opts: AArch64CodegenOpts,
) -> Result<(AArch64Plan, Vec<u8>), String> {
    if opts.enable_regalloc && opts.enable_peephole {
        return crate::aarch64_codegen::codegen_module(m);
    }
    let has_mem = m.mem_size > 0;
    let mut prog: Vec<A64Instr> = Vec::new();
    let mut patches: Vec<Patch> = Vec::new();
    let mut func_plans: Vec<AArch64FuncPlan> = Vec::with_capacity(m.functions.len());

    for (fi, f) in m.functions.iter().enumerate() {
        if f.blocks.is_empty() {
            return Err("function has no blocks".to_string());
        }
        let max_args = if has_mem { 7 } else { 8 };
        if f.blocks[0].params.len() > max_args {
            return Err(format!(
                "function {} has {} params (AAPCS64 subset max {})",
                fi,
                f.blocks[0].params.len(),
                max_args
            ));
        }

        let mut used_callee: HashSet<u8> = HashSet::new();
        if has_mem {
            used_callee.insert(REG_X28);
        }
        let mut max_spill = 0u32;

        let param_locs_all =
            alloc_block_param_locs(f, has_mem, opts, &mut used_callee, &mut max_spill);
        let block_allocs: Vec<BlockAlloc> = f
            .blocks
            .iter()
            .zip(param_locs_all.iter())
            .map(|(b, plocs)| alloc_block_values(b, plocs, has_mem, opts, &mut used_callee, &mut max_spill))
            .collect();

        let mut saved_regs: Vec<u8> = used_callee.into_iter().collect();
        saved_regs.sort_unstable();

        let min_bytes = (max_spill + (saved_regs.len() as u32) + 2) * 8;
        let frame_bytes = ((min_bytes + 15) / 16) * 16;
        if frame_bytes > 2048 {
            return Err(format!("frame size {} exceeds 2048 byte bound", frame_bytes));
        }

        let entry_idx = prog.len() as u32;
        // Prologue: allocate frame, save x29/x30, save used callee-saved x19..x28.
        prog.push(A64Instr::SubImm {
            sf: true,
            rd: REG_SP,
            rn: REG_SP,
            imm12: frame_bytes as u16,
        });
        prog.push(A64Instr::StrXImm {
            rt: REG_FP,
            rn: REG_SP,
            imm12: ((frame_bytes - 16) / 8) as u16,
        });
        prog.push(A64Instr::StrXImm {
            rt: REG_LR,
            rn: REG_SP,
            imm12: ((frame_bytes - 8) / 8) as u16,
        });
        for (k, &r) in saved_regs.iter().enumerate() {
            let off_bytes = frame_bytes - 24 - (k as u32) * 8;
            prog.push(A64Instr::StrXImm {
                rt: r,
                rn: REG_SP,
                imm12: (off_bytes / 8) as u16,
            });
        }

        // Parallel moves from ABI entry regs (`x0` = mem_base if has_mem, IR params in x0..x7 or x1..x7)
        let mut entry_moves: Vec<(ValSrc, AArch64ValLoc)> = Vec::new();
        if has_mem {
            entry_moves.push((ValSrc::Loc(AArch64ValLoc::Reg64(REG_X0)), AArch64ValLoc::Reg64(REG_X28)));
        }
        let start_arg_reg = if has_mem { REG_X1 } else { REG_X0 };
        for (pi, &dst_loc) in param_locs_all[0].iter().enumerate() {
            let src_reg = start_arg_reg + (pi as u8);
            entry_moves.push((ValSrc::Loc(AArch64ValLoc::Reg64(src_reg)), dst_loc));
        }
        emit_parallel_moves(&mut prog, &entry_moves);

        let mut block_plans: Vec<AArch64BlockPlan> = Vec::with_capacity(f.blocks.len());

        for (bi, block) in f.blocks.iter().enumerate() {
            let start_idx = prog.len() as u32;
            let alloc = &block_allocs[bi];

            for instr in &block.instrs {
                match instr {
                    InstrV2::Const { dst, ty, val } => {
                        if opts.enable_peephole {
                            continue;
                        }
                        let dst_loc = alloc.val_loc[dst];
                        let rd = match dst_loc {
                            AArch64ValLoc::Reg64(r) => r,
                            AArch64ValLoc::Spill64(_) => SCRATCH_A,
                        };
                        emit_const(&mut prog, rd, mask_val(*ty, *val));
                        emit_store_loc(&mut prog, dst_loc, rd);
                    }
                    InstrV2::Copy { dst, src } => {
                        let dst_loc = alloc.val_loc[dst];
                        let src_v = val_src(alloc, *src);
                        let rd = match dst_loc {
                            AArch64ValLoc::Reg64(r) => r,
                            AArch64ValLoc::Spill64(_) => SCRATCH_A,
                        };
                        emit_load_src(&mut prog, rd, src_v);
                        emit_store_loc(&mut prog, dst_loc, rd);
                    }
                    InstrV2::Binary {
                        dst,
                        op,
                        op_ty,
                        lhs,
                        rhs,
                    } => {
                        let dst_loc = alloc.val_loc[dst];
                        emit_binop(
                            &mut prog,
                            *op,
                            *op_ty,
                            val_src(alloc, *lhs),
                            val_src(alloc, *rhs),
                            dst_loc,
                        );
                    }
                    InstrV2::Cast {
                        dst,
                        op,
                        src_ty,
                        dst_ty,
                        src,
                    } => {
                        let dst_loc = alloc.val_loc[dst];
                        emit_cast(
                            &mut prog,
                            *op,
                            *src_ty,
                            *dst_ty,
                            val_src(alloc, *src),
                            dst_loc,
                        );
                    }
                    InstrV2::Load {
                        dst,
                        width,
                        signed,
                        dst_ty,
                        addr,
                    } => {
                        let dst_loc = alloc.val_loc[dst];
                        let rd = match dst_loc {
                            AArch64ValLoc::Reg64(r) => r,
                            AArch64ValLoc::Spill64(_) => SCRATCH_A,
                        };
                        let r_addr = ensure_reg(&mut prog, val_src(alloc, *addr), SCRATCH_B);
                        prog.push(A64Instr::AddExtUxtw {
                            rd: SCRATCH_TMP,
                            rn: REG_X28,
                            rm: r_addr,
                        });
                        match width {
                            MemWidth::Byte => {
                                if *signed && dst_ty.bit_width() > 8 {
                                    if dst_ty.is_64() {
                                        prog.push(A64Instr::LdrsbX {
                                            rt: rd,
                                            rn: SCRATCH_TMP,
                                        });
                                    } else {
                                        prog.push(A64Instr::LdrsbW {
                                            rt: rd,
                                            rn: SCRATCH_TMP,
                                        });
                                        if dst_ty.bit_width() == 16 {
                                            emit_mask_narrow(&mut prog, *dst_ty, rd, rd);
                                        }
                                    }
                                } else {
                                    prog.push(A64Instr::Ldrb {
                                        rt: rd,
                                        rn: SCRATCH_TMP,
                                    });
                                }
                            }
                            MemWidth::Half => {
                                if *signed && dst_ty.bit_width() > 16 {
                                    if dst_ty.is_64() {
                                        prog.push(A64Instr::LdrshX {
                                            rt: rd,
                                            rn: SCRATCH_TMP,
                                        });
                                    } else {
                                        prog.push(A64Instr::LdrshW {
                                            rt: rd,
                                            rn: SCRATCH_TMP,
                                        });
                                    }
                                } else {
                                    prog.push(A64Instr::Ldrh {
                                        rt: rd,
                                        rn: SCRATCH_TMP,
                                    });
                                }
                            }
                            MemWidth::Word => {
                                if *signed && dst_ty.is_64() {
                                    prog.push(A64Instr::LdrswX {
                                        rt: rd,
                                        rn: SCRATCH_TMP,
                                    });
                                } else {
                                    prog.push(A64Instr::LdrW {
                                        rt: rd,
                                        rn: SCRATCH_TMP,
                                    });
                                }
                            }
                            MemWidth::DWord => {
                                prog.push(A64Instr::LdrXImm {
                                    rt: rd,
                                    rn: SCRATCH_TMP,
                                    imm12: 0,
                                });
                            }
                        }
                        emit_store_loc(&mut prog, dst_loc, rd);
                    }
                    InstrV2::Store { width, addr, val } => {
                        let r_addr = ensure_reg(&mut prog, val_src(alloc, *addr), SCRATCH_B);
                        let r_val = ensure_reg(&mut prog, val_src(alloc, *val), SCRATCH_A);
                        prog.push(A64Instr::AddExtUxtw {
                            rd: SCRATCH_TMP,
                            rn: REG_X28,
                            rm: r_addr,
                        });
                        match width {
                            MemWidth::Byte => prog.push(A64Instr::Strb {
                                rt: r_val,
                                rn: SCRATCH_TMP,
                            }),
                            MemWidth::Half => prog.push(A64Instr::Strh {
                                rt: r_val,
                                rn: SCRATCH_TMP,
                            }),
                            MemWidth::Word => prog.push(A64Instr::StrW {
                                rt: r_val,
                                rn: SCRATCH_TMP,
                            }),
                            MemWidth::DWord => prog.push(A64Instr::StrXImm {
                                rt: r_val,
                                rn: SCRATCH_TMP,
                                imm12: 0,
                            }),
                        }
                    }
                    InstrV2::Call { dst, callee, args } => {
                        let ci = *callee as usize;
                        if ci >= m.functions.len() {
                            return Err("invalid callee index".to_string());
                        }
                        let mut call_moves: Vec<(ValSrc, AArch64ValLoc)> = Vec::new();
                        let start_reg = if has_mem {
                            call_moves.push((
                                ValSrc::Loc(AArch64ValLoc::Reg64(REG_X28)),
                                AArch64ValLoc::Reg64(REG_X0),
                            ));
                            REG_X1
                        } else {
                            REG_X0
                        };
                        for (ai, &arg_v) in args.iter().enumerate() {
                            call_moves.push((
                                val_src(alloc, arg_v),
                                AArch64ValLoc::Reg64(start_reg + (ai as u8)),
                            ));
                        }
                        emit_parallel_moves(&mut prog, &call_moves);
                        let bl_idx = prog.len();
                        prog.push(A64Instr::Bl { imm26: 0 });
                        patches.push(Patch {
                            instr_idx: bl_idx,
                            kind: PatchKind::CallFunc { callee: ci },
                        });
                        let dst_loc = alloc.val_loc[dst];
                        emit_store_loc(&mut prog, dst_loc, REG_X0);
                    }
                }
            }

            let mut br_idx = 0u32;
            let mut else_stub_idx = 0u32;

            match &block.term {
                TermV2::Trap => {
                    prog.push(A64Instr::B { imm26: 0 });
                }
                TermV2::Return { val } => {
                    emit_load_src(&mut prog, REG_X0, val_src(alloc, *val));
                    for (k, &r) in saved_regs.iter().enumerate() {
                        let off_bytes = frame_bytes - 24 - (k as u32) * 8;
                        prog.push(A64Instr::LdrXImm {
                            rt: r,
                            rn: REG_SP,
                            imm12: (off_bytes / 8) as u16,
                        });
                    }
                    prog.push(A64Instr::LdrXImm {
                        rt: REG_FP,
                        rn: REG_SP,
                        imm12: ((frame_bytes - 16) / 8) as u16,
                    });
                    prog.push(A64Instr::LdrXImm {
                        rt: REG_LR,
                        rn: REG_SP,
                        imm12: ((frame_bytes - 8) / 8) as u16,
                    });
                    prog.push(A64Instr::AddImm {
                        sf: true,
                        rd: REG_SP,
                        rn: REG_SP,
                        imm12: frame_bytes as u16,
                    });
                    prog.push(A64Instr::Ret);
                }
                TermV2::Jump { target, args } => {
                    let ti = *target as usize;
                    let moves: Vec<(ValSrc, AArch64ValLoc)> = args
                        .iter()
                        .zip(param_locs_all[ti].iter())
                        .map(|(&a, &dl)| (val_src(alloc, a), dl))
                        .collect();
                    emit_parallel_moves(&mut prog, &moves);
                    if !(opts.enable_peephole && ti == bi + 1) {
                        let j_idx = prog.len();
                        prog.push(A64Instr::B { imm26: 0 });
                        patches.push(Patch {
                            instr_idx: j_idx,
                            kind: PatchKind::JumpBlock {
                                func_idx: fi,
                                target_block: ti,
                            },
                        });
                    }
                }
                TermV2::BrIf {
                    cond,
                    then_target,
                    then_args,
                    else_target,
                    else_args,
                } => {
                    let cond_sf = f.value_types[*cond as usize].is_64();
                    let cond_reg = ensure_reg(&mut prog, val_src(alloc, *cond), SCRATCH_A);
                    let b_idx = prog.len();
                    prog.push(A64Instr::Cbz {
                        sf: cond_sf,
                        rt: cond_reg,
                        imm19: 0,
                    });
                    patches.push(Patch {
                        instr_idx: b_idx,
                        kind: PatchKind::CbzToElseStub {
                            func_idx: fi,
                            block_idx: bi,
                            sf: cond_sf,
                            rt: cond_reg,
                        },
                    });
                    br_idx = b_idx as u32;

                    let t_ti = *then_target as usize;
                    let then_moves: Vec<(ValSrc, AArch64ValLoc)> = then_args
                        .iter()
                        .zip(param_locs_all[t_ti].iter())
                        .map(|(&a, &dl)| (val_src(alloc, a), dl))
                        .collect();
                    emit_parallel_moves(&mut prog, &then_moves);
                    let j1 = prog.len();
                    prog.push(A64Instr::B { imm26: 0 });
                    patches.push(Patch {
                        instr_idx: j1,
                        kind: PatchKind::JumpBlock {
                            func_idx: fi,
                            target_block: t_ti,
                        },
                    });

                    else_stub_idx = prog.len() as u32;
                    let e_ti = *else_target as usize;
                    let else_moves: Vec<(ValSrc, AArch64ValLoc)> = else_args
                        .iter()
                        .zip(param_locs_all[e_ti].iter())
                        .map(|(&a, &dl)| (val_src(alloc, a), dl))
                        .collect();
                    emit_parallel_moves(&mut prog, &else_moves);
                    if !(opts.enable_peephole && e_ti == bi + 1) {
                        let j2 = prog.len();
                        prog.push(A64Instr::B { imm26: 0 });
                        patches.push(Patch {
                            instr_idx: j2,
                            kind: PatchKind::JumpBlock {
                                func_idx: fi,
                                target_block: e_ti,
                            },
                        });
                    }
                }
            }

            let end_idx = prog.len() as u32;
            block_plans.push(AArch64BlockPlan {
                start_idx,
                end_idx,
                br_idx,
                else_stub_idx,
                param_locs: param_locs_all[bi].clone(),
            });
        }

        func_plans.push(AArch64FuncPlan {
            entry_idx,
            frame_bytes,
            spill_slots: max_spill,
            saved_regs,
            blocks: block_plans,
        });
    }

    // Resolve all branch / call offsets.
    for patch in patches {
        match patch.kind {
            PatchKind::JumpBlock {
                func_idx,
                target_block,
            } => {
                let target_idx = func_plans[func_idx].blocks[target_block].start_idx as i64;
                let diff = target_idx - (patch.instr_idx as i64);
                if !(-(1i64 << 25)..(1i64 << 25)).contains(&diff) {
                    return Err("B offset out of ±128 MiB range".to_string());
                }
                prog[patch.instr_idx] = A64Instr::B {
                    imm26: (diff as u32) & 0x03FF_FFFF,
                };
            }
            PatchKind::CallFunc { callee } => {
                let target_idx = func_plans[callee].entry_idx as i64;
                let diff = target_idx - (patch.instr_idx as i64);
                if !(-(1i64 << 25)..(1i64 << 25)).contains(&diff) {
                    return Err("BL offset out of ±128 MiB range".to_string());
                }
                prog[patch.instr_idx] = A64Instr::Bl {
                    imm26: (diff as u32) & 0x03FF_FFFF,
                };
            }
            PatchKind::CbzToElseStub {
                func_idx,
                block_idx,
                sf,
                rt,
            } => {
                let target_idx = func_plans[func_idx].blocks[block_idx].else_stub_idx as i64;
                let diff = target_idx - (patch.instr_idx as i64);
                if !(-(1i64 << 18)..(1i64 << 18)).contains(&diff) {
                    return Err("CBZ offset out of ±1 MiB range".to_string());
                }
                prog[patch.instr_idx] = A64Instr::Cbz {
                    sf,
                    rt,
                    imm19: (diff as u32) & 0x0007_FFFF,
                };
            }
        }
    }

    let code_bytes = encode_a64_bytes(&prog);
    Ok((AArch64Plan { funcs: func_plans }, code_bytes))
}
