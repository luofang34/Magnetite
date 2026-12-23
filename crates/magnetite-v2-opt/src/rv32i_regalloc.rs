use std::collections::{HashMap, HashSet};

use magnetite_ir_v2::{
    mask_val, BinOpV2, BlockV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth, ModuleV2, TermV2,
};
use magnetite_v2_validator::{
    encode_instr, is_callee_saved_reg, Rv32iBlockPlan, Rv32iFuncPlan, Rv32iInstr, Rv32iPlan,
    ValLoc, REG_A0, REG_A1, REG_A2, REG_A3, REG_A4, REG_A5, REG_A6, REG_A7, REG_RA, REG_S0,
    REG_S1, REG_S10, REG_S11, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7, REG_S8, REG_S9,
    REG_SP, REG_T0, REG_T1, REG_T2, REG_T3, REG_T4, REG_T5, REG_T6, REG_ZERO,
};

#[derive(Clone, Copy, Debug)]
pub struct CodegenOpts {
    pub enable_regalloc: bool,
    pub enable_peephole: bool,
}

impl Default for CodegenOpts {
    fn default() -> Self {
        Self {
            enable_regalloc: true,
            enable_peephole: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AtomLoc {
    Reg(u8),
    Spill(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtomSrc {
    Loc(AtomLoc),
    Imm(u32),
}

#[derive(Clone, Copy, Debug)]
enum PatchKind {
    /// Jump to block `target_block` in function `func_idx` (`jal x0, imm21`)
    JumpBlock { func_idx: usize, target_block: usize },
    /// Call function `callee` (`jal ra, imm21`)
    CallFunc { callee: usize },
    /// Branch (`beq` or `bne`) to `else_stub_idx` of `(func_idx, block_idx)`
    BranchToStub2 {
        func_idx: usize,
        block_idx: usize,
        is_bne: bool,
        cond_reg: u8,
    },
}

struct Patch {
    instr_idx: usize,
    kind: PatchKind,
}

pub(crate) fn fits_simm12(v: u32) -> bool {
    let s = v as i32;
    (-2048..=2047).contains(&s)
}

fn imm12_of(v: u32) -> u32 {
    v & 0xFFF
}

pub(crate) fn emit_const32(out: &mut Vec<Rv32iInstr>, rd: u8, val: u32, peephole: bool) {
    if rd == REG_ZERO {
        return;
    }
    if peephole && val == 0 {
        out.push(Rv32iInstr::Addi {
            rd,
            rs1: REG_ZERO,
            imm12: 0,
        });
        return;
    }
    if peephole && fits_simm12(val) {
        out.push(Rv32iInstr::Addi {
            rd,
            rs1: REG_ZERO,
            imm12: imm12_of(val),
        });
        return;
    }
    let hi = val.wrapping_add(0x800) & 0xFFFF_F000;
    let lo = val.wrapping_sub(hi) & 0xFFF;
    if peephole && lo == 0 {
        out.push(Rv32iInstr::Lui { rd, imm_hi20: hi });
    } else {
        out.push(Rv32iInstr::Lui { rd, imm_hi20: hi });
        out.push(Rv32iInstr::Addi {
            rd,
            rs1: rd,
            imm12: lo,
        });
    }
}

fn emit_mv(out: &mut Vec<Rv32iInstr>, rd: u8, rs: u8) {
    if rd != rs && rd != REG_ZERO {
        out.push(Rv32iInstr::Addi {
            rd,
            rs1: rs,
            imm12: 0,
        });
    }
}

fn emit_load_atom(out: &mut Vec<Rv32iInstr>, dst_reg: u8, src: AtomSrc, peephole: bool) {
    match src {
        AtomSrc::Loc(AtomLoc::Reg(r)) => emit_mv(out, dst_reg, r),
        AtomSrc::Loc(AtomLoc::Spill(slot)) => out.push(Rv32iInstr::Lw {
            rd: dst_reg,
            rs1: REG_SP,
            imm12: slot * 4,
        }),
        AtomSrc::Imm(c) => emit_const32(out, dst_reg, c, peephole),
    }
}

fn emit_store_atom(out: &mut Vec<Rv32iInstr>, dst: AtomLoc, src_reg: u8) {
    match dst {
        AtomLoc::Reg(r) => emit_mv(out, r, src_reg),
        AtomLoc::Spill(slot) => out.push(Rv32iInstr::Sw {
            rs1: REG_SP,
            rs2: src_reg,
            imm12: slot * 4,
        }),
    }
}

/// Emit parallel assignments `dst[i] <- src[i]` cleanly, resolving arbitrary register/spill
/// permutations and cycles using dedicated scratch registers `t5` and `t6`.
pub(crate) fn emit_parallel_moves(
    out: &mut Vec<Rv32iInstr>,
    moves: &[(AtomSrc, AtomLoc)],
    peephole: bool,
) {
    // Separate constant moves (no source hazard!) from location-to-location moves.
    let mut loc_moves: Vec<(AtomLoc, AtomLoc)> = Vec::new();
    let mut imm_moves: Vec<(u32, AtomLoc)> = Vec::new();

    for &(src, dst) in moves {
        match src {
            AtomSrc::Loc(s) => {
                if s != dst {
                    loc_moves.push((s, dst));
                }
            }
            AtomSrc::Imm(c) => {
                imm_moves.push((c, dst));
            }
        }
    }

    // Resolve location-to-location moves (acyclic first, then cycle breaking via t6).
    while !loc_moves.is_empty() {
        // Find a move whose dst is not currently a src of any pending move.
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
                (AtomLoc::Reg(sr), AtomLoc::Reg(dr)) => emit_mv(out, dr, sr),
                (AtomLoc::Spill(ss), AtomLoc::Reg(dr)) => out.push(Rv32iInstr::Lw {
                    rd: dr,
                    rs1: REG_SP,
                    imm12: ss * 4,
                }),
                (AtomLoc::Reg(sr), AtomLoc::Spill(ds)) => out.push(Rv32iInstr::Sw {
                    rs1: REG_SP,
                    rs2: sr,
                    imm12: ds * 4,
                }),
                (AtomLoc::Spill(ss), AtomLoc::Spill(ds)) => {
                    out.push(Rv32iInstr::Lw {
                        rd: REG_T5,
                        rs1: REG_SP,
                        imm12: ss * 4,
                    });
                    out.push(Rv32iInstr::Sw {
                        rs1: REG_SP,
                        rs2: REG_T5,
                        imm12: ds * 4,
                    });
                }
            }
        } else {
            // Break cycle: save loc_moves[0].0 into REG_T6, replace its src with REG_T6.
            let (cycle_src, _) = loc_moves[0];
            emit_load_atom(out, REG_T6, AtomSrc::Loc(cycle_src), peephole);
            for (s, _) in loc_moves.iter_mut() {
                if *s == cycle_src {
                    *s = AtomLoc::Reg(REG_T6);
                }
            }
        }
    }

    // Materialize immediate moves last (never clobbering any location still needed as a source).
    for (c, dst) in imm_moves {
        match dst {
            AtomLoc::Reg(dr) => emit_const32(out, dr, c, peephole),
            AtomLoc::Spill(ds) => {
                if peephole && c == 0 {
                    out.push(Rv32iInstr::Sw {
                        rs1: REG_SP,
                        rs2: REG_ZERO,
                        imm12: ds * 4,
                    });
                } else {
                    emit_const32(out, REG_T5, c, peephole);
                    out.push(Rv32iInstr::Sw {
                        rs1: REG_SP,
                        rs2: REG_T5,
                        imm12: ds * 4,
                    });
                }
            }
        }
    }
}

fn callee_saved_pool(has_mem: bool) -> Vec<u8> {
    if has_mem {
        vec![
            REG_S0, REG_S1, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7, REG_S8, REG_S9,
            REG_S10,
        ]
    } else {
        vec![
            REG_S0, REG_S1, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7, REG_S8, REG_S9,
            REG_S10, REG_S11,
        ]
    }
}

fn caller_saved_pool() -> Vec<u8> {
    vec![
        REG_T0, REG_T1, REG_T2, REG_A0, REG_A1, REG_A2, REG_A3, REG_A4, REG_A5, REG_A6, REG_A7,
    ]
}

fn mark_loc_used(loc: ValLoc, used_callee: &mut HashSet<u8>, max_spill: &mut u32) {
    match loc {
        ValLoc::Reg32(r) => {
            if is_callee_saved_reg(r) {
                used_callee.insert(r);
            }
        }
        ValLoc::Spill32(s) => {
            *max_spill = (*max_spill).max(s + 1);
        }
        ValLoc::Reg64(rlo, rhi) => {
            if is_callee_saved_reg(rlo) {
                used_callee.insert(rlo);
            }
            if is_callee_saved_reg(rhi) {
                used_callee.insert(rhi);
            }
        }
        ValLoc::Spill64(s) => {
            *max_spill = (*max_spill).max(s + 2);
        }
    }
}

/// Allocate block-parameter locations for every block in `f`.
fn alloc_block_param_locs(
    f: &FunctionV2,
    has_mem: bool,
    opts: CodegenOpts,
    used_callee: &mut HashSet<u8>,
    max_spill: &mut u32,
) -> Vec<Vec<ValLoc>> {
    let cs_pool = callee_saved_pool(has_mem);
    let mut all_locs = Vec::with_capacity(f.blocks.len());

    for block in &f.blocks {
        let mut locs = Vec::with_capacity(block.params.len());
        let mut next_reg_idx = 0usize;
        let mut next_spill = 0u32;

        for &p in &block.params {
            let is64 = f.value_types[p as usize].is_64();
            let loc = if opts.enable_regalloc {
                if is64 {
                    if next_reg_idx + 1 < cs_pool.len() {
                        let rlo = cs_pool[next_reg_idx];
                        let rhi = cs_pool[next_reg_idx + 1];
                        next_reg_idx += 2;
                        ValLoc::Reg64(rlo, rhi)
                    } else {
                        let s = next_spill;
                        next_spill += 2;
                        ValLoc::Spill64(s)
                    }
                } else if next_reg_idx < cs_pool.len() {
                    let r = cs_pool[next_reg_idx];
                    next_reg_idx += 1;
                    ValLoc::Reg32(r)
                } else {
                    let s = next_spill;
                    next_spill += 1;
                    ValLoc::Spill32(s)
                }
            } else if is64 {
                let s = next_spill;
                next_spill += 2;
                ValLoc::Spill64(s)
            } else {
                let s = next_spill;
                next_spill += 1;
                ValLoc::Spill32(s)
            };
            mark_loc_used(loc, used_callee, max_spill);
            locs.push(loc);
        }
        all_locs.push(locs);
    }
    all_locs
}

/// Compute per-block intra-block linear-scan allocation for all SSA values defined in `block`.
struct BlockAlloc {
    val_loc: HashMap<u32, ValLoc>,
    /// Constants kept inline (not materialized into a register) when peephole is enabled.
    inline_consts: HashMap<u32, (IntTy, u64)>,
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
    f: &FunctionV2,
    block: &BlockV2,
    param_locs: &[ValLoc],
    has_mem: bool,
    opts: CodegenOpts,
    used_callee: &mut HashSet<u8>,
    max_spill: &mut u32,
) -> BlockAlloc {
    let term_idx = block.instrs.len();
    let mut def_idx: HashMap<u32, usize> = HashMap::new();
    let mut last_use: HashMap<u32, usize> = HashMap::new();
    let mut call_indices: Vec<usize> = Vec::new();

    for &p in &block.params {
        def_idx.insert(p, 0);
    }
    for (idx, instr) in block.instrs.iter().enumerate() {
        record_uses_instr(instr, idx, &mut last_use);
        match instr {
            InstrV2::Const { dst, .. }
            | InstrV2::Copy { dst, .. }
            | InstrV2::Binary { dst, .. }
            | InstrV2::Cast { dst, .. }
            | InstrV2::Load { dst, .. } => {
                def_idx.insert(*dst, idx);
            }
            InstrV2::Call { dst, .. } => {
                call_indices.push(idx);
                def_idx.insert(*dst, idx);
            }
            InstrV2::Store { .. } => {}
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
        TermV2::Trap => {}
        TermV2::Return { val } => {
            last_use.insert(*val, term_idx);
        }
    }

    let mut val_loc: HashMap<u32, ValLoc> = HashMap::new();
    let mut inline_consts: HashMap<u32, (IntTy, u64)> = HashMap::new();

    // Active intervals: (val_id, end_idx, loc)
    let mut active: Vec<(u32, usize, ValLoc)> = Vec::new();
    let mut busy_regs: HashSet<u8> = HashSet::new();
    let mut busy_spills: HashSet<u32> = HashSet::new();

    for (&p, &loc) in block.params.iter().zip(param_locs.iter()) {
        val_loc.insert(p, loc);
        let end = last_use.get(&p).copied().unwrap_or(0);
        if end > 0 || block.instrs.is_empty() {
            active.push((p, end, loc));
            match loc {
                ValLoc::Reg32(r) => {
                    busy_regs.insert(r);
                }
                ValLoc::Spill32(s) => {
                    busy_spills.insert(s);
                }
                ValLoc::Reg64(rlo, rhi) => {
                    busy_regs.insert(rlo);
                    busy_regs.insert(rhi);
                }
                ValLoc::Spill64(s) => {
                    busy_spills.insert(s);
                    busy_spills.insert(s + 1);
                }
            }
        }
    }

    let cs_pool = callee_saved_pool(has_mem);
    let temp_pool = caller_saved_pool();

    for (idx, instr) in block.instrs.iter().enumerate() {
        // Expire values whose last use was strictly before `idx`.
        active.retain(|&(_, end, loc)| {
            if end < idx {
                match loc {
                    ValLoc::Reg32(r) => {
                        busy_regs.remove(&r);
                    }
                    ValLoc::Spill32(s) => {
                        busy_spills.remove(&s);
                    }
                    ValLoc::Reg64(rlo, rhi) => {
                        busy_regs.remove(&rlo);
                        busy_regs.remove(&rhi);
                    }
                    ValLoc::Spill64(s) => {
                        busy_spills.remove(&s);
                        busy_spills.remove(&(s + 1));
                    }
                }
                false
            } else {
                true
            }
        });

        let dst_opt = match instr {
            InstrV2::Const { dst, ty, val } => {
                if opts.enable_peephole {
                    inline_consts.insert(*dst, (*ty, mask_val(*ty, *val)));
                    continue;
                }
                Some(*dst)
            }
            InstrV2::Copy { dst, .. }
            | InstrV2::Binary { dst, .. }
            | InstrV2::Cast { dst, .. }
            | InstrV2::Load { dst, .. }
            | InstrV2::Call { dst, .. } => Some(*dst),
            InstrV2::Store { .. } => None,
        };
        let Some(dst) = dst_opt else { continue };

        let end = last_use.get(&dst).copied().unwrap_or(idx);
        let crosses_call = call_indices.iter().any(|&ci| ci > idx && ci <= end);
        let is64 = f.value_types[dst as usize].is_64();

        let loc = if opts.enable_regalloc {
            let candidates: Vec<u8> = if crosses_call {
                cs_pool.clone()
            } else {
                let mut v = temp_pool.clone();
                v.extend_from_slice(&cs_pool);
                v
            };
            if is64 {
                let free: Vec<u8> = candidates
                    .into_iter()
                    .filter(|r| !busy_regs.contains(r))
                    .collect();
                if free.len() >= 2 {
                    ValLoc::Reg64(free[0], free[1])
                } else {
                    let mut s = 0u32;
                    while busy_spills.contains(&s) || busy_spills.contains(&(s + 1)) {
                        s += 1;
                    }
                    ValLoc::Spill64(s)
                }
            } else if let Some(&r) = candidates.iter().find(|r| !busy_regs.contains(r)) {
                ValLoc::Reg32(r)
            } else {
                let mut s = 0u32;
                while busy_spills.contains(&s) {
                    s += 1;
                }
                ValLoc::Spill32(s)
            }
        } else if is64 {
            let mut s = 0u32;
            while busy_spills.contains(&s) || busy_spills.contains(&(s + 1)) {
                s += 1;
            }
            ValLoc::Spill64(s)
        } else {
            let mut s = 0u32;
            while busy_spills.contains(&s) {
                s += 1;
            }
            ValLoc::Spill32(s)
        };

        mark_loc_used(loc, used_callee, max_spill);
        val_loc.insert(dst, loc);
        if end >= idx {
            active.push((dst, end, loc));
            match loc {
                ValLoc::Reg32(r) => {
                    busy_regs.insert(r);
                }
                ValLoc::Spill32(s) => {
                    busy_spills.insert(s);
                }
                ValLoc::Reg64(rlo, rhi) => {
                    busy_regs.insert(rlo);
                    busy_regs.insert(rhi);
                }
                ValLoc::Spill64(s) => {
                    busy_spills.insert(s);
                    busy_spills.insert(s + 1);
                }
            }
        }
    }

    BlockAlloc {
        val_loc,
        inline_consts,
    }
}

fn val_atom_srcs(alloc: &BlockAlloc, v: u32) -> (AtomSrc, AtomSrc) {
    if let Some(&(_, c)) = alloc.inline_consts.get(&v) {
        return (AtomSrc::Imm(c as u32), AtomSrc::Imm((c >> 32) as u32));
    }
    match alloc.val_loc[&v] {
        ValLoc::Reg32(r) => (AtomSrc::Loc(AtomLoc::Reg(r)), AtomSrc::Imm(0)),
        ValLoc::Spill32(s) => (AtomSrc::Loc(AtomLoc::Spill(s)), AtomSrc::Imm(0)),
        ValLoc::Reg64(rlo, rhi) => (
            AtomSrc::Loc(AtomLoc::Reg(rlo)),
            AtomSrc::Loc(AtomLoc::Reg(rhi)),
        ),
        ValLoc::Spill64(s) => (
            AtomSrc::Loc(AtomLoc::Spill(s)),
            AtomSrc::Loc(AtomLoc::Spill(s + 1)),
        ),
    }
}

fn val_dst_locs(alloc: &BlockAlloc, v: u32) -> (AtomLoc, Option<AtomLoc>) {
    match alloc.val_loc[&v] {
        ValLoc::Reg32(r) => (AtomLoc::Reg(r), None),
        ValLoc::Spill32(s) => (AtomLoc::Spill(s), None),
        ValLoc::Reg64(rlo, rhi) => (AtomLoc::Reg(rlo), Some(AtomLoc::Reg(rhi))),
        ValLoc::Spill64(s) => (AtomLoc::Spill(s), Some(AtomLoc::Spill(s + 1))),
    }
}

/// Materialize an `AtomSrc` into a readable physical register (returning its existing register
/// directly when it's already in a register, `REG_ZERO` for `Imm(0)` if peephole is enabled,
/// or loading into `scratch`).
fn ensure_reg(out: &mut Vec<Rv32iInstr>, src: AtomSrc, scratch: u8, peephole: bool) -> u8 {
    match src {
        AtomSrc::Loc(AtomLoc::Reg(r)) => r,
        AtomSrc::Imm(0) if peephole => REG_ZERO,
        _ => {
            emit_load_atom(out, scratch, src, peephole);
            scratch
        }
    }
}

fn emit_mask32(out: &mut Vec<Rv32iInstr>, ty: IntTy, rd: u8, rs: u8, peephole: bool) {
    match ty {
        IntTy::U8 | IntTy::I8 => {
            if peephole {
                out.push(Rv32iInstr::Andi {
                    rd,
                    rs1: rs,
                    imm12: 0xFF,
                });
            } else {
                emit_const32(out, REG_T6, 0xFF, false);
                out.push(Rv32iInstr::And {
                    rd,
                    rs1: rs,
                    rs2: REG_T6,
                });
            }
        }
        IntTy::U16 | IntTy::I16 => {
            emit_const32(out, REG_T6, 0xFFFF, peephole);
            out.push(Rv32iInstr::And {
                rd,
                rs1: rs,
                rs2: REG_T6,
            });
        }
        _ => emit_mv(out, rd, rs),
    }
}

fn emit_sext32(out: &mut Vec<Rv32iInstr>, ty: IntTy, rd: u8, rs: u8, peephole: bool) {
    match ty {
        IntTy::U8 | IntTy::I8 => {
            if peephole {
                out.push(Rv32iInstr::Slli {
                    rd,
                    rs1: rs,
                    shamt: 24,
                });
                out.push(Rv32iInstr::Srai {
                    rd,
                    rs1: rd,
                    shamt: 24,
                });
            } else {
                emit_const32(out, REG_T6, 24, false);
                out.push(Rv32iInstr::Sll {
                    rd,
                    rs1: rs,
                    rs2: REG_T6,
                });
                out.push(Rv32iInstr::Sra {
                    rd,
                    rs1: rd,
                    rs2: REG_T6,
                });
            }
        }
        IntTy::U16 | IntTy::I16 => {
            if peephole {
                out.push(Rv32iInstr::Slli {
                    rd,
                    rs1: rs,
                    shamt: 16,
                });
                out.push(Rv32iInstr::Srai {
                    rd,
                    rs1: rd,
                    shamt: 16,
                });
            } else {
                emit_const32(out, REG_T6, 16, false);
                out.push(Rv32iInstr::Sll {
                    rd,
                    rs1: rs,
                    rs2: REG_T6,
                });
                out.push(Rv32iInstr::Sra {
                    rd,
                    rs1: rd,
                    rs2: REG_T6,
                });
            }
        }
        _ => emit_mv(out, rd, rs),
    }
}

fn emit_shift_mask32(out: &mut Vec<Rv32iInstr>, ty: IntTy, rd: u8, rs: u8, peephole: bool) {
    match ty {
        IntTy::U8 | IntTy::I8 => out.push(Rv32iInstr::Andi {
            rd,
            rs1: rs,
            imm12: 7,
        }),
        IntTy::U16 | IntTy::I16 => out.push(Rv32iInstr::Andi {
            rd,
            rs1: rs,
            imm12: 15,
        }),
        _ => {
            let _ = peephole;
            emit_mv(out, rd, rs);
        }
    }
}

/// Emit a 32-bit or narrower binary operation (with immediate folding peepholes!).
fn emit_binop32(
    out: &mut Vec<Rv32iInstr>,
    op: BinOpV2,
    op_ty: IntTy,
    a_src: AtomSrc,
    b_src: AtomSrc,
    dst: AtomLoc,
    peephole: bool,
) {
    let rd = match dst {
        AtomLoc::Reg(r) => r,
        AtomLoc::Spill(_) => REG_T3,
    };

    // Peephole immediate folding for 32-bit/narrow ALU ops with constant RHS
    if peephole {
        if let AtomSrc::Imm(c) = b_src {
            let ra = ensure_reg(out, a_src, REG_T3, true);
            // Gate 2 models a 32-bit shift by its unreduced count, which only a register
            // can hold once the count exceeds 31.
            let imm_shift = op_ty.bit_width() < 32 || c == c & op_ty.shift_mask();
            match op {
                BinOpV2::Add if fits_simm12(c) => {
                    out.push(Rv32iInstr::Addi {
                        rd,
                        rs1: ra,
                        imm12: imm12_of(c),
                    });
                    emit_mask32(out, op_ty, rd, rd, true);
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::Sub if fits_simm12(0u32.wrapping_sub(c)) => {
                    out.push(Rv32iInstr::Addi {
                        rd,
                        rs1: ra,
                        imm12: imm12_of(0u32.wrapping_sub(c)),
                    });
                    emit_mask32(out, op_ty, rd, rd, true);
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::And if fits_simm12(c) => {
                    out.push(Rv32iInstr::Andi {
                        rd,
                        rs1: ra,
                        imm12: imm12_of(c),
                    });
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::Or if fits_simm12(c) => {
                    out.push(Rv32iInstr::Ori {
                        rd,
                        rs1: ra,
                        imm12: imm12_of(c),
                    });
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::Xor if fits_simm12(c) => {
                    out.push(Rv32iInstr::Xori {
                        rd,
                        rs1: ra,
                        imm12: imm12_of(c),
                    });
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::Shl if imm_shift => {
                    let sh = (c & op_ty.shift_mask()) as u8;
                    out.push(Rv32iInstr::Slli {
                        rd,
                        rs1: ra,
                        shamt: sh,
                    });
                    emit_mask32(out, op_ty, rd, rd, true);
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::ShrU if imm_shift => {
                    let sh = (c & op_ty.shift_mask()) as u8;
                    out.push(Rv32iInstr::Srli {
                        rd,
                        rs1: ra,
                        shamt: sh,
                    });
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::ShrS if imm_shift => {
                    let sh = (c & op_ty.shift_mask()) as u8;
                    emit_sext32(out, op_ty, REG_T3, ra, true);
                    out.push(Rv32iInstr::Srai {
                        rd,
                        rs1: REG_T3,
                        shamt: sh,
                    });
                    emit_mask32(out, op_ty, rd, rd, true);
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::LtU if fits_simm12(c) => {
                    out.push(Rv32iInstr::Sltiu {
                        rd,
                        rs1: ra,
                        imm12: imm12_of(c),
                    });
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::GeU if fits_simm12(c) => {
                    out.push(Rv32iInstr::Sltiu {
                        rd,
                        rs1: ra,
                        imm12: imm12_of(c),
                    });
                    out.push(Rv32iInstr::Xori {
                        rd,
                        rs1: rd,
                        imm12: 1,
                    });
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::Eq if c == 0 => {
                    out.push(Rv32iInstr::Sltiu {
                        rd,
                        rs1: ra,
                        imm12: 1,
                    });
                    emit_store_atom(out, dst, rd);
                    return;
                }
                BinOpV2::Ne if c == 0 => {
                    out.push(Rv32iInstr::Sltu {
                        rd,
                        rs1: REG_ZERO,
                        rs2: ra,
                    });
                    emit_store_atom(out, dst, rd);
                    return;
                }
                _ => {}
            }
        }
    }

    let ra = ensure_reg(out, a_src, REG_T3, peephole);
    let rb = ensure_reg(out, b_src, REG_T4, peephole);

    match op {
        BinOpV2::Add => {
            out.push(Rv32iInstr::Add {
                rd,
                rs1: ra,
                rs2: rb,
            });
            emit_mask32(out, op_ty, rd, rd, peephole);
        }
        BinOpV2::Sub => {
            out.push(Rv32iInstr::Sub {
                rd,
                rs1: ra,
                rs2: rb,
            });
            emit_mask32(out, op_ty, rd, rd, peephole);
        }
        BinOpV2::And => out.push(Rv32iInstr::And {
            rd,
            rs1: ra,
            rs2: rb,
        }),
        BinOpV2::Or => out.push(Rv32iInstr::Or {
            rd,
            rs1: ra,
            rs2: rb,
        }),
        BinOpV2::Xor => out.push(Rv32iInstr::Xor {
            rd,
            rs1: ra,
            rs2: rb,
        }),
        BinOpV2::Shl => {
            let rsh = if matches!(op_ty, IntTy::U32 | IntTy::I32) {
                rb
            } else {
                emit_shift_mask32(out, op_ty, REG_T5, rb, peephole);
                REG_T5
            };
            out.push(Rv32iInstr::Sll {
                rd,
                rs1: ra,
                rs2: rsh,
            });
            emit_mask32(out, op_ty, rd, rd, peephole);
        }
        BinOpV2::ShrU => {
            let rsh = if matches!(op_ty, IntTy::U32 | IntTy::I32) {
                rb
            } else {
                emit_shift_mask32(out, op_ty, REG_T5, rb, peephole);
                REG_T5
            };
            out.push(Rv32iInstr::Srl {
                rd,
                rs1: ra,
                rs2: rsh,
            });
        }
        BinOpV2::ShrS => {
            emit_sext32(out, op_ty, REG_T5, ra, peephole);
            let rsh = if matches!(op_ty, IntTy::U32 | IntTy::I32) {
                rb
            } else {
                emit_shift_mask32(out, op_ty, REG_T4, rb, peephole);
                REG_T4
            };
            out.push(Rv32iInstr::Sra {
                rd,
                rs1: REG_T5,
                rs2: rsh,
            });
            emit_mask32(out, op_ty, rd, rd, peephole);
        }
        BinOpV2::Eq => {
            out.push(Rv32iInstr::Xor {
                rd: REG_T5,
                rs1: ra,
                rs2: rb,
            });
            out.push(Rv32iInstr::Sltiu {
                rd,
                rs1: REG_T5,
                imm12: 1,
            });
        }
        BinOpV2::Ne => {
            out.push(Rv32iInstr::Xor {
                rd: REG_T5,
                rs1: ra,
                rs2: rb,
            });
            out.push(Rv32iInstr::Sltu {
                rd,
                rs1: REG_ZERO,
                rs2: REG_T5,
            });
        }
        BinOpV2::LtU => out.push(Rv32iInstr::Sltu {
            rd,
            rs1: ra,
            rs2: rb,
        }),
        BinOpV2::GtU => out.push(Rv32iInstr::Sltu {
            rd,
            rs1: rb,
            rs2: ra,
        }),
        BinOpV2::LeU => {
            out.push(Rv32iInstr::Sltu {
                rd,
                rs1: rb,
                rs2: ra,
            });
            out.push(Rv32iInstr::Xori {
                rd,
                rs1: rd,
                imm12: 1,
            });
        }
        BinOpV2::GeU => {
            out.push(Rv32iInstr::Sltu {
                rd,
                rs1: ra,
                rs2: rb,
            });
            out.push(Rv32iInstr::Xori {
                rd,
                rs1: rd,
                imm12: 1,
            });
        }
        BinOpV2::LtS | BinOpV2::GtS | BinOpV2::LeS | BinOpV2::GeS => {
            let sa = if matches!(op_ty, IntTy::U32 | IntTy::I32) {
                ra
            } else {
                emit_sext32(out, op_ty, REG_T3, ra, peephole);
                REG_T3
            };
            let sb = if matches!(op_ty, IntTy::U32 | IntTy::I32) {
                rb
            } else {
                emit_sext32(out, op_ty, REG_T4, rb, peephole);
                REG_T4
            };
            match op {
                BinOpV2::LtS => out.push(Rv32iInstr::Slt {
                    rd,
                    rs1: sa,
                    rs2: sb,
                }),
                BinOpV2::GtS => out.push(Rv32iInstr::Slt {
                    rd,
                    rs1: sb,
                    rs2: sa,
                }),
                BinOpV2::LeS => {
                    out.push(Rv32iInstr::Slt {
                        rd,
                        rs1: sb,
                        rs2: sa,
                    });
                    out.push(Rv32iInstr::Xori {
                        rd,
                        rs1: rd,
                        imm12: 1,
                    });
                }
                BinOpV2::GeS => {
                    out.push(Rv32iInstr::Slt {
                        rd,
                        rs1: sa,
                        rs2: sb,
                    });
                    out.push(Rv32iInstr::Xori {
                        rd,
                        rs1: rd,
                        imm12: 1,
                    });
                }
                _ => unreachable!(),
            }
        }
    }
    emit_store_atom(out, dst, rd);
}

/// Emit a 64-bit (`U64`/`I64`) binary operation using RV32I register pairs (100% branchless!).
fn emit_binop64(
    out: &mut Vec<Rv32iInstr>,
    op: BinOpV2,
    a_lo: AtomSrc,
    a_hi: AtomSrc,
    b_lo: AtomSrc,
    b_hi: AtomSrc,
    dst_lo: AtomLoc,
    dst_hi: Option<AtomLoc>,
    peephole: bool,
) {
    match op {
        BinOpV2::Add => {
            // lo = a_lo + b_lo; carry = sltu(lo, a_lo); hi = a_hi + b_hi + carry
            let r_alo = ensure_reg(out, a_lo, REG_T3, peephole);
            let r_blo = ensure_reg(out, b_lo, REG_T4, peephole);
            out.push(Rv32iInstr::Add {
                rd: REG_T5,
                rs1: r_alo,
                rs2: r_blo,
            });
            out.push(Rv32iInstr::Sltu {
                rd: REG_T6,
                rs1: REG_T5,
                rs2: r_alo,
            });
            // T5 = lo, T6 = carry
            let r_ahi = ensure_reg(out, a_hi, REG_T3, peephole);
            let r_bhi = ensure_reg(out, b_hi, REG_T4, peephole);
            out.push(Rv32iInstr::Add {
                rd: REG_T3,
                rs1: r_ahi,
                rs2: r_bhi,
            });
            out.push(Rv32iInstr::Add {
                rd: REG_T3,
                rs1: REG_T3,
                rs2: REG_T6,
            });
            emit_store_atom(out, dst_lo, REG_T5);
            emit_store_atom(out, dst_hi.unwrap(), REG_T3);
        }
        BinOpV2::Sub => {
            let r_alo = ensure_reg(out, a_lo, REG_T3, peephole);
            let r_blo = ensure_reg(out, b_lo, REG_T4, peephole);
            out.push(Rv32iInstr::Sltu {
                rd: REG_T6,
                rs1: r_alo,
                rs2: r_blo,
            });
            out.push(Rv32iInstr::Sub {
                rd: REG_T5,
                rs1: r_alo,
                rs2: r_blo,
            });
            let r_ahi = ensure_reg(out, a_hi, REG_T3, peephole);
            let r_bhi = ensure_reg(out, b_hi, REG_T4, peephole);
            out.push(Rv32iInstr::Sub {
                rd: REG_T3,
                rs1: r_ahi,
                rs2: r_bhi,
            });
            out.push(Rv32iInstr::Sub {
                rd: REG_T3,
                rs1: REG_T3,
                rs2: REG_T6,
            });
            emit_store_atom(out, dst_lo, REG_T5);
            emit_store_atom(out, dst_hi.unwrap(), REG_T3);
        }
        BinOpV2::And | BinOpV2::Or | BinOpV2::Xor => {
            let r_alo = ensure_reg(out, a_lo, REG_T3, peephole);
            let r_blo = ensure_reg(out, b_lo, REG_T4, peephole);
            match op {
                BinOpV2::And => out.push(Rv32iInstr::And {
                    rd: REG_T5,
                    rs1: r_alo,
                    rs2: r_blo,
                }),
                BinOpV2::Or => out.push(Rv32iInstr::Or {
                    rd: REG_T5,
                    rs1: r_alo,
                    rs2: r_blo,
                }),
                _ => out.push(Rv32iInstr::Xor {
                    rd: REG_T5,
                    rs1: r_alo,
                    rs2: r_blo,
                }),
            }
            let r_ahi = ensure_reg(out, a_hi, REG_T3, peephole);
            let r_bhi = ensure_reg(out, b_hi, REG_T4, peephole);
            match op {
                BinOpV2::And => out.push(Rv32iInstr::And {
                    rd: REG_T3,
                    rs1: r_ahi,
                    rs2: r_bhi,
                }),
                BinOpV2::Or => out.push(Rv32iInstr::Or {
                    rd: REG_T3,
                    rs1: r_ahi,
                    rs2: r_bhi,
                }),
                _ => out.push(Rv32iInstr::Xor {
                    rd: REG_T3,
                    rs1: r_ahi,
                    rs2: r_bhi,
                }),
            }
            emit_store_atom(out, dst_lo, REG_T5);
            emit_store_atom(out, dst_hi.unwrap(), REG_T3);
        }
        BinOpV2::Shl => {
            // Note: we only have 4 scratch regs T3..T6, and a_lo/a_hi/b_lo might be in dst_lo/dst_hi!
            // Compute hi_small into dst_hi? Wait: a_lo/a_hi/b_lo could be spilled or in regs that don't alias T3..T6,
            // EXCEPT dst_lo/dst_hi never overlap with a_lo/a_hi/b_lo until we store at the end!
            // Wait: let's compute res_lo first, save it to dst_lo ONLY after we don't need a_lo/a_hi/b_lo?
            // Even better: compute hi first using T3..T6 without touching dst_lo/dst_hi until the very end?
            // Check register count:
            //   1. Compute lo_small = a_lo << (b_lo & 31) into T3
            //   2. Compute hi_small = (a_hi << s5) | ((a_lo >>u 1) >>u (31 ^ s5)) into T4
            //   3. Compute big = (b_lo << 26) >>s 31 into T5, not_big = big ^ -1 into T6
            //   4. res_hi = (T3 & T5) | (T4 & T6) -> store into T4 (Wait: need 1 temp -> T3 still needed for res_lo!)
            //      Do: T4 = T4 & T6; T6 = T3 & T6 (res_lo!); T5 = T3 & T5; T4 = T5 | T4 (res_hi!)
            //   LOOK AT THAT REGISTER SCHEDULE — ONLY 4 SCRATCH REGS (T3, T4, T5, T6) AND ZERO SPILLS!!
            let r_blo = ensure_reg(out, b_lo, REG_T5, peephole);
            out.push(Rv32iInstr::Andi {
                rd: REG_T5,
                rs1: r_blo,
                imm12: 31,
            }); // T5 = s5
            let r_alo = ensure_reg(out, a_lo, REG_T3, peephole);
            out.push(Rv32iInstr::Sll {
                rd: REG_T3,
                rs1: r_alo,
                rs2: REG_T5,
            }); // T3 = lo_small
            let r_ahi = ensure_reg(out, a_hi, REG_T4, peephole);
            out.push(Rv32iInstr::Sll {
                rd: REG_T4,
                rs1: r_ahi,
                rs2: REG_T5,
            }); // T4 = hi_l
            // Need lo_r1 = a_lo >>u 1, inv_s5 = s5 ^ 31
            out.push(Rv32iInstr::Xori {
                rd: REG_T5,
                rs1: REG_T5,
                imm12: 31,
            }); // T5 = inv_s5
            let r_alo2 = ensure_reg(out, a_lo, REG_T6, peephole);
            out.push(Rv32iInstr::Srli {
                rd: REG_T6,
                rs1: r_alo2,
                shamt: 1,
            }); // T6 = lo_r1
            out.push(Rv32iInstr::Srl {
                rd: REG_T6,
                rs1: REG_T6,
                rs2: REG_T5,
            }); // T6 = hi_r
            out.push(Rv32iInstr::Or {
                rd: REG_T4,
                rs1: REG_T4,
                rs2: REG_T6,
            }); // T4 = hi_small
            // Now T3 = lo_small, T4 = hi_small! Compute big into T5 and not_big into T6.
            let r_blo2 = ensure_reg(out, b_lo, REG_T5, peephole);
            out.push(Rv32iInstr::Slli {
                rd: REG_T5,
                rs1: r_blo2,
                shamt: 26,
            });
            out.push(Rv32iInstr::Srai {
                rd: REG_T5,
                rs1: REG_T5,
                shamt: 31,
            }); // T5 = big
            out.push(Rv32iInstr::Xori {
                rd: REG_T6,
                rs1: REG_T5,
                imm12: 0xFFF,
            }); // T6 = not_big (sext12(0xFFF) = -1 = 0xFFFF_FFFF!)
            out.push(Rv32iInstr::And {
                rd: REG_T4,
                rs1: REG_T4,
                rs2: REG_T6,
            }); // T4 = hi_small & not_big
            out.push(Rv32iInstr::And {
                rd: REG_T6,
                rs1: REG_T3,
                rs2: REG_T6,
            }); // T6 = lo_small & not_big = res_lo!
            out.push(Rv32iInstr::And {
                rd: REG_T5,
                rs1: REG_T3,
                rs2: REG_T5,
            }); // T5 = lo_small & big
            out.push(Rv32iInstr::Or {
                rd: REG_T4,
                rs1: REG_T5,
                rs2: REG_T4,
            }); // T4 = res_hi!
            emit_store_atom(out, dst_lo, REG_T6);
            emit_store_atom(out, dst_hi.unwrap(), REG_T4);
        }
        BinOpV2::ShrU => {
            let r_blo = ensure_reg(out, b_lo, REG_T5, peephole);
            out.push(Rv32iInstr::Andi {
                rd: REG_T5,
                rs1: r_blo,
                imm12: 31,
            }); // T5 = s5
            let r_ahi = ensure_reg(out, a_hi, REG_T3, peephole);
            out.push(Rv32iInstr::Srl {
                rd: REG_T3,
                rs1: r_ahi,
                rs2: REG_T5,
            }); // T3 = hi_small
            let r_alo = ensure_reg(out, a_lo, REG_T4, peephole);
            out.push(Rv32iInstr::Srl {
                rd: REG_T4,
                rs1: r_alo,
                rs2: REG_T5,
            }); // T4 = lo_r
            out.push(Rv32iInstr::Xori {
                rd: REG_T5,
                rs1: REG_T5,
                imm12: 31,
            }); // T5 = inv_s5
            let r_ahi2 = ensure_reg(out, a_hi, REG_T6, peephole);
            out.push(Rv32iInstr::Slli {
                rd: REG_T6,
                rs1: r_ahi2,
                shamt: 1,
            });
            out.push(Rv32iInstr::Sll {
                rd: REG_T6,
                rs1: REG_T6,
                rs2: REG_T5,
            }); // T6 = lo_l
            out.push(Rv32iInstr::Or {
                rd: REG_T4,
                rs1: REG_T4,
                rs2: REG_T6,
            }); // T4 = lo_small
            let r_blo2 = ensure_reg(out, b_lo, REG_T5, peephole);
            out.push(Rv32iInstr::Slli {
                rd: REG_T5,
                rs1: r_blo2,
                shamt: 26,
            });
            out.push(Rv32iInstr::Srai {
                rd: REG_T5,
                rs1: REG_T5,
                shamt: 31,
            }); // T5 = big
            out.push(Rv32iInstr::Xori {
                rd: REG_T6,
                rs1: REG_T5,
                imm12: 0xFFF,
            }); // T6 = not_big
            out.push(Rv32iInstr::And {
                rd: REG_T4,
                rs1: REG_T4,
                rs2: REG_T6,
            }); // T4 = lo_small & not_big
            out.push(Rv32iInstr::And {
                rd: REG_T6,
                rs1: REG_T3,
                rs2: REG_T6,
            }); // T6 = hi_small & not_big = res_hi!
            out.push(Rv32iInstr::And {
                rd: REG_T5,
                rs1: REG_T3,
                rs2: REG_T5,
            }); // T5 = hi_small & big
            out.push(Rv32iInstr::Or {
                rd: REG_T4,
                rs1: REG_T5,
                rs2: REG_T4,
            }); // T4 = res_lo!
            emit_store_atom(out, dst_lo, REG_T4);
            emit_store_atom(out, dst_hi.unwrap(), REG_T6);
        }
        BinOpV2::ShrS => {
            emit_shrs64(out, a_lo, a_hi, b_lo, dst_lo, dst_hi.unwrap(), peephole);
        }
        BinOpV2::Eq | BinOpV2::Ne => {
            let r_alo = ensure_reg(out, a_lo, REG_T3, peephole);
            let r_blo = ensure_reg(out, b_lo, REG_T4, peephole);
            out.push(Rv32iInstr::Xor {
                rd: REG_T5,
                rs1: r_alo,
                rs2: r_blo,
            });
            let r_ahi = ensure_reg(out, a_hi, REG_T3, peephole);
            let r_bhi = ensure_reg(out, b_hi, REG_T4, peephole);
            out.push(Rv32iInstr::Xor {
                rd: REG_T3,
                rs1: r_ahi,
                rs2: r_bhi,
            });
            out.push(Rv32iInstr::Or {
                rd: REG_T5,
                rs1: REG_T5,
                rs2: REG_T3,
            });
            if op == BinOpV2::Eq {
                out.push(Rv32iInstr::Sltiu {
                    rd: REG_T3,
                    rs1: REG_T5,
                    imm12: 1,
                });
            } else {
                out.push(Rv32iInstr::Sltu {
                    rd: REG_T3,
                    rs1: REG_ZERO,
                    rs2: REG_T5,
                });
            }
            emit_store_atom(out, dst_lo, REG_T3);
        }
        BinOpV2::LtU | BinOpV2::GtU | BinOpV2::LeU | BinOpV2::GeU
        | BinOpV2::LtS | BinOpV2::GtS | BinOpV2::LeS | BinOpV2::GeS => {
            let swap = matches!(op, BinOpV2::GtU | BinOpV2::LeU | BinOpV2::GtS | BinOpV2::LeS);
            let invert = matches!(op, BinOpV2::LeU | BinOpV2::GeU | BinOpV2::LeS | BinOpV2::GeS);
            let signed = matches!(op, BinOpV2::LtS | BinOpV2::GtS | BinOpV2::LeS | BinOpV2::GeS);
            let (x_lo, x_hi, y_lo, y_hi) = if swap {
                (b_lo, b_hi, a_lo, a_hi)
            } else {
                (a_lo, a_hi, b_lo, b_hi)
            };
            let r_xhi = ensure_reg(out, x_hi, REG_T3, peephole);
            let r_yhi = ensure_reg(out, y_hi, REG_T4, peephole);
            if signed {
                out.push(Rv32iInstr::Slt {
                    rd: REG_T5,
                    rs1: r_xhi,
                    rs2: r_yhi,
                });
            } else {
                out.push(Rv32iInstr::Sltu {
                    rd: REG_T5,
                    rs1: r_xhi,
                    rs2: r_yhi,
                });
            }
            out.push(Rv32iInstr::Xor {
                rd: REG_T6,
                rs1: r_xhi,
                rs2: r_yhi,
            });
            out.push(Rv32iInstr::Sltiu {
                rd: REG_T6,
                rs1: REG_T6,
                imm12: 1,
            }); // T6 = hi_eq
            let r_xlo = ensure_reg(out, x_lo, REG_T3, peephole);
            let r_ylo = ensure_reg(out, y_lo, REG_T4, peephole);
            out.push(Rv32iInstr::Sltu {
                rd: REG_T3,
                rs1: r_xlo,
                rs2: r_ylo,
            });
            out.push(Rv32iInstr::And {
                rd: REG_T6,
                rs1: REG_T6,
                rs2: REG_T3,
            });
            out.push(Rv32iInstr::Or {
                rd: REG_T3,
                rs1: REG_T5,
                rs2: REG_T6,
            });
            if invert {
                out.push(Rv32iInstr::Xori {
                    rd: REG_T3,
                    rs1: REG_T3,
                    imm12: 1,
                });
            }
            emit_store_atom(out, dst_lo, REG_T3);
        }
    }
}

/// Clean ShrS 64-bit helper (stores res_lo to dst_lo safely since dst_lo never aliases a_hi!).
fn emit_shrs64(
    out: &mut Vec<Rv32iInstr>,
    a_lo: AtomSrc,
    a_hi: AtomSrc,
    b_lo: AtomSrc,
    dst_lo: AtomLoc,
    dst_hi: AtomLoc,
    peephole: bool,
) {
    let r_blo = ensure_reg(out, b_lo, REG_T5, peephole);
    out.push(Rv32iInstr::Andi {
        rd: REG_T5,
        rs1: r_blo,
        imm12: 31,
    }); // T5 = s5
    let r_ahi = ensure_reg(out, a_hi, REG_T3, peephole);
    out.push(Rv32iInstr::Sra {
        rd: REG_T3,
        rs1: r_ahi,
        rs2: REG_T5,
    }); // T3 = hi_small
    let r_alo = ensure_reg(out, a_lo, REG_T4, peephole);
    out.push(Rv32iInstr::Srl {
        rd: REG_T4,
        rs1: r_alo,
        rs2: REG_T5,
    }); // T4 = lo_r
    out.push(Rv32iInstr::Xori {
        rd: REG_T5,
        rs1: REG_T5,
        imm12: 31,
    }); // T5 = inv_s5
    let r_ahi2 = ensure_reg(out, a_hi, REG_T6, peephole);
    out.push(Rv32iInstr::Slli {
        rd: REG_T6,
        rs1: r_ahi2,
        shamt: 1,
    });
    out.push(Rv32iInstr::Sll {
        rd: REG_T6,
        rs1: REG_T6,
        rs2: REG_T5,
    });
    out.push(Rv32iInstr::Or {
        rd: REG_T4,
        rs1: REG_T4,
        rs2: REG_T6,
    }); // T4 = lo_small
    let r_blo2 = ensure_reg(out, b_lo, REG_T5, peephole);
    out.push(Rv32iInstr::Slli {
        rd: REG_T5,
        rs1: r_blo2,
        shamt: 26,
    });
    out.push(Rv32iInstr::Srai {
        rd: REG_T5,
        rs1: REG_T5,
        shamt: 31,
    }); // T5 = big
    out.push(Rv32iInstr::Xori {
        rd: REG_T6,
        rs1: REG_T5,
        imm12: 0xFFF,
    }); // T6 = not_big
    // Finish res_lo = (hi_small & big) | (lo_small & not_big):
    out.push(Rv32iInstr::And {
        rd: REG_T4,
        rs1: REG_T4,
        rs2: REG_T6,
    }); // T4 = lo_small & not_big
    // Store hi_small & not_big into T6 (consuming not_big), wait: we also need hi_small & big!
    // Compute hi_small & big FIRST? No: we can store res_lo to dst_lo!
    // Let's keep T3 = hi_small, T4 = lo_small & not_big, T5 = big, T6 = not_big:
    //   1. T3 is hi_small; save hi_small & not_big into T6 (T6 = T3 & T6)
    //   2. T3 = T3 & T5 (hi_small & big)
    //   3. T4 = T3 | T4 (res_lo!) -> store into dst_lo! (dst_lo != a_hi because a_hi is live at this instr!)
    //   4. Now T3 is free! Load a_hi -> T3, srai T3, T3, 31 (sign), T5 = T3 & T5 (sign & big), T6 = T5 | T6 (res_hi!) -> store into dst_hi!
    out.push(Rv32iInstr::And {
        rd: REG_T6,
        rs1: REG_T3,
        rs2: REG_T6,
    }); // T6 = hi_small & not_big
    out.push(Rv32iInstr::And {
        rd: REG_T3,
        rs1: REG_T3,
        rs2: REG_T5,
    }); // T3 = hi_small & big
    out.push(Rv32iInstr::Or {
        rd: REG_T4,
        rs1: REG_T3,
        rs2: REG_T4,
    }); // T4 = res_lo
    emit_store_atom(out, dst_lo, REG_T4);
    let r_ahi3 = ensure_reg(out, a_hi, REG_T3, peephole);
    out.push(Rv32iInstr::Srai {
        rd: REG_T3,
        rs1: r_ahi3,
        shamt: 31,
    }); // T3 = sign
    out.push(Rv32iInstr::And {
        rd: REG_T5,
        rs1: REG_T3,
        rs2: REG_T5,
    }); // T5 = sign & big
    out.push(Rv32iInstr::Or {
        rd: REG_T6,
        rs1: REG_T5,
        rs2: REG_T6,
    }); // T6 = res_hi
    emit_store_atom(out, dst_hi, REG_T6);
}

/// Emit untrusted register-allocated + peephole-optimized RV32I machine code and its
/// verification witness (`Rv32iPlan`) for a valid `MiniIR v2` module.
pub fn codegen_rv32i_v2(m: &ModuleV2, opts: CodegenOpts) -> Result<(Rv32iPlan, Vec<u8>), String> {
    if opts.enable_regalloc && opts.enable_peephole {
        return crate::rv32i_codegen::codegen_module(m);
    }
    let has_mem = m.mem_size > 0;
    let mut prog: Vec<Rv32iInstr> = Vec::new();
    let mut patches: Vec<Patch> = Vec::new();
    let mut func_plans: Vec<Rv32iFuncPlan> = Vec::with_capacity(m.functions.len());

    // Precompute block param locations & per-function frame sizes
    struct FuncPre {
        param_locs: Vec<Vec<ValLoc>>,
        block_allocs: Vec<BlockAlloc>,
        saved_regs: Vec<u8>,
        spill_slots: u32,
        frame_bytes: u32,
    }
    let mut func_pres: Vec<FuncPre> = Vec::with_capacity(m.functions.len());
    for f in &m.functions {
        let mut used_callee: HashSet<u8> = HashSet::new();
        if has_mem {
            used_callee.insert(REG_S11);
        }
        let mut max_spill = 0u32;
        let param_locs = alloc_block_param_locs(f, has_mem, opts, &mut used_callee, &mut max_spill);
        let mut block_allocs = Vec::with_capacity(f.blocks.len());
        for (bi, block) in f.blocks.iter().enumerate() {
            let alloc = alloc_block_values(
                f,
                block,
                &param_locs[bi],
                has_mem,
                opts,
                &mut used_callee,
                &mut max_spill,
            );
            block_allocs.push(alloc);
        }
        let mut saved_regs: Vec<u8> = used_callee.into_iter().collect();
        saved_regs.sort();
        let raw_bytes = (max_spill + saved_regs.len() as u32 + 1) * 4;
        let frame_bytes = ((raw_bytes + 15) / 16) * 16;
        let frame_bytes = frame_bytes.max(16);
        if frame_bytes > 1024 {
            return Err(format!("frame_bytes {} exceeds 1024", frame_bytes));
        }
        func_pres.push(FuncPre {
            param_locs,
            block_allocs,
            saved_regs,
            spill_slots: max_spill,
            frame_bytes,
        });
    }

    for (fi, f) in m.functions.iter().enumerate() {
        let pre = &func_pres[fi];
        let entry_idx = prog.len() as u32;

        // 1. Prologue: allocate stack frame, save ra and callee-saved regs
        let neg_frame_imm12 = (0u32.wrapping_sub(pre.frame_bytes)) & 0xFFF;
        prog.push(Rv32iInstr::Addi {
            rd: REG_SP,
            rs1: REG_SP,
            imm12: neg_frame_imm12,
        });
        prog.push(Rv32iInstr::Sw {
            rs1: REG_SP,
            rs2: REG_RA,
            imm12: pre.frame_bytes - 4,
        });
        for (k, &sr) in pre.saved_regs.iter().enumerate() {
            prog.push(Rv32iInstr::Sw {
                rs1: REG_SP,
                rs2: sr,
                imm12: pre.frame_bytes - 8 - (k as u32) * 4,
            });
        }

        // Move incoming ABI args (and mem_base -> s11) into block[0].param_locs
        let mut pro_moves: Vec<(AtomSrc, AtomLoc)> = Vec::new();
        let mut cur_arg_reg = if has_mem {
            pro_moves.push((AtomSrc::Loc(AtomLoc::Reg(REG_A0)), AtomLoc::Reg(REG_S11)));
            REG_A1
        } else {
            REG_A0
        };
        for (&p, &loc) in f.blocks[0].params.iter().zip(pre.param_locs[0].iter()) {
            let is64 = f.value_types[p as usize].is_64();
            if is64 {
                if cur_arg_reg > 16 {
                    return Err("exceeds ILP32 a0..a7 register arguments".into());
                }
                match loc {
                    ValLoc::Reg64(rlo, rhi) => {
                        pro_moves.push((AtomSrc::Loc(AtomLoc::Reg(cur_arg_reg)), AtomLoc::Reg(rlo)));
                        pro_moves.push((
                            AtomSrc::Loc(AtomLoc::Reg(cur_arg_reg + 1)),
                            AtomLoc::Reg(rhi),
                        ));
                    }
                    ValLoc::Spill64(s) => {
                        pro_moves
                            .push((AtomSrc::Loc(AtomLoc::Reg(cur_arg_reg)), AtomLoc::Spill(s)));
                        pro_moves.push((
                            AtomSrc::Loc(AtomLoc::Reg(cur_arg_reg + 1)),
                            AtomLoc::Spill(s + 1),
                        ));
                    }
                    _ => unreachable!(),
                }
                cur_arg_reg += 2;
            } else {
                if cur_arg_reg > 17 {
                    return Err("exceeds ILP32 a0..a7 register arguments".into());
                }
                match loc {
                    ValLoc::Reg32(r) => {
                        pro_moves.push((AtomSrc::Loc(AtomLoc::Reg(cur_arg_reg)), AtomLoc::Reg(r)));
                    }
                    ValLoc::Spill32(s) => {
                        pro_moves
                            .push((AtomSrc::Loc(AtomLoc::Reg(cur_arg_reg)), AtomLoc::Spill(s)));
                    }
                    _ => unreachable!(),
                }
                cur_arg_reg += 1;
            }
        }
        emit_parallel_moves(&mut prog, &pro_moves, opts.enable_peephole);

        // 2. Emit each basic block
        let mut block_plans: Vec<Rv32iBlockPlan> = Vec::with_capacity(f.blocks.len());
        for (bi, block) in f.blocks.iter().enumerate() {
            let start_idx = prog.len() as u32;
            let alloc = &pre.block_allocs[bi];

            for instr in &block.instrs {
                match instr {
                    InstrV2::Const { dst, ty, val } => {
                        if alloc.inline_consts.contains_key(dst) {
                            continue;
                        }
                        let masked = mask_val(*ty, *val);
                        let (dlo, dhi) = val_dst_locs(alloc, *dst);
                        let mut mv = vec![(AtomSrc::Imm(masked as u32), dlo)];
                        if let Some(hi_loc) = dhi {
                            mv.push((AtomSrc::Imm((masked >> 32) as u32), hi_loc));
                        }
                        emit_parallel_moves(&mut prog, &mv, opts.enable_peephole);
                    }
                    InstrV2::Copy { dst, src } => {
                        let (slo, shi) = val_atom_srcs(alloc, *src);
                        let (dlo, dhi) = val_dst_locs(alloc, *dst);
                        let mut mv = vec![(slo, dlo)];
                        if let Some(hi_loc) = dhi {
                            mv.push((shi, hi_loc));
                        }
                        emit_parallel_moves(&mut prog, &mv, opts.enable_peephole);
                    }
                    InstrV2::Binary {
                        dst,
                        op,
                        op_ty,
                        lhs,
                        rhs,
                    } => {
                        let (alo, ahi) = val_atom_srcs(alloc, *lhs);
                        let (blo, bhi) = val_atom_srcs(alloc, *rhs);
                        let (dlo, dhi) = val_dst_locs(alloc, *dst);
                        if op_ty.is_64() {
                            if *op == BinOpV2::ShrS {
                                emit_shrs64(
                                    &mut prog,
                                    alo,
                                    ahi,
                                    blo,
                                    dlo,
                                    dhi.unwrap(),
                                    opts.enable_peephole,
                                );
                            } else {
                                emit_binop64(
                                    &mut prog,
                                    *op,
                                    alo,
                                    ahi,
                                    blo,
                                    bhi,
                                    dlo,
                                    dhi,
                                    opts.enable_peephole,
                                );
                            }
                        } else {
                            emit_binop32(
                                &mut prog,
                                *op,
                                *op_ty,
                                alo,
                                blo,
                                dlo,
                                opts.enable_peephole,
                            );
                        }
                    }
                    InstrV2::Cast {
                        dst,
                        op,
                        src_ty,
                        dst_ty,
                        src,
                    } => {
                        let (slo, shi) = val_atom_srcs(alloc, *src);
                        let (dlo, dhi) = val_dst_locs(alloc, *dst);
                        match op {
                            CastOp::ZExt => {
                                let mut mv = vec![(slo, dlo)];
                                if let Some(hi_loc) = dhi {
                                    mv.push((AtomSrc::Imm(0), hi_loc));
                                }
                                emit_parallel_moves(&mut prog, &mv, opts.enable_peephole);
                            }
                            CastOp::SExt => {
                                let rs = ensure_reg(&mut prog, slo, REG_T3, opts.enable_peephole);
                                emit_sext32(&mut prog, *src_ty, REG_T3, rs, opts.enable_peephole);
                                if dst_ty.is_64() {
                                    prog.push(Rv32iInstr::Srai {
                                        rd: REG_T4,
                                        rs1: REG_T3,
                                        shamt: 31,
                                    });
                                    emit_store_atom(&mut prog, dlo, REG_T3);
                                    emit_store_atom(&mut prog, dhi.unwrap(), REG_T4);
                                } else {
                                    emit_mask32(
                                        &mut prog,
                                        *dst_ty,
                                        REG_T3,
                                        REG_T3,
                                        opts.enable_peephole,
                                    );
                                    emit_store_atom(&mut prog, dlo, REG_T3);
                                }
                            }
                            CastOp::Trunc => {
                                let rs = ensure_reg(&mut prog, slo, REG_T3, opts.enable_peephole);
                                emit_mask32(&mut prog, *dst_ty, REG_T3, rs, opts.enable_peephole);
                                emit_store_atom(&mut prog, dlo, REG_T3);
                            }
                            CastOp::Bitcast => {
                                let mut mv = vec![(slo, dlo)];
                                if let Some(hi_loc) = dhi {
                                    mv.push((shi, hi_loc));
                                }
                                emit_parallel_moves(&mut prog, &mv, opts.enable_peephole);
                            }
                        }
                    }
                    InstrV2::Load {
                        dst,
                        width,
                        signed,
                        dst_ty,
                        addr,
                    } => {
                        let (addr_src, _) = val_atom_srcs(alloc, *addr);
                        let (dlo, dhi) = val_dst_locs(alloc, *dst);
                        // Compute (base_reg, imm12_lo, supports_plus4_imm)
                        let (base_reg, imm_lo) = match addr_src {
                            AtomSrc::Imm(c)
                                if opts.enable_peephole
                                    && fits_simm12(c)
                                    && (*width != MemWidth::DWord
                                        || fits_simm12(c.wrapping_add(4))) =>
                            {
                                (REG_S11, c)
                            }
                            _ => {
                                let r_off =
                                    ensure_reg(&mut prog, addr_src, REG_T3, opts.enable_peephole);
                                prog.push(Rv32iInstr::Add {
                                    rd: REG_T3,
                                    rs1: REG_S11,
                                    rs2: r_off,
                                });
                                (REG_T3, 0)
                            }
                        };
                        match width {
                            MemWidth::Byte => {
                                if *signed && dst_ty.bit_width() > 8 {
                                    prog.push(Rv32iInstr::Lb {
                                        rd: REG_T4,
                                        rs1: base_reg,
                                        imm12: imm12_of(imm_lo),
                                    });
                                    if dst_ty.is_64() {
                                        prog.push(Rv32iInstr::Srai {
                                            rd: REG_T5,
                                            rs1: REG_T4,
                                            shamt: 31,
                                        });
                                        emit_store_atom(&mut prog, dlo, REG_T4);
                                        emit_store_atom(&mut prog, dhi.unwrap(), REG_T5);
                                    } else {
                                        emit_mask32(
                                            &mut prog,
                                            *dst_ty,
                                            REG_T4,
                                            REG_T4,
                                            opts.enable_peephole,
                                        );
                                        emit_store_atom(&mut prog, dlo, REG_T4);
                                    }
                                } else {
                                    let rd = match dlo {
                                        AtomLoc::Reg(r) => r,
                                        AtomLoc::Spill(_) => REG_T4,
                                    };
                                    prog.push(Rv32iInstr::Lbu {
                                        rd,
                                        rs1: base_reg,
                                        imm12: imm12_of(imm_lo),
                                    });
                                    emit_store_atom(&mut prog, dlo, rd);
                                    if let Some(hi_loc) = dhi {
                                        emit_parallel_moves(
                                            &mut prog,
                                            &[(AtomSrc::Imm(0), hi_loc)],
                                            opts.enable_peephole,
                                        );
                                    }
                                }
                            }
                            MemWidth::Half => {
                                if *signed && dst_ty.bit_width() > 16 {
                                    prog.push(Rv32iInstr::Lh {
                                        rd: REG_T4,
                                        rs1: base_reg,
                                        imm12: imm12_of(imm_lo),
                                    });
                                    if dst_ty.is_64() {
                                        prog.push(Rv32iInstr::Srai {
                                            rd: REG_T5,
                                            rs1: REG_T4,
                                            shamt: 31,
                                        });
                                        emit_store_atom(&mut prog, dlo, REG_T4);
                                        emit_store_atom(&mut prog, dhi.unwrap(), REG_T5);
                                    } else {
                                        emit_store_atom(&mut prog, dlo, REG_T4);
                                    }
                                } else {
                                    let rd = match dlo {
                                        AtomLoc::Reg(r) => r,
                                        AtomLoc::Spill(_) => REG_T4,
                                    };
                                    prog.push(Rv32iInstr::Lhu {
                                        rd,
                                        rs1: base_reg,
                                        imm12: imm12_of(imm_lo),
                                    });
                                    emit_store_atom(&mut prog, dlo, rd);
                                    if let Some(hi_loc) = dhi {
                                        emit_parallel_moves(
                                            &mut prog,
                                            &[(AtomSrc::Imm(0), hi_loc)],
                                            opts.enable_peephole,
                                        );
                                    }
                                }
                            }
                            MemWidth::Word => {
                                let rd = match dlo {
                                    AtomLoc::Reg(r) if !dst_ty.is_64() => r,
                                    _ => REG_T4,
                                };
                                prog.push(Rv32iInstr::Lw {
                                    rd,
                                    rs1: base_reg,
                                    imm12: imm12_of(imm_lo),
                                });
                                if *signed && dst_ty.is_64() {
                                    prog.push(Rv32iInstr::Srai {
                                        rd: REG_T5,
                                        rs1: rd,
                                        shamt: 31,
                                    });
                                    emit_store_atom(&mut prog, dlo, rd);
                                    emit_store_atom(&mut prog, dhi.unwrap(), REG_T5);
                                } else {
                                    emit_store_atom(&mut prog, dlo, rd);
                                    if let Some(hi_loc) = dhi {
                                        emit_parallel_moves(
                                            &mut prog,
                                            &[(AtomSrc::Imm(0), hi_loc)],
                                            opts.enable_peephole,
                                        );
                                    }
                                }
                            }
                            MemWidth::DWord => {
                                prog.push(Rv32iInstr::Lw {
                                    rd: REG_T4,
                                    rs1: base_reg,
                                    imm12: imm12_of(imm_lo),
                                });
                                prog.push(Rv32iInstr::Lw {
                                    rd: REG_T5,
                                    rs1: base_reg,
                                    imm12: imm12_of(imm_lo.wrapping_add(4)),
                                });
                                emit_store_atom(&mut prog, dlo, REG_T4);
                                emit_store_atom(&mut prog, dhi.unwrap(), REG_T5);
                            }
                        }
                    }
                    InstrV2::Store { width, addr, val } => {
                        let (addr_src, _) = val_atom_srcs(alloc, *addr);
                        let (vlo, vhi) = val_atom_srcs(alloc, *val);
                        let (base_reg, imm_lo) = match addr_src {
                            AtomSrc::Imm(c)
                                if opts.enable_peephole
                                    && fits_simm12(c)
                                    && (*width != MemWidth::DWord
                                        || fits_simm12(c.wrapping_add(4))) =>
                            {
                                (REG_S11, c)
                            }
                            _ => {
                                let r_off =
                                    ensure_reg(&mut prog, addr_src, REG_T3, opts.enable_peephole);
                                prog.push(Rv32iInstr::Add {
                                    rd: REG_T3,
                                    rs1: REG_S11,
                                    rs2: r_off,
                                });
                                (REG_T3, 0)
                            }
                        };
                        match width {
                            MemWidth::Byte => {
                                let rv = ensure_reg(&mut prog, vlo, REG_T4, opts.enable_peephole);
                                prog.push(Rv32iInstr::Sb {
                                    rs1: base_reg,
                                    rs2: rv,
                                    imm12: imm12_of(imm_lo),
                                });
                            }
                            MemWidth::Half => {
                                let rv = ensure_reg(&mut prog, vlo, REG_T4, opts.enable_peephole);
                                prog.push(Rv32iInstr::Sh {
                                    rs1: base_reg,
                                    rs2: rv,
                                    imm12: imm12_of(imm_lo),
                                });
                            }
                            MemWidth::Word => {
                                let rv = ensure_reg(&mut prog, vlo, REG_T4, opts.enable_peephole);
                                prog.push(Rv32iInstr::Sw {
                                    rs1: base_reg,
                                    rs2: rv,
                                    imm12: imm12_of(imm_lo),
                                });
                            }
                            MemWidth::DWord => {
                                let rv_lo =
                                    ensure_reg(&mut prog, vlo, REG_T4, opts.enable_peephole);
                                prog.push(Rv32iInstr::Sw {
                                    rs1: base_reg,
                                    rs2: rv_lo,
                                    imm12: imm12_of(imm_lo),
                                });
                                let rv_hi =
                                    ensure_reg(&mut prog, vhi, REG_T4, opts.enable_peephole);
                                prog.push(Rv32iInstr::Sw {
                                    rs1: base_reg,
                                    rs2: rv_hi,
                                    imm12: imm12_of(imm_lo.wrapping_add(4)),
                                });
                            }
                        }
                    }
                    InstrV2::Call { dst, callee, args } => {
                        let mut call_moves: Vec<(AtomSrc, AtomLoc)> = Vec::new();
                        let mut cur_r = if has_mem {
                            call_moves
                                .push((AtomSrc::Loc(AtomLoc::Reg(REG_S11)), AtomLoc::Reg(REG_A0)));
                            REG_A1
                        } else {
                            REG_A0
                        };
                        for &a in args {
                            let (alo, ahi) = val_atom_srcs(alloc, a);
                            if f.value_types[a as usize].is_64() {
                                call_moves.push((alo, AtomLoc::Reg(cur_r)));
                                call_moves.push((ahi, AtomLoc::Reg(cur_r + 1)));
                                cur_r += 2;
                            } else {
                                call_moves.push((alo, AtomLoc::Reg(cur_r)));
                                cur_r += 1;
                            }
                        }
                        emit_parallel_moves(&mut prog, &call_moves, opts.enable_peephole);
                        let call_idx = prog.len();
                        prog.push(Rv32iInstr::Jal {
                            rd: REG_RA,
                            imm21: 0,
                        });
                        patches.push(Patch {
                            instr_idx: call_idx,
                            kind: PatchKind::CallFunc {
                                callee: *callee as usize,
                            },
                        });
                        let (dlo, dhi) = val_dst_locs(alloc, *dst);
                        let mut ret_moves = vec![(AtomSrc::Loc(AtomLoc::Reg(REG_A0)), dlo)];
                        if let Some(hi_loc) = dhi {
                            ret_moves.push((AtomSrc::Loc(AtomLoc::Reg(REG_A1)), hi_loc));
                        }
                        emit_parallel_moves(&mut prog, &ret_moves, opts.enable_peephole);
                    }
                }
            }

            // 3. Emit block terminator
            let mut br_idx = 0u32;
            let mut else_stub_idx = 0u32;
            match &block.term {
                // Lower `TermV2::Trap` to an inline self-loop (`jal x0, 0`, `0x0000006F`)
                // inside `.text` with no epilogue; `trap_pc` is always distinct from `halt_pc`
                // and `ra`, and exits cleanly with empty exception trace on Sail 0.17 / `rrs-lib`.
                TermV2::Trap => {
                    prog.push(Rv32iInstr::Jal {
                        rd: REG_ZERO,
                        imm21: 0,
                    });
                }
                TermV2::Return { val } => {
                    let (vlo, vhi) = val_atom_srcs(alloc, *val);
                    let mut ret_moves = vec![(vlo, AtomLoc::Reg(REG_A0))];
                    if f.ret_ty.is_64() {
                        ret_moves.push((vhi, AtomLoc::Reg(REG_A1)));
                    }
                    emit_parallel_moves(&mut prog, &ret_moves, opts.enable_peephole);
                    // Epilogue
                    for (k, &sr) in pre.saved_regs.iter().enumerate() {
                        prog.push(Rv32iInstr::Lw {
                            rd: sr,
                            rs1: REG_SP,
                            imm12: pre.frame_bytes - 8 - (k as u32) * 4,
                        });
                    }
                    prog.push(Rv32iInstr::Lw {
                        rd: REG_RA,
                        rs1: REG_SP,
                        imm12: pre.frame_bytes - 4,
                    });
                    prog.push(Rv32iInstr::Addi {
                        rd: REG_SP,
                        rs1: REG_SP,
                        imm12: pre.frame_bytes,
                    });
                    prog.push(Rv32iInstr::Jalr {
                        rd: REG_ZERO,
                        rs1: REG_RA,
                        imm12: 0,
                    });
                }
                TermV2::Jump { target, args } => {
                    let ti = *target as usize;
                    let edge_moves =
                        build_edge_moves(alloc, args, &pre.param_locs[ti]);
                    emit_parallel_moves(&mut prog, &edge_moves, opts.enable_peephole);
                    // Peephole fallthrough elimination: omit `jal x0` if target is the very next block!
                    if !(opts.enable_peephole && ti == bi + 1) {
                        let j_idx = prog.len();
                        prog.push(Rv32iInstr::Jal {
                            rd: REG_ZERO,
                            imm21: 0,
                        });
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
                    let (clo, chi) = val_atom_srcs(alloc, *cond);
                    let cond_reg = if f.value_types[*cond as usize].is_64() {
                        let rlo = ensure_reg(&mut prog, clo, REG_T3, opts.enable_peephole);
                        let rhi = ensure_reg(&mut prog, chi, REG_T4, opts.enable_peephole);
                        prog.push(Rv32iInstr::Or {
                            rd: REG_T3,
                            rs1: rlo,
                            rs2: rhi,
                        });
                        REG_T3
                    } else {
                        ensure_reg(&mut prog, clo, REG_T3, opts.enable_peephole)
                    };

                    // Choose polarity so if `then_target == bi + 1`, we put `then` second to fall through!
                    let use_bne = opts.enable_peephole
                        && (*then_target as usize == bi + 1)
                        && (*else_target as usize != bi + 1);

                    let b_idx = prog.len();
                    br_idx = b_idx as u32;
                    prog.push(if use_bne {
                        Rv32iInstr::Bne {
                            rs1: cond_reg,
                            rs2: REG_ZERO,
                            imm13: 0,
                        }
                    } else {
                        Rv32iInstr::Beq {
                            rs1: cond_reg,
                            rs2: REG_ZERO,
                            imm13: 0,
                        }
                    });
                    patches.push(Patch {
                        instr_idx: b_idx,
                        kind: PatchKind::BranchToStub2 {
                            func_idx: fi,
                            block_idx: bi,
                            is_bne: use_bne,
                            cond_reg,
                        },
                    });

                    let (first_t, first_args, second_t, second_args) = if use_bne {
                        (*else_target as usize, else_args, *then_target as usize, then_args)
                    } else {
                        (*then_target as usize, then_args, *else_target as usize, else_args)
                    };

                    // First edge stub (falls through from branch; always needs `jal` over stub2)
                    let mv1 = build_edge_moves(alloc, first_args, &pre.param_locs[first_t]);
                    emit_parallel_moves(&mut prog, &mv1, opts.enable_peephole);
                    let j1_idx = prog.len();
                    prog.push(Rv32iInstr::Jal {
                        rd: REG_ZERO,
                        imm21: 0,
                    });
                    patches.push(Patch {
                        instr_idx: j1_idx,
                        kind: PatchKind::JumpBlock {
                            func_idx: fi,
                            target_block: first_t,
                        },
                    });

                    // Second edge stub (target of beq/bne; can fall through into `bi + 1`!)
                    else_stub_idx = prog.len() as u32;
                    let mv2 = build_edge_moves(alloc, second_args, &pre.param_locs[second_t]);
                    emit_parallel_moves(&mut prog, &mv2, opts.enable_peephole);
                    if !(opts.enable_peephole && second_t == bi + 1) {
                        let j2_idx = prog.len();
                        prog.push(Rv32iInstr::Jal {
                            rd: REG_ZERO,
                            imm21: 0,
                        });
                        patches.push(Patch {
                            instr_idx: j2_idx,
                            kind: PatchKind::JumpBlock {
                                func_idx: fi,
                                target_block: second_t,
                            },
                        });
                    }
                }
            }

            let end_idx = prog.len() as u32;
            block_plans.push(Rv32iBlockPlan {
                start_idx,
                end_idx,
                br_idx,
                else_stub_idx,
                param_locs: pre.param_locs[bi].clone(),
            });
        }

        func_plans.push(Rv32iFuncPlan {
            entry_idx,
            frame_bytes: pre.frame_bytes,
            spill_slots: pre.spill_slots,
            saved_regs: pre.saved_regs.clone(),
            blocks: block_plans,
        });
    }

    // 4. Patch all branch, jump, and call PC-relative offsets
    for patch in patches {
        let pc_b = (patch.instr_idx as i64) * 4;
        match patch.kind {
            PatchKind::JumpBlock {
                func_idx,
                target_block,
            } => {
                let dst_b = (func_plans[func_idx].blocks[target_block].start_idx as i64) * 4;
                let diff = dst_b - pc_b;
                if !(-1048576..=1048574).contains(&diff) || (diff & 1) != 0 {
                    return Err("jump offset out of RV32I J-type range".into());
                }
                prog[patch.instr_idx] = Rv32iInstr::Jal {
                    rd: REG_ZERO,
                    imm21: (diff as u32) & 0x1F_FFFF,
                };
            }
            PatchKind::CallFunc { callee } => {
                let dst_b = (func_plans[callee].entry_idx as i64) * 4;
                let diff = dst_b - pc_b;
                if !(-1048576..=1048574).contains(&diff) || (diff & 1) != 0 {
                    return Err("call offset out of RV32I J-type range".into());
                }
                prog[patch.instr_idx] = Rv32iInstr::Jal {
                    rd: REG_RA,
                    imm21: (diff as u32) & 0x1F_FFFF,
                };
            }
            PatchKind::BranchToStub2 {
                func_idx,
                block_idx,
                is_bne,
                cond_reg,
            } => {
                let dst_b = (func_plans[func_idx].blocks[block_idx].else_stub_idx as i64) * 4;
                let diff = dst_b - pc_b;
                if !(-4096..=4094).contains(&diff) || (diff & 1) != 0 {
                    return Err("branch offset out of RV32I B-type range".into());
                }
                let imm13 = (diff as u32) & 0x1FFF;
                prog[patch.instr_idx] = if is_bne {
                    Rv32iInstr::Bne {
                        rs1: cond_reg,
                        rs2: REG_ZERO,
                        imm13,
                    }
                } else {
                    Rv32iInstr::Beq {
                        rs1: cond_reg,
                        rs2: REG_ZERO,
                        imm13,
                    }
                };
            }
        }
    }

    // 5. Encode final little-endian RV32I .text byte vector
    let mut code_bytes = Vec::with_capacity(prog.len() * 4);
    for instr in &prog {
        code_bytes.extend_from_slice(&encode_instr(*instr).to_le_bytes());
    }

    Ok((Rv32iPlan { funcs: func_plans }, code_bytes))
}

fn build_edge_moves(
    alloc: &BlockAlloc,
    args: &[u32],
    target_locs: &[ValLoc],
) -> Vec<(AtomSrc, AtomLoc)> {
    let mut moves = Vec::new();
    for (&arg, &loc) in args.iter().zip(target_locs.iter()) {
        let (alo, ahi) = val_atom_srcs(alloc, arg);
        match loc {
            ValLoc::Reg32(r) => moves.push((alo, AtomLoc::Reg(r))),
            ValLoc::Spill32(s) => moves.push((alo, AtomLoc::Spill(s))),
            ValLoc::Reg64(rlo, rhi) => {
                moves.push((alo, AtomLoc::Reg(rlo)));
                moves.push((ahi, AtomLoc::Reg(rhi)));
            }
            ValLoc::Spill64(s) => {
                moves.push((alo, AtomLoc::Spill(s)));
                moves.push((ahi, AtomLoc::Spill(s + 1)));
            }
        }
    }
    moves
}
