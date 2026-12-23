//! Untrusted `MiniIR v2` -> AArch64 (`A64`) optimizing code generator.
//!
//! Everything here is a heuristic. The only contract is that the emitted bytes and plan are
//! handed to `magnetite_v2_validator::validate_aarch64_v2`, which accepts or rejects them.
//!
//! Gate 2 checks one block at a time: a block may assume nothing but its parameters' locations
//! and must leave every successor's parameters in that successor's locations. The generator
//! therefore works in three steps per function:
//!   1. pick a location for every block parameter so that values passed through unchanged
//!      keep their register across edges (and survive calls where they must);
//!   2. order the blocks so the hotter successor of a branch is reached by fallthrough;
//!   3. allocate registers block-locally, steering results toward where they are consumed.

use magnetite_ir_v2::{
    mask_val, BinOpV2, BlockV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth, ModuleV2, TermV2,
};
use magnetite_v2_validator::{
    encode_a64_bytes, is_callee_saved_reg_a64, A64Instr, AArch64BlockPlan, AArch64FuncPlan,
    AArch64Plan, AArch64ValLoc, A64_REG_SP as REG_SP, COND_EQ, COND_GE, COND_GT, COND_HI, COND_HS,
    COND_LE, COND_LO, COND_LS, COND_LT, COND_NE, REG_FP, REG_LR, REG_X0, REG_X1, REG_X28, REG_ZR,
};

use crate::aarch64_regalloc::{
    emit_const, emit_mov64, emit_parallel_moves, ValSrc, SCRATCH_A, SCRATCH_B, SCRATCH_TMP,
};

type Loc = AArch64ValLoc;

/// Caller-saved registers handed to values, in preference order: registers that carry no
/// calling-convention role first, so argument and result registers stay free for hints.
const TEMP_ORDER: [u8; 15] = [8, 12, 13, 14, 15, 16, 17, 7, 6, 5, 4, 3, 2, 1, 0];

fn callee_pool(has_mem: bool) -> &'static [u8] {
    if has_mem {
        &[19, 20, 21, 22, 23, 24, 25, 26, 27]
    } else {
        &[19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    }
}

fn bit(r: u8) -> u32 {
    1u32 << r
}

/// Casts whose result is, symbolically, their operand: no instruction is needed.
fn cast_is_alias(op: CastOp, src_ty: IntTy, dst_ty: IntTy) -> bool {
    match op {
        CastOp::ZExt | CastOp::Bitcast => true,
        CastOp::SExt => {
            if dst_ty.is_64() {
                src_ty.is_64()
            } else {
                src_ty.bit_width() >= 32 && dst_ty.bit_width() == 32
            }
        }
        CastOp::Trunc => dst_ty.is_64(),
    }
}

fn narrow_mask(ty: IntTy) -> Option<u64> {
    match ty.bit_width() {
        8 => Some(0xFF),
        16 => Some(0xFFFF),
        _ => None,
    }
}

fn sext_imms(ty: IntTy) -> Option<u8> {
    match ty.bit_width() {
        8 => Some(7),
        16 => Some(15),
        _ => None,
    }
}

fn term_edges(term: &TermV2) -> Vec<(usize, &[u32])> {
    match term {
        TermV2::Jump { target, args } => vec![(*target as usize, args.as_slice())],
        TermV2::BrIf {
            then_target,
            then_args,
            else_target,
            else_args,
            ..
        } => vec![
            (*then_target as usize, then_args.as_slice()),
            (*else_target as usize, else_args.as_slice()),
        ],
        TermV2::Return { .. } | TermV2::Trap => Vec::new(),
    }
}

/// Loop nesting depth of every block (natural loops of DFS back edges).
fn loop_depths(succs: &[Vec<usize>]) -> Vec<u32> {
    let n = succs.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, ss) in succs.iter().enumerate() {
        for &s in ss {
            preds[s].push(b);
        }
    }
    // Iterative DFS; state 1 = on the DFS stack, 2 = finished.
    let mut state = vec![0u8; n];
    let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    state[0] = 1;
    while let Some(top) = stack.len().checked_sub(1) {
        let (b, i) = stack[top];
        if i < succs[b].len() {
            stack[top].1 += 1;
            let s = succs[b][i];
            if state[s] == 0 {
                state[s] = 1;
                stack.push((s, 0));
            } else if state[s] == 1 {
                latches[s].push(b);
            }
        } else {
            state[b] = 2;
            stack.pop();
        }
    }
    let mut depth = vec![0u32; n];
    for h in 0..n {
        if latches[h].is_empty() {
            continue;
        }
        let mut in_loop = vec![false; n];
        in_loop[h] = true;
        let mut work = latches[h].clone();
        while let Some(x) = work.pop() {
            if !in_loop[x] {
                in_loop[x] = true;
                work.extend_from_slice(&preds[x]);
            }
        }
        for b in 0..n {
            if in_loop[b] {
                depth[b] += 1;
            }
        }
    }
    depth
}

/// Greedy trace layout: after each block, place its most promising unplaced successor.
fn layout_order(f: &FunctionV2, succs: &[Vec<usize>], depth: &[u32]) -> Vec<usize> {
    let n = succs.len();
    let mut n_preds = vec![0u32; n];
    for ss in succs {
        for &s in ss {
            n_preds[s] += 1;
        }
    }
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut cur = 0usize;
    placed[0] = true;
    order.push(0);
    while order.len() < n {
        let mut best: Option<(usize, (u32, bool, bool))> = None;
        for &s in &succs[cur] {
            if placed[s] {
                continue;
            }
            let key = (
                depth[s],
                !matches!(f.blocks[s].term, TermV2::Trap),
                n_preds[s] == 1,
            );
            if best.map_or(true, |(_, k)| key > k) {
                best = Some((s, key));
            }
        }
        let next = match best {
            Some((s, _)) => s,
            None => (0..n).find(|&b| !placed[b]).unwrap(),
        };
        placed[next] = true;
        order.push(next);
        cur = next;
    }
    order
}

/// Function-wide facts about values. `MiniIR v2` is closed-scope, so every value is defined
/// and used inside exactly one block and one table indexed by value id serves all blocks.
struct ValueInfo {
    /// Class representative: `Copy` and alias casts share their operand's class.
    rep: Vec<u32>,
    /// Constant value of a class defined by `Const`.
    konst: Vec<Option<u64>>,
    /// Index (within its block; the terminator counts as `instrs.len()`) of the last
    /// instruction reading the class, or `None` if it is never read.
    last_use: Vec<Option<usize>>,
    /// `(block, parameter index)` for block parameters.
    param_pos: Vec<Option<(usize, usize)>>,
    /// Indices of the `Call` instructions of each block, ascending.
    calls: Vec<Vec<usize>>,
}

impl ValueInfo {
    fn new(f: &FunctionV2) -> Self {
        let n = f.value_types.len();
        let mut info = ValueInfo {
            rep: (0..n as u32).collect(),
            konst: vec![None; n],
            last_use: vec![None; n],
            param_pos: vec![None; n],
            calls: vec![Vec::new(); f.blocks.len()],
        };
        for (bi, block) in f.blocks.iter().enumerate() {
            for (pi, &p) in block.params.iter().enumerate() {
                info.param_pos[p as usize] = Some((bi, pi));
            }
            for (idx, instr) in block.instrs.iter().enumerate() {
                match instr {
                    InstrV2::Const { dst, ty, val } => {
                        info.konst[*dst as usize] = Some(mask_val(*ty, *val));
                    }
                    InstrV2::Copy { dst, src } => {
                        info.rep[*dst as usize] = info.rep[*src as usize];
                    }
                    InstrV2::Cast {
                        dst,
                        op,
                        src_ty,
                        dst_ty,
                        src,
                    } => {
                        if cast_is_alias(*op, *src_ty, *dst_ty) {
                            info.rep[*dst as usize] = info.rep[*src as usize];
                        } else {
                            info.touch(*src, idx);
                        }
                    }
                    InstrV2::Binary { lhs, rhs, .. } => {
                        info.touch(*lhs, idx);
                        info.touch(*rhs, idx);
                    }
                    InstrV2::Load { addr, .. } => info.touch(*addr, idx),
                    InstrV2::Store { addr, val, .. } => {
                        info.touch(*addr, idx);
                        info.touch(*val, idx);
                    }
                    InstrV2::Call { args, .. } => {
                        for &a in args {
                            info.touch(a, idx);
                        }
                        info.calls[bi].push(idx);
                    }
                }
            }
            let term_idx = block.instrs.len();
            match &block.term {
                TermV2::Return { val } => info.touch(*val, term_idx),
                TermV2::BrIf { cond, .. } => info.touch(*cond, term_idx),
                TermV2::Jump { .. } | TermV2::Trap => {}
            }
            for (_, args) in term_edges(&block.term) {
                for &a in args {
                    info.touch(a, term_idx);
                }
            }
        }
        info
    }

    fn touch(&mut self, v: u32, idx: usize) {
        let c = self.rep[v as usize] as usize;
        self.last_use[c] = Some(self.last_use[c].map_or(idx, |e| e.max(idx)));
    }

    fn class(&self, v: u32) -> u32 {
        self.rep[v as usize]
    }

    /// Is a value defined at `def_idx` (`-1` for a block parameter) of `block` still needed
    /// after a call executed strictly between its definition and its last use?
    fn crosses_call(&self, block: usize, def_idx: isize, class: u32) -> bool {
        match self.last_use[class as usize] {
            Some(lu) => self.calls[block]
                .iter()
                .any(|&k| (k as isize) > def_idx && k < lu),
            None => false,
        }
    }
}

struct Cfg {
    order: Vec<usize>,
    /// Block placed immediately after each block, if any.
    next: Vec<Option<usize>>,
    /// Estimated execution frequency.
    freq: Vec<u64>,
}

impl Cfg {
    fn new(f: &FunctionV2) -> Self {
        let succs: Vec<Vec<usize>> = f
            .blocks
            .iter()
            .map(|b| term_edges(&b.term).into_iter().map(|(t, _)| t).collect())
            .collect();
        let depth = loop_depths(&succs);
        let order = layout_order(f, &succs, &depth);
        let mut next = vec![None; f.blocks.len()];
        for w in order.windows(2) {
            next[w[0]] = Some(w[1]);
        }
        let freq = depth.iter().map(|&d| 8u64.pow(d.min(6))).collect();
        Cfg { order, next, freq }
    }
}

fn arg_reg(has_mem: bool, i: usize) -> u8 {
    (if has_mem { REG_X1 } else { REG_X0 }) + i as u8
}

/// Choose a location for every block parameter.
///
/// Parameters related by an edge that forwards one unchanged want the same register (weighted
/// by how often the edge runs); entry parameters want their ABI register; a parameter that must
/// survive a call in its block needs a callee-saved register.
fn assign_param_locs(f: &FunctionV2, has_mem: bool, info: &ValueInfo, cfg: &Cfg) -> Vec<Vec<Loc>> {
    let nb = f.blocks.len();
    let mut base = vec![0usize; nb + 1];
    for b in 0..nb {
        base[b + 1] = base[b] + f.blocks[b].params.len();
    }
    let n = base[nb];
    let node_block: Vec<usize> = (0..nb)
        .flat_map(|b| std::iter::repeat(b).take(f.blocks[b].params.len()))
        .collect();

    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    let mut prefs: Vec<Vec<(u8, u64)>> = vec![Vec::new(); n];
    let mut needs_cs = vec![false; n];

    for (b, block) in f.blocks.iter().enumerate() {
        let w = cfg.freq[b];
        for (i, &p) in block.params.iter().enumerate() {
            let node = base[b] + i;
            needs_cs[node] = info.crosses_call(b, -1, p);
            if b == 0 {
                prefs[node].push((arg_reg(has_mem, i), 1));
            }
        }
        // Where each value computed in this block naturally lives: the parameter it
        // overwrites in place (an operand that dies at its definition), or `x0` for the
        // result of the block's last call.
        let mut origin: Vec<(u32, Result<usize, u8>)> = Vec::new();
        for (idx, instr) in block.instrs.iter().enumerate() {
            let (dst, operands): (u32, &[u32]) = match instr {
                InstrV2::Binary { dst, lhs, rhs, .. } => (*dst, &[*lhs, *rhs]),
                InstrV2::Cast { dst, src, .. } => (*dst, &[*src]),
                InstrV2::Call { dst, .. } => {
                    if info.calls[b].last() == Some(&idx) {
                        origin.push((*dst, Err(REG_X0)));
                    }
                    continue;
                }
                _ => continue,
            };
            if info.class(dst) != dst {
                continue;
            }
            let dying_param = operands.iter().find_map(|&o| {
                let c = info.class(o) as usize;
                match info.param_pos[c] {
                    Some((pb, pi)) if pb == b && info.last_use[c] == Some(idx) => Some(pi),
                    _ => None,
                }
            });
            if let Some(pi) = dying_param {
                origin.push((dst, Ok(base[b] + pi)));
            }
        }
        let link = |adj: &mut Vec<Vec<(usize, u64)>>, x: usize, y: usize| {
            if node_block[x] != node_block[y] {
                adj[x].push((y, w));
                adj[y].push((x, w));
            }
        };
        // Parameters of successors fed by the same computed value want to agree.
        let mut fed: Vec<(u32, usize)> = Vec::new();
        for (target, args) in term_edges(&block.term) {
            for (i, &a) in args.iter().enumerate() {
                let c = info.class(a);
                let y = base[target] + i;
                if let Some((pb, pi)) = info.param_pos[c as usize] {
                    if pb == b {
                        link(&mut adj, base[b] + pi, y);
                    }
                    continue;
                }
                if info.konst[c as usize].is_some() {
                    continue;
                }
                match origin.iter().find(|&&(d, _)| d == c).map(|&(_, o)| o) {
                    Some(Ok(x)) => link(&mut adj, x, y),
                    Some(Err(r)) => prefs[y].push((r, w)),
                    None => {}
                }
                if let Some(&(_, prev)) = fed.iter().find(|&&(d, _)| d == c) {
                    link(&mut adj, prev, y);
                }
                fed.push((c, y));
            }
        }
        // A parameter consumed by the first call of its block, or returned without an
        // intervening call, is best delivered in the register that use reads.
        if let Some(&k) = info.calls[b].first() {
            if let InstrV2::Call { args, .. } = &block.instrs[k] {
                for (j, &a) in args.iter().enumerate() {
                    let c = info.class(a);
                    if let Some((pb, pi)) = info.param_pos[c as usize] {
                        if pb == b && info.last_use[c as usize] == Some(k) {
                            prefs[base[b] + pi].push((arg_reg(has_mem, j), w));
                        }
                    }
                }
            }
        } else if let TermV2::Return { val } = &block.term {
            if let Some((pb, pi)) = info.param_pos[info.class(*val) as usize] {
                if pb == b {
                    prefs[base[b] + pi].push((REG_X0, w));
                }
            }
        }
    }

    // A parameter connected (through forwarding edges) to one that needs a callee-saved
    // register prefers one too: otherwise the value is shuffled on every trip around a loop.
    let mut wants_cs = needs_cs.clone();
    let mut work: Vec<usize> = (0..n).filter(|&x| needs_cs[x]).collect();
    while let Some(x) = work.pop() {
        for &(y, _) in &adj[x] {
            if !wants_cs[y] {
                wants_cs[y] = true;
                work.push(y);
            }
        }
    }

    let total: Vec<u64> = (0..n)
        .map(|x| {
            adj[x].iter().map(|&(_, w)| w).sum::<u64>()
                + prefs[x].iter().map(|&(_, w)| w).sum::<u64>()
        })
        .collect();

    let cs_pool = callee_pool(has_mem);
    let mut reg_of: Vec<Option<u8>> = vec![None; n];
    let mut done = vec![false; n];
    // Weight of the edges from each unassigned parameter to already assigned ones. A
    // parameter with a fixed-register preference counts as attached from the start.
    let mut pull: Vec<u64> = prefs.iter().map(|p| u64::from(!p.is_empty())).collect();
    let mut used_in_block = vec![0u32; nb];
    let mut usage = [0u32; 32];

    for _ in 0..n {
        // Grow outward from assigned parameters (strongest attachment first) so each choice
        // sees its neighbours' registers; start a new group at the heaviest remaining one.
        let x = (0..n)
            .filter(|&x| !done[x])
            .max_by_key(|&x| (pull[x], total[x], std::cmp::Reverse(x)))
            .unwrap();
        let b = node_block[x];
        let taken = used_in_block[b];
        let mut score = [0u64; 32];
        for &(y, w) in &adj[x] {
            if let Some(r) = reg_of[y] {
                score[r as usize] += w;
            }
        }
        for &(r, w) in &prefs[x] {
            score[r as usize] += w;
        }
        // Rank: the register class the group wants, then affinity score, then the register
        // used by the fewest parameters so far (unrelated groups end up in different
        // registers), then registers without a calling-convention role.
        let class_rank = |r: u8| u8::from(is_callee_saved_reg_a64(r) != wants_cs[x]);
        let cands = cs_pool
            .iter()
            .chain(TEMP_ORDER.iter().filter(|_| !needs_cs[x]))
            .copied()
            .enumerate()
            .filter(|&(_, r)| taken & bit(r) == 0);
        let best = cands
            .min_by_key(|&(pos, r)| {
                (
                    class_rank(r),
                    std::cmp::Reverse(score[r as usize]),
                    usage[r as usize],
                    pos,
                )
            })
            .map(|(_, r)| r);
        done[x] = true;
        if let Some(r) = best {
            reg_of[x] = Some(r);
            used_in_block[b] |= bit(r);
            usage[r as usize] += 1;
        }
        for &(y, w) in &adj[x] {
            if !done[y] {
                pull[y] += w;
            }
        }
    }

    (0..nb)
        .map(|b| {
            let mut next_spill = 0u32;
            (0..f.blocks[b].params.len())
                .map(|i| match reg_of[base[b] + i] {
                    Some(r) => Loc::Reg64(r),
                    None => {
                        next_spill += 1;
                        Loc::Spill64(next_spill - 1)
                    }
                })
                .collect()
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Free,
    /// Home of a live value class.
    Val(u32),
    /// Holds a constant that later uses may share; may be overwritten at any time.
    Const(u64),
}

/// One emitted element of a block; branch targets are resolved once all blocks are placed.
enum Item {
    I(A64Instr),
    /// `b <start of block>`.
    Jump(usize),
    /// `bl <entry of function>`.
    Call(usize),
    /// `cbz`/`cbnz rt` to this block's `Stub`.
    CondBr {
        nz: bool,
        sf: bool,
        rt: u8,
    },
    /// Position of the second edge stub of a `BrIf` block.
    Stub,
    /// Restore saved registers, release the frame, return.
    Epilogue,
}

struct FuncGen<'a> {
    m: &'a ModuleV2,
    f: &'a FunctionV2,
    has_mem: bool,
    info: ValueInfo,
    cfg: Cfg,
    param_locs: Vec<Vec<Loc>>,
    /// Registers a class would like to be computed into, most wanted first.
    hints: Vec<Vec<u8>>,
    home: Vec<Option<Loc>>,
    used_callee: u32,
    spill_slots: u32,
    // State of the block being emitted.
    cur: usize,
    regs: [Slot; 32],
    spill_busy: Vec<bool>,
    /// Registers some later value of this block is hinted toward.
    avoid: u32,
    out: Vec<A64Instr>,
}

impl<'a> FuncGen<'a> {
    fn new(m: &'a ModuleV2, f: &'a FunctionV2) -> Self {
        let has_mem = m.mem_size > 0;
        let info = ValueInfo::new(f);
        let cfg = Cfg::new(f);
        let param_locs = assign_param_locs(f, has_mem, &info, &cfg);
        let mut used_callee = if has_mem { bit(REG_X28) } else { 0 };
        let mut spill_slots = 0u32;
        for locs in &param_locs {
            for &loc in locs {
                match loc {
                    Loc::Reg64(r) => {
                        if is_callee_saved_reg_a64(r) {
                            used_callee |= bit(r);
                        }
                    }
                    Loc::Spill64(s) => spill_slots = spill_slots.max(s + 1),
                }
            }
        }
        let n = f.value_types.len();
        FuncGen {
            m,
            f,
            has_mem,
            info,
            cfg,
            param_locs,
            hints: vec![Vec::new(); n],
            home: vec![None; n],
            used_callee,
            spill_slots,
            cur: 0,
            regs: [Slot::Free; 32],
            spill_busy: Vec::new(),
            avoid: 0,
            out: Vec::new(),
        }
    }

    fn hint(&mut self, v: u32, r: u8) {
        let c = self.info.class(v) as usize;
        if self.info.konst[c].is_none() && self.info.param_pos[c].is_none() {
            self.hints[c].push(r);
            self.avoid |= bit(r);
        }
    }

    /// Record where the values computed in block `b` are consumed.
    fn collect_hints(&mut self, b: usize) {
        let f = self.f;
        let block = &f.blocks[b];
        self.avoid = 0;
        let mut edges = term_edges(&block.term);
        // The fallthrough edge runs without a jump: serve its moves first.
        edges.sort_by_key(|&(t, _)| self.cfg.next[b] != Some(t));
        for (target, args) in edges {
            for (i, &a) in args.iter().enumerate() {
                if let Loc::Reg64(r) = self.param_locs[target][i] {
                    self.hint(a, r);
                }
            }
        }
        if let TermV2::Return { val } = &block.term {
            self.hint(*val, REG_X0);
        }
        for &k in &self.info.calls[b].clone() {
            if let InstrV2::Call { args, .. } = &block.instrs[k] {
                for (j, &a) in args.iter().enumerate() {
                    if self.info.last_use[self.info.class(a) as usize] == Some(k) {
                        self.hint(a, arg_reg(self.has_mem, j));
                    }
                }
            }
        }
    }

    fn push(&mut self, i: A64Instr) {
        self.out.push(i);
    }

    fn available(&self, r: u8) -> bool {
        !matches!(self.regs[r as usize], Slot::Val(_))
    }

    fn allocatable(&self, r: u8) -> bool {
        TEMP_ORDER.contains(&r) || callee_pool(self.has_mem).contains(&r)
    }

    /// A register holding constant `val`, materializing it into a spare register (kept for
    /// later uses in this block) or else into `scratch`.
    fn const_reg(&mut self, val: u64, scratch: u8) -> u8 {
        if let Some(r) = (0..32u8).find(|&r| self.regs[r as usize] == Slot::Const(val)) {
            return r;
        }
        let spare = TEMP_ORDER
            .iter()
            .copied()
            .find(|&r| self.regs[r as usize] == Slot::Free && self.avoid & bit(r) == 0);
        let rd = match spare {
            Some(r) => {
                self.regs[r as usize] = Slot::Const(val);
                r
            }
            None => scratch,
        };
        emit_const(&mut self.out, rd, val);
        rd
    }

    /// A register holding class `c`, reading spilled values and constants into `scratch`.
    fn operand(&mut self, c: u32, scratch: u8) -> Result<u8, String> {
        if let Some(v) = self.info.konst[c as usize] {
            return Ok(if v == 0 {
                REG_ZR
            } else {
                self.const_reg(v, scratch)
            });
        }
        match self.home[c as usize] {
            Some(Loc::Reg64(r)) => Ok(r),
            Some(Loc::Spill64(s)) => {
                self.push(A64Instr::LdrXImm {
                    rt: scratch,
                    rn: REG_SP,
                    imm12: s as u16,
                });
                Ok(scratch)
            }
            None => Err(format!("value class {c} used before definition")),
        }
    }

    fn src(&self, c: u32) -> Result<ValSrc, String> {
        if let Some(v) = self.info.konst[c as usize] {
            return Ok(ValSrc::Imm(v));
        }
        self.home[c as usize]
            .map(ValSrc::Loc)
            .ok_or_else(|| format!("value class {c} used before definition"))
    }

    /// Give up the home of `c` if instruction `idx` was its last reader.
    fn release(&mut self, c: u32, idx: usize) {
        if self.info.last_use[c as usize] != Some(idx) {
            return;
        }
        match self.home[c as usize].take() {
            Some(Loc::Reg64(r)) => self.regs[r as usize] = Slot::Free,
            Some(Loc::Spill64(s)) => self.spill_busy[s as usize] = false,
            None => {}
        }
    }

    fn pick_reg(&self, c: u32, crossing: bool) -> Option<u8> {
        let ok = |r: u8| self.available(r) && (!crossing || is_callee_saved_reg_a64(r));
        if let Some(&h) = self.hints[c as usize]
            .iter()
            .find(|&&h| self.allocatable(h) && ok(h))
        {
            return Some(h);
        }
        let pool = callee_pool(self.has_mem);
        let paid = pool
            .iter()
            .copied()
            .filter(|&r| self.used_callee & bit(r) != 0);
        let fresh = pool
            .iter()
            .copied()
            .filter(|&r| self.used_callee & bit(r) == 0);
        if crossing {
            return paid.chain(fresh).find(|&r| ok(r));
        }
        let free = |r: &u8| self.regs[*r as usize] == Slot::Free;
        let unhinted = |r: &u8| self.avoid & bit(*r) == 0;
        let temps = || TEMP_ORDER.iter().copied();
        // Cheapest first: an idle register nobody is waiting for, then one holding only a
        // cached constant, then one a later value would have liked, then callee-saved ones.
        temps()
            .filter(free)
            .filter(unhinted)
            .chain(temps().filter(unhinted))
            .chain(temps().filter(free))
            .chain(temps())
            .chain(paid)
            .chain(fresh)
            .find(|&r| ok(r))
    }

    /// Choose the home of the value `dst` defined by instruction `idx`. Returns the register
    /// to compute into and, for a spilled home, the slot `finish` must store it to.
    fn define(&mut self, dst: u32, idx: usize) -> (u8, Option<u32>) {
        let crossing = self.info.crosses_call(self.cur, idx as isize, dst);
        match self.pick_reg(dst, crossing) {
            Some(r) => {
                self.regs[r as usize] = Slot::Val(dst);
                self.home[dst as usize] = Some(Loc::Reg64(r));
                if is_callee_saved_reg_a64(r) {
                    self.used_callee |= bit(r);
                }
                (r, None)
            }
            None => {
                let s = match self.spill_busy.iter().position(|&b| !b) {
                    Some(s) => s,
                    None => {
                        self.spill_busy.push(false);
                        self.spill_busy.len() - 1
                    }
                };
                self.spill_busy[s] = true;
                self.spill_slots = self.spill_slots.max(s as u32 + 1);
                self.home[dst as usize] = Some(Loc::Spill64(s as u32));
                (SCRATCH_A, Some(s as u32))
            }
        }
    }

    fn finish(&mut self, rd: u8, spill: Option<u32>) {
        if let Some(s) = spill {
            self.push(A64Instr::StrXImm {
                rt: rd,
                rn: REG_SP,
                imm12: s as u16,
            });
        }
    }

    fn live(&self, v: u32) -> bool {
        self.info.last_use[v as usize].is_some()
    }

    fn and32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.push(A64Instr::AndReg {
            sf: false,
            rd,
            rn,
            rm,
        });
    }

    fn mask_result(&mut self, ty: IntTy, rd: u8) {
        if let Some(mask) = narrow_mask(ty) {
            let rm = self.const_reg(mask, SCRATCH_TMP);
            self.and32(rd, rd, rm);
        }
    }

    fn sext32(&mut self, ty: IntTy, rd: u8, rn: u8) -> u8 {
        match sext_imms(ty) {
            Some(imms) => {
                self.push(A64Instr::Sbfm {
                    sf: false,
                    rd,
                    rn,
                    immr: 0,
                    imms,
                });
                rd
            }
            None => rn,
        }
    }

    /// Operand `c` of a signed operation at type `ty`: sign-extended to 32 bits when `ty`
    /// is narrower (a constant is extended at compile time).
    fn sext_operand(&mut self, c: u32, ty: IntTy, scratch: u8) -> Result<u8, String> {
        match (sext_imms(ty), self.info.konst[c as usize]) {
            (Some(imms), Some(k)) => {
                let shift = 31 - u32::from(imms);
                let folded = u64::from((((k as u32) << shift) as i32 >> shift) as u32);
                Ok(if folded == 0 {
                    REG_ZR
                } else {
                    self.const_reg(folded, scratch)
                })
            }
            (Some(_), None) => {
                let r = self.operand(c, scratch)?;
                Ok(self.sext32(ty, scratch, r))
            }
            (None, _) => self.operand(c, scratch),
        }
    }

    fn emit_binary(
        &mut self,
        idx: usize,
        dst: u32,
        op: BinOpV2,
        ty: IntTy,
        lhs: u32,
        rhs: u32,
    ) -> Result<(), String> {
        let (a, b) = (self.info.class(lhs), self.info.class(rhs));
        let sf = ty.is_64();
        let is_shift = matches!(op, BinOpV2::Shl | BinOpV2::ShrU | BinOpV2::ShrS);
        let signed_cmp = matches!(
            op,
            BinOpV2::LtS | BinOpV2::LeS | BinOpV2::GtS | BinOpV2::GeS
        );
        let ra = if signed_cmp || op == BinOpV2::ShrS {
            self.sext_operand(a, ty, SCRATCH_A)?
        } else {
            self.operand(a, SCRATCH_A)?
        };
        let shift_mask = match ty.bit_width() {
            8 => Some(7u64),
            16 => Some(15u64),
            _ => None,
        };
        // A narrow shift amount is reduced modulo the width; a constant one folds.
        let rb = match (is_shift, shift_mask, self.info.konst[b as usize]) {
            (true, Some(sm), Some(k)) => {
                if k & sm == 0 {
                    REG_ZR
                } else {
                    self.const_reg(k & sm, SCRATCH_B)
                }
            }
            (true, Some(sm), None) => {
                let rb = self.operand(b, SCRATCH_B)?;
                let rm = self.const_reg(sm, SCRATCH_TMP);
                self.and32(SCRATCH_B, rb, rm);
                SCRATCH_B
            }
            _ if signed_cmp => self.sext_operand(b, ty, SCRATCH_B)?,
            _ => self.operand(b, SCRATCH_B)?,
        };
        self.release(a, idx);
        self.release(b, idx);
        let (rd, spill) = self.define(dst, idx);
        let rr = |ctor: fn(bool, u8, u8, u8) -> A64Instr| ctor(sf, rd, ra, rb);
        match op {
            BinOpV2::Add => {
                self.push(rr(|sf, rd, rn, rm| A64Instr::AddReg { sf, rd, rn, rm }));
                self.mask_result(ty, rd);
            }
            BinOpV2::Sub => {
                self.push(rr(|sf, rd, rn, rm| A64Instr::SubReg { sf, rd, rn, rm }));
                self.mask_result(ty, rd);
            }
            BinOpV2::And => self.push(rr(|sf, rd, rn, rm| A64Instr::AndReg { sf, rd, rn, rm })),
            BinOpV2::Or => self.push(rr(|sf, rd, rn, rm| A64Instr::OrrReg { sf, rd, rn, rm })),
            BinOpV2::Xor => self.push(rr(|sf, rd, rn, rm| A64Instr::EorReg { sf, rd, rn, rm })),
            BinOpV2::Shl => {
                self.push(rr(|sf, rd, rn, rm| A64Instr::Lslv { sf, rd, rn, rm }));
                self.mask_result(ty, rd);
            }
            BinOpV2::ShrU => self.push(rr(|sf, rd, rn, rm| A64Instr::Lsrv { sf, rd, rn, rm })),
            BinOpV2::ShrS => {
                self.push(rr(|sf, rd, rn, rm| A64Instr::Asrv { sf, rd, rn, rm }));
                self.mask_result(ty, rd);
            }
            _ => {
                // `csinc rd, zr, zr, cond` yields 1 exactly when `cond` is false.
                let inv_cond = match op {
                    BinOpV2::Eq => COND_NE,
                    BinOpV2::Ne => COND_EQ,
                    BinOpV2::LtU => COND_HS,
                    BinOpV2::LeU => COND_HI,
                    BinOpV2::GtU => COND_LS,
                    BinOpV2::GeU => COND_LO,
                    BinOpV2::LtS => COND_GE,
                    BinOpV2::LeS => COND_GT,
                    BinOpV2::GtS => COND_LE,
                    _ => COND_LT,
                };
                self.push(A64Instr::SubsReg {
                    sf,
                    rd: REG_ZR,
                    rn: ra,
                    rm: rb,
                });
                self.push(A64Instr::Csinc {
                    sf: false,
                    rd,
                    rn: REG_ZR,
                    rm: REG_ZR,
                    cond: inv_cond,
                });
            }
        }
        self.finish(rd, spill);
        Ok(())
    }

    fn emit_cast(
        &mut self,
        idx: usize,
        dst: u32,
        op: CastOp,
        src_ty: IntTy,
        dst_ty: IntTy,
        src: u32,
    ) -> Result<(), String> {
        let s = self.info.class(src);
        let rs = self.operand(s, SCRATCH_A)?;
        // A mask applied to the source itself must be in a register before the source's
        // register can be handed out again.
        let masks_source =
            op == CastOp::Trunc || (op == CastOp::SExt && sext_imms(src_ty).is_none());
        let rm = match narrow_mask(dst_ty) {
            Some(mask) if masks_source => Some(self.const_reg(mask, SCRATCH_TMP)),
            _ => None,
        };
        self.release(s, idx);
        let (rd, spill) = self.define(dst, idx);
        match op {
            CastOp::SExt if dst_ty.is_64() => {
                let imms = sext_imms(src_ty).unwrap_or(31);
                self.push(A64Instr::Sbfm {
                    sf: true,
                    rd,
                    rn: rs,
                    immr: 0,
                    imms,
                });
            }
            CastOp::SExt => match (sext_imms(src_ty), rm) {
                (Some(_), _) => {
                    self.sext32(src_ty, rd, rs);
                    self.mask_result(dst_ty, rd);
                }
                (None, Some(rm)) => self.and32(rd, rs, rm),
                (None, None) => emit_mov64(&mut self.out, rd, rs),
            },
            CastOp::Trunc => match rm {
                Some(rm) => self.and32(rd, rs, rm),
                None => self.push(A64Instr::OrrReg {
                    sf: false,
                    rd,
                    rn: REG_ZR,
                    rm: rs,
                }),
            },
            CastOp::ZExt | CastOp::Bitcast => emit_mov64(&mut self.out, rd, rs),
        }
        self.finish(rd, spill);
        Ok(())
    }

    /// `SCRATCH_TMP <- mem_base + zero_extend(addr)`.
    fn emit_address(&mut self, addr: u32) -> Result<(), String> {
        let ra = self.operand(addr, SCRATCH_B)?;
        self.push(A64Instr::AddExtUxtw {
            rd: SCRATCH_TMP,
            rn: REG_X28,
            rm: ra,
        });
        Ok(())
    }

    fn emit_load(
        &mut self,
        idx: usize,
        dst: u32,
        width: MemWidth,
        signed: bool,
        dst_ty: IntTy,
        addr: u32,
    ) -> Result<(), String> {
        let a = self.info.class(addr);
        self.emit_address(a)?;
        self.release(a, idx);
        // The access is an observable effect even when its result is unused.
        let (rt, spill) = if self.live(dst) {
            self.define(dst, idx)
        } else {
            (SCRATCH_A, None)
        };
        let rn = SCRATCH_TMP;
        let bits = dst_ty.bit_width();
        let load = match width {
            MemWidth::Byte if signed && bits > 8 => {
                if dst_ty.is_64() {
                    A64Instr::LdrsbX { rt, rn }
                } else {
                    A64Instr::LdrsbW { rt, rn }
                }
            }
            MemWidth::Byte => A64Instr::Ldrb { rt, rn },
            MemWidth::Half if signed && bits > 16 => {
                if dst_ty.is_64() {
                    A64Instr::LdrshX { rt, rn }
                } else {
                    A64Instr::LdrshW { rt, rn }
                }
            }
            MemWidth::Half => A64Instr::Ldrh { rt, rn },
            MemWidth::Word if signed && dst_ty.is_64() => A64Instr::LdrswX { rt, rn },
            MemWidth::Word => A64Instr::LdrW { rt, rn },
            MemWidth::DWord => A64Instr::LdrXImm { rt, rn, imm12: 0 },
        };
        self.push(load);
        if width == MemWidth::Byte && signed && bits == 16 {
            self.mask_result(dst_ty, rt);
        }
        self.finish(rt, spill);
        Ok(())
    }

    fn emit_store(
        &mut self,
        idx: usize,
        width: MemWidth,
        addr: u32,
        val: u32,
    ) -> Result<(), String> {
        let (a, v) = (self.info.class(addr), self.info.class(val));
        let rt = self.operand(v, SCRATCH_A)?;
        self.emit_address(a)?;
        let rn = SCRATCH_TMP;
        self.push(match width {
            MemWidth::Byte => A64Instr::Strb { rt, rn },
            MemWidth::Half => A64Instr::Strh { rt, rn },
            MemWidth::Word => A64Instr::StrW { rt, rn },
            MemWidth::DWord => A64Instr::StrXImm { rt, rn, imm12: 0 },
        });
        self.release(a, idx);
        self.release(v, idx);
        Ok(())
    }

    fn emit_call(
        &mut self,
        idx: usize,
        dst: u32,
        callee: usize,
        args: &[u32],
        items: &mut Vec<Item>,
    ) -> Result<(), String> {
        if callee >= self.m.functions.len() {
            return Err("invalid callee index".to_string());
        }
        let mut moves: Vec<(ValSrc, Loc)> = Vec::new();
        if self.has_mem {
            moves.push((ValSrc::Loc(Loc::Reg64(REG_X28)), Loc::Reg64(REG_X0)));
        }
        for (j, &a) in args.iter().enumerate() {
            let c = self.info.class(a);
            moves.push((self.src(c)?, Loc::Reg64(arg_reg(self.has_mem, j))));
        }
        emit_parallel_moves(&mut self.out, &moves);
        self.flush(items);
        items.push(Item::Call(callee));
        for &a in args {
            let c = self.info.class(a);
            self.release(c, idx);
        }
        // The callee may overwrite every caller-saved register.
        for &r in &TEMP_ORDER {
            if let Slot::Val(c) = self.regs[r as usize] {
                return Err(format!("value class {c} left in x{r} across a call"));
            }
            self.regs[r as usize] = Slot::Free;
        }
        if self.live(dst) {
            if self.info.crosses_call(self.cur, idx as isize, dst) {
                // The result outlives a later call: `define` moves it out of `x0`.
                let (rd, spill) = self.define(dst, idx);
                match spill {
                    Some(_) => self.finish(REG_X0, spill),
                    None => emit_mov64(&mut self.out, rd, REG_X0),
                }
            } else {
                self.regs[REG_X0 as usize] = Slot::Val(dst);
                self.home[dst as usize] = Some(Loc::Reg64(REG_X0));
            }
        }
        Ok(())
    }

    /// Move everything emitted so far into `items`.
    fn flush(&mut self, items: &mut Vec<Item>) {
        items.extend(self.out.drain(..).map(Item::I));
    }

    fn edge_moves(&mut self, target: usize, args: &[u32]) -> Result<(), String> {
        let mut moves: Vec<(ValSrc, Loc)> = Vec::with_capacity(args.len());
        for (i, &a) in args.iter().enumerate() {
            let c = self.info.class(a);
            moves.push((self.src(c)?, self.param_locs[target][i]));
        }
        emit_parallel_moves(&mut self.out, &moves);
        Ok(())
    }

    fn emit_block(&mut self, b: usize) -> Result<Vec<Item>, String> {
        let f = self.f;
        let block: &BlockV2 = &f.blocks[b];
        self.cur = b;
        self.regs = [Slot::Free; 32];
        self.spill_busy = vec![false; self.spill_slots as usize];
        self.collect_hints(b);
        for (i, &p) in block.params.iter().enumerate() {
            if !self.live(p) {
                continue;
            }
            let loc = self.param_locs[b][i];
            self.home[p as usize] = Some(loc);
            match loc {
                Loc::Reg64(r) => self.regs[r as usize] = Slot::Val(p),
                Loc::Spill64(s) => self.spill_busy[s as usize] = true,
            }
        }

        let mut items: Vec<Item> = Vec::new();
        for (idx, instr) in block.instrs.iter().enumerate() {
            match instr {
                InstrV2::Const { .. } | InstrV2::Copy { .. } => {}
                InstrV2::Binary {
                    dst,
                    op,
                    op_ty,
                    lhs,
                    rhs,
                } => {
                    if self.live(*dst) {
                        self.emit_binary(idx, *dst, *op, *op_ty, *lhs, *rhs)?;
                    }
                }
                InstrV2::Cast {
                    dst,
                    op,
                    src_ty,
                    dst_ty,
                    src,
                } => {
                    if self.live(*dst) && !cast_is_alias(*op, *src_ty, *dst_ty) {
                        self.emit_cast(idx, *dst, *op, *src_ty, *dst_ty, *src)?;
                    }
                }
                InstrV2::Load {
                    dst,
                    width,
                    signed,
                    dst_ty,
                    addr,
                } => self.emit_load(idx, *dst, *width, *signed, *dst_ty, *addr)?,
                InstrV2::Store { width, addr, val } => self.emit_store(idx, *width, *addr, *val)?,
                InstrV2::Call { dst, callee, args } => {
                    self.emit_call(idx, *dst, *callee as usize, args, &mut items)?
                }
            }
        }

        match &block.term {
            TermV2::Trap => {
                self.push(A64Instr::B { imm26: 0 });
                self.flush(&mut items);
            }
            TermV2::Return { val } => {
                let c = self.info.class(*val);
                let src = self.src(c)?;
                emit_parallel_moves(&mut self.out, &[(src, Loc::Reg64(REG_X0))]);
                self.flush(&mut items);
                items.push(Item::Epilogue);
            }
            TermV2::Jump { target, args } => {
                let t = *target as usize;
                self.edge_moves(t, args)?;
                self.flush(&mut items);
                if self.cfg.next[b] != Some(t) {
                    items.push(Item::Jump(t));
                }
            }
            TermV2::BrIf {
                cond,
                then_target,
                then_args,
                else_target,
                else_args,
            } => {
                let sf = f.value_types[*cond as usize].is_64();
                let c = self.info.class(*cond);
                let rt = self.operand(c, SCRATCH_A)?;
                self.flush(&mut items);
                let then_edge = (*then_target as usize, then_args.as_slice());
                let else_edge = (*else_target as usize, else_args.as_slice());
                // The branch is taken to the second stub, which may fall through into the
                // next block: give that stub the edge whose target is placed next.
                let nz = self.cfg.next[b] == Some(then_edge.0);
                let (first, second) = if nz {
                    (else_edge, then_edge)
                } else {
                    (then_edge, else_edge)
                };
                items.push(Item::CondBr { nz, sf, rt });
                self.edge_moves(first.0, first.1)?;
                self.flush(&mut items);
                items.push(Item::Jump(first.0));
                items.push(Item::Stub);
                self.edge_moves(second.0, second.1)?;
                self.flush(&mut items);
                if self.cfg.next[b] != Some(second.0) {
                    items.push(Item::Jump(second.0));
                }
            }
        }
        Ok(items)
    }
}

struct CallPatch {
    instr_idx: usize,
    callee: usize,
}

fn branch_imm(from: usize, to: usize, bits: u32, what: &str) -> Result<u32, String> {
    let diff = to as i64 - from as i64;
    let half = 1i64 << (bits - 1);
    if !(-half..half).contains(&diff) {
        return Err(format!("{what} offset out of range"));
    }
    Ok((diff as u32) & ((1u32 << bits) - 1))
}

fn codegen_function(
    m: &ModuleV2,
    fi: usize,
    prog: &mut Vec<A64Instr>,
    call_patches: &mut Vec<CallPatch>,
) -> Result<AArch64FuncPlan, String> {
    let f = &m.functions[fi];
    if f.blocks.is_empty() {
        return Err("function has no blocks".to_string());
    }
    let has_mem = m.mem_size > 0;
    let max_args = if has_mem { 7 } else { 8 };
    if f.blocks[0].params.len() > max_args {
        return Err(format!(
            "function {} has {} params (AAPCS64 subset max {})",
            fi,
            f.blocks[0].params.len(),
            max_args
        ));
    }
    for block in &f.blocks {
        for instr in &block.instrs {
            if let InstrV2::Call { args, .. } = instr {
                if args.len() > max_args {
                    return Err(format!("call with {} args exceeds {max_args}", args.len()));
                }
            }
        }
    }

    let mut gen = FuncGen::new(m, f);
    let order = gen.cfg.order.clone();
    let mut block_items: Vec<Vec<Item>> = (0..f.blocks.len()).map(|_| Vec::new()).collect();
    for &b in &order {
        block_items[b] = gen.emit_block(b)?;
    }

    let saved_regs: Vec<u8> = (0..32u8)
        .filter(|&r| gen.used_callee & bit(r) != 0)
        .collect();
    let spill_slots = gen.spill_slots;
    let frame_bytes = ((spill_slots + saved_regs.len() as u32 + 2) * 8 + 15) / 16 * 16;
    if frame_bytes > 2048 {
        return Err(format!("frame size {frame_bytes} exceeds 2048 byte bound"));
    }
    let fp_slot = ((frame_bytes - 16) / 8) as u16;
    let lr_slot = ((frame_bytes - 8) / 8) as u16;
    let saved_slot = |k: usize| ((frame_bytes - 24 - (k as u32) * 8) / 8) as u16;

    let entry_idx = prog.len() as u32;
    prog.push(A64Instr::SubImm {
        sf: true,
        rd: REG_SP,
        rn: REG_SP,
        imm12: frame_bytes as u16,
    });
    prog.push(A64Instr::StrXImm {
        rt: REG_FP,
        rn: REG_SP,
        imm12: fp_slot,
    });
    prog.push(A64Instr::StrXImm {
        rt: REG_LR,
        rn: REG_SP,
        imm12: lr_slot,
    });
    for (k, &r) in saved_regs.iter().enumerate() {
        prog.push(A64Instr::StrXImm {
            rt: r,
            rn: REG_SP,
            imm12: saved_slot(k),
        });
    }
    let mut entry_moves: Vec<(ValSrc, Loc)> = Vec::new();
    if has_mem {
        entry_moves.push((ValSrc::Loc(Loc::Reg64(REG_X0)), Loc::Reg64(REG_X28)));
    }
    for (i, &loc) in gen.param_locs[0].iter().enumerate() {
        entry_moves.push((ValSrc::Loc(Loc::Reg64(arg_reg(has_mem, i))), loc));
    }
    emit_parallel_moves(prog, &entry_moves);

    let mut plans: Vec<AArch64BlockPlan> = gen
        .param_locs
        .iter()
        .map(|locs| AArch64BlockPlan {
            start_idx: 0,
            end_idx: 0,
            br_idx: 0,
            else_stub_idx: 0,
            param_locs: locs.clone(),
        })
        .collect();
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    let mut cond_brs: Vec<(usize, usize, bool, bool, u8)> = Vec::new();
    for &b in &order {
        plans[b].start_idx = prog.len() as u32;
        for item in &block_items[b] {
            match *item {
                Item::I(i) => prog.push(i),
                Item::Jump(t) => {
                    jumps.push((prog.len(), t));
                    prog.push(A64Instr::B { imm26: 0 });
                }
                Item::Call(callee) => {
                    call_patches.push(CallPatch {
                        instr_idx: prog.len(),
                        callee,
                    });
                    prog.push(A64Instr::Bl { imm26: 0 });
                }
                Item::CondBr { nz, sf, rt } => {
                    plans[b].br_idx = prog.len() as u32;
                    cond_brs.push((prog.len(), b, nz, sf, rt));
                    prog.push(A64Instr::Cbz { sf, rt, imm19: 0 });
                }
                Item::Stub => plans[b].else_stub_idx = prog.len() as u32,
                Item::Epilogue => {
                    for (k, &r) in saved_regs.iter().enumerate() {
                        prog.push(A64Instr::LdrXImm {
                            rt: r,
                            rn: REG_SP,
                            imm12: saved_slot(k),
                        });
                    }
                    prog.push(A64Instr::LdrXImm {
                        rt: REG_FP,
                        rn: REG_SP,
                        imm12: fp_slot,
                    });
                    prog.push(A64Instr::LdrXImm {
                        rt: REG_LR,
                        rn: REG_SP,
                        imm12: lr_slot,
                    });
                    prog.push(A64Instr::AddImm {
                        sf: true,
                        rd: REG_SP,
                        rn: REG_SP,
                        imm12: frame_bytes as u16,
                    });
                    prog.push(A64Instr::Ret);
                }
            }
        }
        plans[b].end_idx = prog.len() as u32;
    }
    for (at, t) in jumps {
        let imm26 = branch_imm(at, plans[t].start_idx as usize, 26, "B")?;
        prog[at] = A64Instr::B { imm26 };
    }
    for (at, b, nz, sf, rt) in cond_brs {
        let imm19 = branch_imm(at, plans[b].else_stub_idx as usize, 19, "CBZ")?;
        prog[at] = if nz {
            A64Instr::Cbnz { sf, rt, imm19 }
        } else {
            A64Instr::Cbz { sf, rt, imm19 }
        };
    }

    Ok(AArch64FuncPlan {
        entry_idx,
        frame_bytes,
        spill_slots,
        saved_regs,
        blocks: plans,
    })
}

pub(crate) fn codegen_module(m: &ModuleV2) -> Result<(AArch64Plan, Vec<u8>), String> {
    let mut prog: Vec<A64Instr> = Vec::new();
    let mut call_patches: Vec<CallPatch> = Vec::new();
    let mut funcs: Vec<AArch64FuncPlan> = Vec::with_capacity(m.functions.len());
    for fi in 0..m.functions.len() {
        funcs.push(codegen_function(m, fi, &mut prog, &mut call_patches)?);
    }
    for p in call_patches {
        let imm26 = branch_imm(p.instr_idx, funcs[p.callee].entry_idx as usize, 26, "BL")?;
        prog[p.instr_idx] = A64Instr::Bl { imm26 };
    }
    Ok((AArch64Plan { funcs }, encode_a64_bytes(&prog)))
}
