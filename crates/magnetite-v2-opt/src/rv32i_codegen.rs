//! Untrusted `MiniIR v2` -> RV32I optimizing code generator.
//!
//! Everything here is a heuristic. The only contract is that the emitted bytes and plan are
//! handed to `magnetite_v2_validator::validate_rv32i_v2`, which accepts or rejects them.
//!
//! Gate 2 compares, block by block, the canonical 32-bit expressions the IR denotes with the
//! ones the emitted instructions build. The generator therefore builds the IR side with the
//! validator's own constructors and emits one instruction per expression node that an effect
//! or the terminator needs: whatever the validator's algebra folds away (a zero high word,
//! `x + 0`, a constant shift count) costs nothing, a node shared by several values is computed
//! once, and a word nothing observes is never computed.
//!
//! Per function:
//!   1. turn every block into a schedule of expression nodes and effects (`plan_block`);
//!   2. pick a location for every block parameter word so that words passed through
//!      unchanged keep their register across edges (`assign_param_locs`);
//!   3. order the blocks so the hotter successor of a branch is reached by fallthrough;
//!   4. allocate registers block-locally, steering results toward where they are consumed.

use magnetite_ir_v2::{mask_val, BlockV2, FunctionV2, InstrV2, IntTy, MemWidth, ModuleV2, TermV2};
use magnetite_v2_validator::rv32i_val::{intern32, lower_binop_sym, lower_cast_sym, mk_op32};
use magnetite_v2_validator::{
    encode_instr, is_callee_saved_reg, is_caller_saved_reg, Rv32iBlockPlan, Rv32iFuncPlan,
    Rv32iInstr, Rv32iPlan, RvAluOp, Sym32, Sym32Arena, ValLoc, REG_A0, REG_A1, REG_A2, REG_A3,
    REG_A4, REG_A5, REG_A6, REG_A7, REG_RA, REG_S0, REG_S1, REG_S10, REG_S11, REG_S2, REG_S3,
    REG_S4, REG_S5, REG_S6, REG_S7, REG_S8, REG_S9, REG_SP, REG_T0, REG_T1, REG_T2, REG_T3, REG_T4,
    REG_T5, REG_T6, REG_ZERO,
};

use crate::layout::Cfg;
use crate::rv32i_regalloc::{emit_const32, emit_parallel_moves, fits_simm12, AtomLoc, AtomSrc};

/// Index of an expression node in a block's arena.
type Node = u32;

/// Holds a spilled first operand. `emit_parallel_moves` owns `t5` and `t6`.
const SCRATCH_A: u8 = REG_T4;
/// Holds a spilled second operand.
const SCRATCH_B: u8 = REG_T5;
/// Holds a result on its way to a spill slot.
const SCRATCH_D: u8 = REG_T6;

/// Caller-saved registers handed to nodes, in preference order: registers that carry no
/// calling-convention role first, so argument and result registers stay free for hints.
const TEMP_ORDER: [u8; 12] = [
    REG_T0, REG_T1, REG_T2, REG_T3, REG_A7, REG_A6, REG_A5, REG_A4, REG_A3, REG_A2, REG_A1, REG_A0,
];

const CALLEE_SAVED: [u8; 12] = [
    REG_S0, REG_S1, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7, REG_S8, REG_S9, REG_S10,
    REG_S11,
];

/// `s11` holds the linear-memory base in a module that has memory.
fn callee_pool(has_mem: bool) -> &'static [u8] {
    if has_mem {
        &CALLEE_SAVED[..11]
    } else {
        &CALLEE_SAVED
    }
}

fn bit(r: u8) -> u32 {
    1u32 << r
}

fn first_arg_reg(has_mem: bool) -> u8 {
    if has_mem {
        REG_A1
    } else {
        REG_A0
    }
}

fn max_arg_words(has_mem: bool) -> usize {
    if has_mem {
        7
    } else {
        8
    }
}

/// One scheduled action of a block.
enum Step {
    /// Compute an `Sym32::Op` node into a register.
    Compute(Node),
    /// Load from linear memory at `base + imm`; `base` is the memory base or a node
    /// `MemBase + x`.
    Load {
        width: MemWidth,
        signed: bool,
        base: Node,
        imm: u32,
        result: Node,
    },
    Store {
        width: MemWidth,
        base: Node,
        imm: u32,
        val: Node,
    },
    /// `args` are the argument words in ABI order.
    Call {
        callee: usize,
        args: Vec<Node>,
        lo: Node,
        hi: Option<Node>,
    },
}

/// A control-flow edge: the words to deliver, in the order of the target's parameter words.
struct Edge {
    target: usize,
    args: Vec<Node>,
}

enum Term {
    Trap,
    /// The result words: `[lo]` or `[lo, hi]`.
    Return(Vec<Node>),
    Jump(Edge),
    BrIf {
        cond: Node,
        then_edge: Edge,
        else_edge: Edge,
    },
}

impl Term {
    fn edges(&self) -> Vec<&Edge> {
        match self {
            Term::Jump(e) => vec![e],
            Term::BrIf {
                then_edge,
                else_edge,
                ..
            } => vec![then_edge, else_edge],
            Term::Trap | Term::Return(_) => Vec::new(),
        }
    }

    fn reads(&self) -> Vec<Node> {
        match self {
            Term::Trap => Vec::new(),
            Term::Return(words) => words.clone(),
            Term::Jump(e) => e.args.clone(),
            Term::BrIf {
                cond,
                then_edge,
                else_edge,
            } => {
                let mut out = vec![*cond];
                out.extend_from_slice(&then_edge.args);
                out.extend_from_slice(&else_edge.args);
                out
            }
        }
    }
}

/// A block as a schedule over the validator's expression nodes.
struct Dag {
    arena: Sym32Arena,
    /// `(ParamLo(i), ParamHi(i))` per block parameter; the high word only for 64-bit ones.
    params: Vec<(Node, Option<Node>)>,
    steps: Vec<Step>,
    term: Term,
    /// Indices of the `Call` steps, ascending.
    calls: Vec<usize>,
    /// Per node: index of the last step reading it from a register (`steps.len()` for the
    /// terminator), or `None` if nothing does.
    last_use: Vec<Option<usize>>,
    /// Per node: index of the `Compute` step defining it, or `usize::MAX`.
    computed_at: Vec<usize>,
}

impl Dag {
    fn kind(&self, n: Node) -> Sym32 {
        self.arena.nodes[n as usize]
    }

    /// Is a node defined at step `def` (`-1` for a block parameter) still needed after a
    /// call executed strictly between its definition and its last use?
    fn crosses_call(&self, n: Node, def: isize) -> bool {
        match self.last_use[n as usize] {
            Some(lu) => self.calls.iter().any(|&k| (k as isize) > def && k < lu),
            None => false,
        }
    }
}

fn step_reads(arena: &Sym32Arena, step: &Step) -> Vec<Node> {
    match step {
        Step::Compute(n) => match arena.nodes[*n as usize] {
            Sym32::Op { lhs, rhs, .. } => vec![lhs, rhs],
            _ => Vec::new(),
        },
        Step::Load { base, .. } => vec![*base],
        Step::Store { base, val, .. } => vec![*base, *val],
        Step::Call { args, .. } => args.clone(),
    }
}

enum Proto {
    /// The words of a value an instruction defined without an effect.
    Pure(Node, Node),
    Effect(Step),
}

/// Mirror of the IR side of Gate 2 (`lower_ir_block_sym`): the words of every value of a
/// block as nodes, and the block's effects in order.
struct Lower<'a> {
    m: &'a ModuleV2,
    f: &'a FunctionV2,
    arena: Sym32Arena,
    zero: Node,
    mem_base: Node,
    lo: Vec<Option<Node>>,
    hi: Vec<Node>,
    effects: u32,
    protos: Vec<Proto>,
}

impl Lower<'_> {
    fn konst(&mut self, v: u32) -> Node {
        intern32(&mut self.arena, Sym32::Const(v))
    }

    fn op(&mut self, op: RvAluOp, a: Node, b: Node) -> Node {
        mk_op32(&mut self.arena, op, a, b)
    }

    fn get(&self, v: u32) -> Result<(Node, Node), String> {
        match self.lo.get(v as usize) {
            Some(Some(lo)) => Ok((*lo, self.hi[v as usize])),
            _ => Err(format!("value v{v} used before definition")),
        }
    }

    fn set(&mut self, v: u32, lo: Node, hi: Node) {
        self.lo[v as usize] = Some(lo);
        self.hi[v as usize] = hi;
    }

    fn mask(&mut self, ty: IntTy, x: Node) -> Node {
        let m = match ty.bit_width() {
            8 => 0xFF,
            16 => 0xFFFF,
            _ => return x,
        };
        let m = self.konst(m);
        self.op(RvAluOp::And, x, m)
    }

    /// The linear-memory offset Gate 2 reads off an access at `base + imm`.
    fn offset_of(&mut self, base: Node, imm: u32) -> Option<Node> {
        let k = self.konst(imm);
        let ea = self.op(RvAluOp::Add, base, k);
        match self.arena.nodes[ea as usize] {
            Sym32::MemBase => Some(self.zero),
            Sym32::Op {
                op: RvAluOp::Add,
                lhs,
                rhs,
            } if lhs == self.mem_base => Some(rhs),
            _ => None,
        }
    }

    /// A register-plus-displacement form of the access at linear-memory offset `addr`.
    fn address(&mut self, addr: Node) -> (Node, u32) {
        let split = match self.arena.nodes[addr as usize] {
            Sym32::Const(c) if fits_simm12(c) => Some((self.mem_base, c)),
            // The accesses of a block that are 4 KiB apart or less share the base.
            Sym32::Const(c) => {
                let low = ((c << 20) as i32 >> 20) as u32;
                let page = self.konst(c.wrapping_sub(low));
                Some((self.op(RvAluOp::Add, self.mem_base, page), low))
            }
            Sym32::Op {
                op: RvAluOp::Add,
                lhs,
                rhs,
            } => match self.arena.nodes[rhs as usize] {
                Sym32::Const(c) if fits_simm12(c) => {
                    Some((self.op(RvAluOp::Add, self.mem_base, lhs), c))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((base, imm)) = split {
            if self.offset_of(base, imm) == Some(addr) {
                return (base, imm);
            }
        }
        (self.op(RvAluOp::Add, self.mem_base, addr), 0)
    }

    fn load(&mut self, width: MemWidth, signed: bool, addr: Node) -> Node {
        let (base, imm) = self.address(addr);
        let result = intern32(&mut self.arena, Sym32::EffLo(self.effects));
        self.effects += 1;
        self.protos.push(Proto::Effect(Step::Load {
            width,
            signed,
            base,
            imm,
            result,
        }));
        result
    }

    fn store(&mut self, width: MemWidth, addr: Node, val: Node) {
        let (base, imm) = self.address(addr);
        self.effects += 1;
        self.protos.push(Proto::Effect(Step::Store {
            width,
            base,
            imm,
            val,
        }));
    }

    fn sign_word(&mut self, x: Node) -> Node {
        let c31 = self.konst(31);
        self.op(RvAluOp::Sra, x, c31)
    }

    fn instr(&mut self, instr: &InstrV2) -> Result<(), String> {
        match instr {
            InstrV2::Const { dst, ty, val } => {
                let masked = mask_val(*ty, *val);
                let lo = self.konst(masked as u32);
                let hi = if ty.is_64() {
                    self.konst((masked >> 32) as u32)
                } else {
                    self.zero
                };
                self.set(*dst, lo, hi);
            }
            InstrV2::Copy { dst, src } => {
                let (lo, hi) = self.get(*src)?;
                self.set(*dst, lo, hi);
            }
            InstrV2::Binary {
                dst,
                op,
                op_ty,
                lhs,
                rhs,
            } => {
                let (al, ah) = self.get(*lhs)?;
                let (bl, bh) = self.get(*rhs)?;
                let (lo, hi) = lower_binop_sym(&mut self.arena, *op, *op_ty, al, ah, bl, bh);
                self.set(*dst, lo, hi);
                self.protos.push(Proto::Pure(lo, hi));
            }
            InstrV2::Cast {
                dst,
                op,
                src_ty,
                dst_ty,
                src,
            } => {
                let (sl, sh) = self.get(*src)?;
                let (lo, hi) = lower_cast_sym(&mut self.arena, *op, *src_ty, *dst_ty, sl, sh);
                self.set(*dst, lo, hi);
                self.protos.push(Proto::Pure(lo, hi));
            }
            InstrV2::Load {
                dst,
                width,
                signed,
                dst_ty,
                addr,
            } => {
                let (addr, _) = self.get(*addr)?;
                let zero = self.zero;
                let (lo, hi) = match width {
                    MemWidth::Byte if *signed && dst_ty.bit_width() > 8 => {
                        let raw = self.load(MemWidth::Byte, true, addr);
                        if dst_ty.is_64() {
                            (raw, self.sign_word(raw))
                        } else {
                            (self.mask(*dst_ty, raw), zero)
                        }
                    }
                    MemWidth::Half if *signed && dst_ty.bit_width() > 16 => {
                        let raw = self.load(MemWidth::Half, true, addr);
                        if dst_ty.is_64() {
                            (raw, self.sign_word(raw))
                        } else {
                            (raw, zero)
                        }
                    }
                    MemWidth::Byte | MemWidth::Half => (self.load(*width, false, addr), zero),
                    MemWidth::Word => {
                        let raw = self.load(MemWidth::Word, false, addr);
                        if *signed && dst_ty.is_64() {
                            (raw, self.sign_word(raw))
                        } else {
                            (raw, zero)
                        }
                    }
                    MemWidth::DWord => {
                        let lo = self.load(MemWidth::Word, false, addr);
                        let c4 = self.konst(4);
                        let addr_hi = self.op(RvAluOp::Add, addr, c4);
                        (lo, self.load(MemWidth::Word, false, addr_hi))
                    }
                };
                self.set(*dst, lo, hi);
                self.protos.push(Proto::Pure(lo, hi));
            }
            InstrV2::Store { width, addr, val } => {
                let (addr, _) = self.get(*addr)?;
                let (lo, hi) = self.get(*val)?;
                match width {
                    MemWidth::Byte | MemWidth::Half | MemWidth::Word => {
                        self.store(*width, addr, lo)
                    }
                    MemWidth::DWord => {
                        self.store(MemWidth::Word, addr, lo);
                        let c4 = self.konst(4);
                        let addr_hi = self.op(RvAluOp::Add, addr, c4);
                        self.store(MemWidth::Word, addr_hi, hi);
                    }
                }
            }
            InstrV2::Call { dst, callee, args } => {
                let mut words = Vec::new();
                for &a in args {
                    let (lo, hi) = self.get(a)?;
                    words.push(lo);
                    if self.f.value_types[a as usize].is_64() {
                        words.push(hi);
                    }
                }
                let ret_ty = self
                    .m
                    .functions
                    .get(*callee as usize)
                    .ok_or_else(|| format!("call to unknown function {callee}"))?
                    .ret_ty;
                let k = self.effects;
                self.effects += 1;
                let lo = intern32(&mut self.arena, Sym32::EffLo(k));
                let hi = ret_ty
                    .is_64()
                    .then(|| intern32(&mut self.arena, Sym32::EffHi(k)));
                self.set(*dst, lo, hi.unwrap_or(self.zero));
                self.protos.push(Proto::Effect(Step::Call {
                    callee: *callee as usize,
                    args: words,
                    lo,
                    hi,
                }));
            }
        }
        Ok(())
    }

    fn edge(&self, target: u32, args: &[u32]) -> Result<Edge, String> {
        let params = &self
            .f
            .blocks
            .get(target as usize)
            .ok_or_else(|| format!("edge to unknown block {target}"))?
            .params;
        let mut words = Vec::new();
        for (&a, &p) in args.iter().zip(params) {
            let (lo, hi) = self.get(a)?;
            words.push(lo);
            if self.f.value_types[p as usize].is_64() {
                words.push(hi);
            }
        }
        Ok(Edge {
            target: target as usize,
            args: words,
        })
    }

    fn term(&mut self, term: &TermV2) -> Result<Term, String> {
        Ok(match term {
            TermV2::Trap => Term::Trap,
            TermV2::Return { val } => {
                let (lo, hi) = self.get(*val)?;
                Term::Return(if self.f.ret_ty.is_64() {
                    vec![lo, hi]
                } else {
                    vec![lo]
                })
            }
            TermV2::Jump { target, args } => Term::Jump(self.edge(*target, args)?),
            TermV2::BrIf {
                cond,
                then_target,
                then_args,
                else_target,
                else_args,
            } => {
                let (lo, hi) = self.get(*cond)?;
                let cond = if self.f.value_types[*cond as usize].is_64() {
                    self.op(RvAluOp::Or, lo, hi)
                } else {
                    lo
                };
                Term::BrIf {
                    cond,
                    then_edge: self.edge(*then_target, then_args)?,
                    else_edge: self.edge(*else_target, else_args)?,
                }
            }
        })
    }
}

/// Append the not yet scheduled `Op` nodes under `root`, operands first.
fn schedule(
    arena: &Sym32Arena,
    root: Node,
    done: &mut [bool],
    computed_at: &mut [usize],
    steps: &mut Vec<Step>,
) {
    let mut stack = vec![(root, false)];
    while let Some((n, operands_done)) = stack.pop() {
        let Sym32::Op { lhs, rhs, .. } = arena.nodes[n as usize] else {
            continue;
        };
        if operands_done {
            computed_at[n as usize] = steps.len();
            steps.push(Step::Compute(n));
        } else if !done[n as usize] {
            done[n as usize] = true;
            stack.push((n, true));
            stack.push((rhs, false));
            stack.push((lhs, false));
        }
    }
}

/// The parameter words of the block that the not yet scheduled nodes under `root` read.
fn params_read(arena: &Sym32Arena, root: Node, done: &[bool], out: &mut Vec<Node>) {
    let mut seen = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        match arena.nodes[n as usize] {
            Sym32::Op { lhs, rhs, .. } if !done[n as usize] && !seen.contains(&n) => {
                seen.push(n);
                stack.extend([lhs, rhs]);
            }
            Sym32::ParamLo(_) | Sym32::ParamHi(_) if !out.contains(&n) => out.push(n),
            _ => {}
        }
    }
}

/// The nodes block `index` ends in, in the order to schedule them: a word the block passes
/// back to itself in the place of a parameter word it is computed from comes after the other
/// readers of that word, so that it can take over the register; the condition of a branch
/// comes last, so that nothing it is computed from has to outlive it.
fn term_roots(
    arena: &Sym32Arena,
    term: &Term,
    params: &[(Node, Option<Node>)],
    index: usize,
    done: &[bool],
) -> Vec<Node> {
    if matches!(term, Term::Trap | Term::Return(_)) {
        return term.reads();
    }
    let param_words: Vec<Node> = params
        .iter()
        .flat_map(|&(lo, hi)| [Some(lo), hi])
        .flatten()
        .collect();
    // Each word to compute, with the parameter words it reads and the one it replaces.
    let mut pending: Vec<(Node, Vec<Node>, Option<Node>)> = Vec::new();
    for edge in term.edges() {
        for (i, &word) in edge.args.iter().enumerate() {
            if pending.iter().any(|&(w, _, _)| w == word) {
                continue;
            }
            let mut reads = Vec::new();
            params_read(arena, word, done, &mut reads);
            let replaced = param_words
                .get(i)
                .copied()
                .filter(|p| edge.target == index && reads.contains(p));
            pending.push((word, reads, replaced));
        }
    }
    let mut roots = Vec::with_capacity(pending.len() + 1);
    while !pending.is_empty() {
        let free = |&(word, _, replaced): &(Node, Vec<Node>, Option<Node>)| {
            let read_elsewhere = |p| {
                pending
                    .iter()
                    .any(|(w, reads, _)| *w != word && reads.contains(&p))
            };
            !replaced.is_some_and(read_elsewhere)
        };
        let next = pending.iter().position(free).unwrap_or(0);
        roots.push(pending.remove(next).0);
    }
    if let Term::BrIf { cond, .. } = term {
        roots.push(*cond);
    }
    roots
}

/// Schedule a block: effects stay in IR order and every other node is computed right before
/// the first effect or terminator that needs it, except that whatever was defined ahead of a
/// call is computed ahead of it (so the result, not its operands, has to survive the call).
fn plan_block(m: &ModuleV2, f: &FunctionV2, block: &BlockV2, index: usize) -> Result<Dag, String> {
    let mut arena = Sym32Arena { nodes: Vec::new() };
    let zero = intern32(&mut arena, Sym32::Const(0));
    let mem_base = intern32(&mut arena, Sym32::MemBase);
    let n_values = f.value_types.len();
    let mut lw = Lower {
        m,
        f,
        arena,
        zero,
        mem_base,
        lo: vec![None; n_values],
        hi: vec![zero; n_values],
        effects: 0,
        protos: Vec::new(),
    };
    let mut params = Vec::with_capacity(block.params.len());
    for (i, &p) in block.params.iter().enumerate() {
        let lo = intern32(&mut lw.arena, Sym32::ParamLo(i as u32));
        let hi = f.value_types[p as usize]
            .is_64()
            .then(|| intern32(&mut lw.arena, Sym32::ParamHi(i as u32)));
        lw.set(p, lo, hi.unwrap_or(zero));
        params.push((lo, hi));
    }
    for instr in &block.instrs {
        lw.instr(instr)?;
    }
    let term = lw.term(&block.term)?;
    let Lower { arena, protos, .. } = lw;

    let n = arena.nodes.len();
    let mut needed = vec![false; n];
    for proto in &protos {
        if let Proto::Effect(step) = proto {
            for r in step_reads(&arena, step) {
                needed[r as usize] = true;
            }
        }
    }
    for r in term.reads() {
        needed[r as usize] = true;
    }
    // Operands are interned before the nodes that use them.
    for id in (0..n).rev() {
        if needed[id] {
            if let Sym32::Op { lhs, rhs, .. } = arena.nodes[id] {
                needed[lhs as usize] = true;
                needed[rhs as usize] = true;
            }
        }
    }

    let mut done = vec![false; n];
    let mut computed_at = vec![usize::MAX; n];
    let mut steps = Vec::new();
    let mut calls = Vec::new();
    let mut pending: Vec<Node> = Vec::new();
    for proto in protos {
        match proto {
            Proto::Pure(lo, hi) => {
                pending.extend([lo, hi].into_iter().filter(|&w| needed[w as usize]));
            }
            Proto::Effect(step) => {
                let is_call = matches!(step, Step::Call { .. });
                if is_call {
                    for w in pending.drain(..) {
                        schedule(&arena, w, &mut done, &mut computed_at, &mut steps);
                    }
                }
                for r in step_reads(&arena, &step) {
                    schedule(&arena, r, &mut done, &mut computed_at, &mut steps);
                }
                if is_call {
                    calls.push(steps.len());
                }
                steps.push(step);
            }
        }
    }
    for r in term_roots(&arena, &term, &params, index, &done) {
        schedule(&arena, r, &mut done, &mut computed_at, &mut steps);
    }

    let mut last_use: Vec<Option<usize>> = vec![None; n];
    let mut touch = |r: Node, idx: usize| {
        if !matches!(arena.nodes[r as usize], Sym32::Const(_) | Sym32::MemBase) {
            last_use[r as usize] = Some(idx);
        }
    };
    for (idx, step) in steps.iter().enumerate() {
        for r in step_reads(&arena, step) {
            touch(r, idx);
        }
    }
    for r in term.reads() {
        touch(r, steps.len());
    }

    Ok(Dag {
        arena,
        params,
        steps,
        term,
        calls,
        last_use,
        computed_at,
    })
}

fn loc_words(loc: ValLoc) -> (AtomLoc, Option<AtomLoc>) {
    match loc {
        ValLoc::Reg32(r) => (AtomLoc::Reg(r), None),
        ValLoc::Spill32(s) => (AtomLoc::Spill(s), None),
        ValLoc::Reg64(lo, hi) => (AtomLoc::Reg(lo), Some(AtomLoc::Reg(hi))),
        ValLoc::Spill64(s) => (AtomLoc::Spill(s), Some(AtomLoc::Spill(s + 1))),
    }
}

/// Choose a location for every block parameter.
///
/// Parameter words related by an edge that forwards one unchanged (or updates it in place)
/// want the same register, weighted by how often the edge runs; entry parameters want their
/// ABI register; a word that must survive a call in its block needs a callee-saved register.
fn assign_param_locs(f: &FunctionV2, has_mem: bool, dags: &[Dag], cfg: &Cfg) -> Vec<Vec<ValLoc>> {
    let nb = f.blocks.len();
    // Index of each parameter's first word among its block's parameter words.
    let first: Vec<Vec<usize>> = dags
        .iter()
        .map(|dag| {
            let mut words = 0;
            dag.params
                .iter()
                .map(|&(_, hi)| {
                    let at = words;
                    words += 1 + usize::from(hi.is_some());
                    at
                })
                .collect()
        })
        .collect();
    let mut base = vec![0usize; nb + 1];
    for b in 0..nb {
        let words: usize = dags[b]
            .params
            .iter()
            .map(|&(_, hi)| 1 + usize::from(hi.is_some()))
            .sum();
        base[b + 1] = base[b] + words;
    }
    let n = base[nb];
    let node_block: Vec<usize> = (0..nb)
        .flat_map(|b| std::iter::repeat(b).take(base[b + 1] - base[b]))
        .collect();
    let word_of = |b: usize, node: Node| -> Option<usize> {
        match dags[b].kind(node) {
            Sym32::ParamLo(i) => Some(base[b] + first[b][i as usize]),
            Sym32::ParamHi(i) => Some(base[b] + first[b][i as usize] + 1),
            _ => None,
        }
    };

    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    let mut prefs: Vec<Vec<(u8, u64)>> = vec![Vec::new(); n];
    let mut needs_cs = vec![false; n];
    let first_arg = first_arg_reg(has_mem);
    let max_args = max_arg_words(has_mem);

    for (b, dag) in dags.iter().enumerate() {
        let w = cfg.freq[b];
        for (i, &(lo, hi)) in dag.params.iter().enumerate() {
            let x = base[b] + first[b][i];
            needs_cs[x] = dag.crosses_call(lo, -1);
            if let Some(hi) = hi {
                needs_cs[x + 1] = dag.crosses_call(hi, -1);
            }
        }
        if b == 0 {
            for k in 0..base[1].min(max_args) {
                prefs[k].push((first_arg + k as u8, 1));
            }
        }
        let link = |adj: &mut Vec<Vec<(usize, u64)>>, x: usize, y: usize| {
            if node_block[x] != node_block[y] {
                adj[x].push((y, w));
                adj[y].push((x, w));
            }
        };
        let last_call = dag.calls.last().map(|&k| &dag.steps[k]);
        // Parameters of successors fed by the same computed word want to agree.
        let mut fed: Vec<(Node, usize)> = Vec::new();
        for edge in dag.term.edges() {
            for (k, &a) in edge.args.iter().enumerate() {
                let y = base[edge.target] + k;
                match dag.kind(a) {
                    Sym32::Const(_) | Sym32::MemBase => continue,
                    Sym32::ParamLo(_) | Sym32::ParamHi(_) => {
                        if let Some(x) = word_of(b, a) {
                            link(&mut adj, x, y);
                        }
                        continue;
                    }
                    Sym32::EffLo(_) | Sym32::EffHi(_) => {
                        if let Some(Step::Call { lo, hi, .. }) = last_call {
                            if a == *lo {
                                prefs[y].push((REG_A0, w));
                            } else if Some(a) == *hi {
                                prefs[y].push((REG_A1, w));
                            }
                        }
                    }
                    // A node computed from a parameter word that dies there can overwrite
                    // that word's register.
                    Sym32::Op { lhs, rhs, .. } => {
                        let at = dag.computed_at[a as usize];
                        let dying = [lhs, rhs].into_iter().find_map(|o| {
                            word_of(b, o).filter(|_| dag.last_use[o as usize] == Some(at))
                        });
                        if let Some(x) = dying {
                            link(&mut adj, x, y);
                        }
                    }
                }
                if let Some(&(_, prev)) = fed.iter().find(|&&(d, _)| d == a) {
                    link(&mut adj, prev, y);
                }
                fed.push((a, y));
            }
        }
        // A parameter consumed by the first call of its block, or returned without an
        // intervening call, is best delivered in the register that use reads.
        if let Some(&k) = dag.calls.first() {
            if let Step::Call { args, .. } = &dag.steps[k] {
                for (j, &a) in args.iter().enumerate().take(max_args) {
                    if let Some(x) = word_of(b, a) {
                        if dag.last_use[a as usize] == Some(k) {
                            prefs[x].push((first_arg + j as u8, w));
                        }
                    }
                }
            }
        } else if let Term::Return(words) = &dag.term {
            for (k, &a) in words.iter().enumerate() {
                if let Some(x) = word_of(b, a) {
                    prefs[x].push((REG_A0 + k as u8, w));
                }
            }
        }
    }

    // A word connected (through forwarding edges) to one that needs a callee-saved register
    // prefers one too: otherwise it is shuffled on every trip around a loop.
    let mut wants_cs = needs_cs.clone();
    let mut work: Vec<usize> = (0..n).filter(|&x| needs_cs[x]).collect();
    while let Some(x) = work.pop() {
        for &(y, _) in &adj[x] {
            // A word some instruction reads from a fixed register is moved once either way.
            if !wants_cs[y] && prefs[y].is_empty() {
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
    // Weight of the edges from each unassigned word to already assigned ones. A word with a
    // fixed-register preference counts as attached from the start.
    let mut pull: Vec<u64> = prefs.iter().map(|p| u64::from(!p.is_empty())).collect();
    let mut used_in_block = vec![0u32; nb];
    let mut usage = [0u32; 32];

    for _ in 0..n {
        // Grow outward from assigned words (strongest attachment first) so each choice sees
        // its neighbours' registers; start a new group at the heaviest remaining one.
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
        // used by the fewest words so far (unrelated groups end up in different registers),
        // then registers without a calling-convention role.
        let class_rank = |r: u8| u8::from(is_callee_saved_reg(r) != wants_cs[x]);
        let best = cs_pool
            .iter()
            .chain(TEMP_ORDER.iter().filter(|_| !needs_cs[x]))
            .copied()
            .enumerate()
            .filter(|&(_, r)| taken & bit(r) == 0)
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
            dags[b]
                .params
                .iter()
                .enumerate()
                .map(|(i, &(_, hi))| {
                    let x = base[b] + first[b][i];
                    match (reg_of[x], hi.map(|_| reg_of[x + 1])) {
                        (Some(r), None) => ValLoc::Reg32(r),
                        (Some(lo), Some(Some(hi))) => ValLoc::Reg64(lo, hi),
                        (None, None) => {
                            next_spill += 1;
                            ValLoc::Spill32(next_spill - 1)
                        }
                        (_, Some(_)) => {
                            next_spill += 2;
                            ValLoc::Spill64(next_spill - 2)
                        }
                    }
                })
                .collect()
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Free,
    /// Home of a live node.
    Node(Node),
    /// Holds a constant that later uses may share; may be overwritten at any time.
    Const(u32),
}

/// One emitted element of a block; branch targets are resolved once all blocks are placed.
enum Item {
    I(Rv32iInstr),
    /// `jal x0, <start of block>`.
    Jump(usize),
    /// `jal ra, <entry of function>`.
    Call(usize),
    /// `bne`/`beq reg, x0` to this block's `Stub`.
    CondBr {
        bne: bool,
        reg: u8,
    },
    /// Position of the second edge stub of a `BrIf` block.
    Stub,
    /// Restore saved registers, release the frame, return.
    Epilogue,
}

/// Function-wide state shared by the blocks' generators.
struct Frame {
    has_mem: bool,
    cfg: Cfg,
    /// Locations of every block's parameter words, flattened.
    param_words: Vec<Vec<AtomLoc>>,
    used_callee: u32,
    spill_slots: u32,
}

struct BlockGen<'a> {
    fr: &'a mut Frame,
    dag: &'a Dag,
    b: usize,
    regs: [Slot; 32],
    /// Home of each node that has one.
    loc: Vec<Option<AtomLoc>>,
    spill_busy: Vec<bool>,
    /// Registers a node would like to be computed into, most wanted first.
    hints: Vec<(Node, u8)>,
    /// Registers some node of this block is hinted toward.
    avoid: u32,
    out: Vec<Rv32iInstr>,
    items: Vec<Item>,
}

fn rr_instr(op: RvAluOp, rd: u8, rs1: u8, rs2: u8) -> Rv32iInstr {
    match op {
        RvAluOp::Add => Rv32iInstr::Add { rd, rs1, rs2 },
        RvAluOp::Sub => Rv32iInstr::Sub { rd, rs1, rs2 },
        RvAluOp::And => Rv32iInstr::And { rd, rs1, rs2 },
        RvAluOp::Or => Rv32iInstr::Or { rd, rs1, rs2 },
        RvAluOp::Xor => Rv32iInstr::Xor { rd, rs1, rs2 },
        RvAluOp::Sll => Rv32iInstr::Sll { rd, rs1, rs2 },
        RvAluOp::Srl => Rv32iInstr::Srl { rd, rs1, rs2 },
        RvAluOp::Sra => Rv32iInstr::Sra { rd, rs1, rs2 },
        RvAluOp::Slt => Rv32iInstr::Slt { rd, rs1, rs2 },
        RvAluOp::Sltu => Rv32iInstr::Sltu { rd, rs1, rs2 },
    }
}

/// The immediate form of `op` with right operand `c`, where one denotes the same node. A
/// 32-bit shift by more than 31 has none: Gate 2 keeps such a count unreduced.
fn imm_instr(op: RvAluOp, c: u32, rd: u8, rs1: u8) -> Option<Rv32iInstr> {
    let imm12 = c & 0xFFF;
    let small = fits_simm12(c);
    Some(match op {
        RvAluOp::Add if small => Rv32iInstr::Addi { rd, rs1, imm12 },
        RvAluOp::And if small => Rv32iInstr::Andi { rd, rs1, imm12 },
        RvAluOp::Or if small => Rv32iInstr::Ori { rd, rs1, imm12 },
        RvAluOp::Xor if small => Rv32iInstr::Xori { rd, rs1, imm12 },
        RvAluOp::Slt if small => Rv32iInstr::Slti { rd, rs1, imm12 },
        RvAluOp::Sltu if small => Rv32iInstr::Sltiu { rd, rs1, imm12 },
        RvAluOp::Sll if c < 32 => Rv32iInstr::Slli {
            rd,
            rs1,
            shamt: c as u8,
        },
        RvAluOp::Srl if c < 32 => Rv32iInstr::Srli {
            rd,
            rs1,
            shamt: c as u8,
        },
        RvAluOp::Sra if c < 32 => Rv32iInstr::Srai {
            rd,
            rs1,
            shamt: c as u8,
        },
        _ => return None,
    })
}

impl<'a> BlockGen<'a> {
    fn new(fr: &'a mut Frame, dag: &'a Dag, b: usize) -> Self {
        let mut g = BlockGen {
            dag,
            b,
            regs: [Slot::Free; 32],
            loc: vec![None; dag.arena.nodes.len()],
            spill_busy: vec![false; fr.spill_slots as usize],
            hints: Vec::new(),
            avoid: 0,
            out: Vec::new(),
            items: Vec::new(),
            fr,
        };
        let mut words = g.fr.param_words[b].clone().into_iter();
        for &(lo, hi) in &dag.params {
            for node in std::iter::once(lo).chain(hi) {
                let at = words.next().expect("one location per parameter word");
                // A parameter nothing reads leaves its location free.
                if dag.last_use[node as usize].is_some() {
                    g.loc[node as usize] = Some(at);
                    match at {
                        AtomLoc::Reg(r) => g.regs[r as usize] = Slot::Node(node),
                        AtomLoc::Spill(s) => g.spill_busy[s as usize] = true,
                    }
                }
            }
        }
        g
    }

    fn hint(&mut self, n: Node, r: u8) {
        if matches!(
            self.dag.kind(n),
            Sym32::Op { .. } | Sym32::EffLo(_) | Sym32::EffHi(_)
        ) {
            self.hints.push((n, r));
            self.avoid |= bit(r);
        }
    }

    /// Record where the nodes computed in this block are consumed.
    fn collect_hints(&mut self) {
        let dag = self.dag;
        let mut edges = dag.term.edges();
        // The fallthrough edge runs without a jump: serve its moves first.
        edges.sort_by_key(|e| self.fr.cfg.next[self.b] != Some(e.target));
        for edge in edges {
            for (k, &a) in edge.args.iter().enumerate() {
                if let AtomLoc::Reg(r) = self.fr.param_words[edge.target][k] {
                    self.hint(a, r);
                }
            }
        }
        if let Term::Return(words) = &dag.term {
            for (k, &a) in words.iter().enumerate() {
                self.hint(a, REG_A0 + k as u8);
            }
        }
        let first_arg = first_arg_reg(self.fr.has_mem);
        for &k in &dag.calls {
            if let Step::Call { args, .. } = &dag.steps[k] {
                for (j, &a) in args.iter().enumerate().take(max_arg_words(self.fr.has_mem)) {
                    if dag.last_use[a as usize] == Some(k) {
                        self.hint(a, first_arg + j as u8);
                    }
                }
            }
        }
    }

    fn flush(&mut self) {
        self.items.extend(self.out.drain(..).map(Item::I));
    }

    fn alloc_spill(&mut self) -> u32 {
        let s = match self.spill_busy.iter().position(|&busy| !busy) {
            Some(s) => s,
            None => {
                self.spill_busy.push(false);
                self.spill_busy.len() - 1
            }
        };
        self.spill_busy[s] = true;
        self.fr.spill_slots = self.fr.spill_slots.max(s as u32 + 1);
        s as u32
    }

    fn set_reg(&mut self, n: Node, r: u8) {
        self.regs[r as usize] = Slot::Node(n);
        self.loc[n as usize] = Some(AtomLoc::Reg(r));
        if is_callee_saved_reg(r) {
            self.fr.used_callee |= bit(r);
        }
    }

    /// A register holding constant `c`, materializing it into a spare register (kept for
    /// later uses in this block) or else into `scratch`.
    fn const_reg(&mut self, c: u32, scratch: u8) -> u8 {
        if c == 0 {
            return REG_ZERO;
        }
        if let Some(r) = (0..32u8).find(|&r| self.regs[r as usize] == Slot::Const(c)) {
            return r;
        }
        let spare = TEMP_ORDER
            .iter()
            .copied()
            .find(|&r| self.regs[r as usize] == Slot::Free && self.avoid & bit(r) == 0);
        let rd = match spare {
            Some(r) => {
                self.regs[r as usize] = Slot::Const(c);
                r
            }
            None => scratch,
        };
        emit_const32(&mut self.out, rd, c, true);
        rd
    }

    /// A register holding node `n`, reading a spilled node or a constant into `scratch`.
    fn operand(&mut self, n: Node, scratch: u8) -> Result<u8, String> {
        match self.dag.kind(n) {
            Sym32::Const(c) => Ok(self.const_reg(c, scratch)),
            Sym32::MemBase => Ok(REG_S11),
            _ => match self.loc[n as usize] {
                Some(AtomLoc::Reg(r)) => Ok(r),
                Some(AtomLoc::Spill(s)) => {
                    self.out.push(Rv32iInstr::Lw {
                        rd: scratch,
                        rs1: REG_SP,
                        imm12: s * 4,
                    });
                    Ok(scratch)
                }
                None => Err(format!("node {n} read before it has a location")),
            },
        }
    }

    fn src(&self, n: Node) -> Result<AtomSrc, String> {
        Ok(match self.dag.kind(n) {
            Sym32::Const(c) => AtomSrc::Imm(c),
            Sym32::MemBase => AtomSrc::Loc(AtomLoc::Reg(REG_S11)),
            _ => AtomSrc::Loc(
                self.loc[n as usize]
                    .ok_or_else(|| format!("node {n} moved before it has a location"))?,
            ),
        })
    }

    /// Give up the home of `n` if step `idx` was its last reader.
    fn release(&mut self, n: Node, idx: usize) {
        if self.dag.last_use[n as usize] != Some(idx) {
            return;
        }
        match self.loc[n as usize].take() {
            Some(AtomLoc::Reg(r)) => self.regs[r as usize] = Slot::Free,
            Some(AtomLoc::Spill(s)) => self.spill_busy[s as usize] = false,
            None => {}
        }
    }

    fn pick_reg(&self, n: Node, crossing: bool) -> Option<u8> {
        let ok = |r: u8| {
            !matches!(self.regs[r as usize], Slot::Node(_)) && (!crossing || is_callee_saved_reg(r))
        };
        if let Some(&(_, r)) = self.hints.iter().find(|&&(h, r)| h == n && ok(r)) {
            return Some(r);
        }
        let pool = callee_pool(self.fr.has_mem);
        let paid = pool
            .iter()
            .copied()
            .filter(|&r| self.fr.used_callee & bit(r) != 0);
        let fresh = pool
            .iter()
            .copied()
            .filter(|&r| self.fr.used_callee & bit(r) == 0);
        if crossing {
            return paid.chain(fresh).find(|&r| ok(r));
        }
        let free = |r: &u8| self.regs[*r as usize] == Slot::Free;
        let unhinted = |r: &u8| self.avoid & bit(*r) == 0;
        let temps = || TEMP_ORDER.iter().copied();
        // Cheapest first: an idle register nobody is waiting for, then one holding only a
        // cached constant, then one a later node would have liked, then callee-saved ones.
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

    /// Choose the home of node `n` defined by step `idx`. Returns the register to compute
    /// into and, for a spilled home, the slot `finish` must store it to.
    fn define(&mut self, n: Node, idx: usize) -> (u8, Option<u32>) {
        let crossing = self.dag.crosses_call(n, idx as isize);
        match self.pick_reg(n, crossing) {
            Some(r) => {
                self.set_reg(n, r);
                (r, None)
            }
            None => {
                let s = self.alloc_spill();
                self.loc[n as usize] = Some(AtomLoc::Spill(s));
                (SCRATCH_D, Some(s))
            }
        }
    }

    fn finish(&mut self, rd: u8, spill: Option<u32>) {
        if let Some(s) = spill {
            self.out.push(Rv32iInstr::Sw {
                rs1: REG_SP,
                rs2: rd,
                imm12: s * 4,
            });
        }
    }

    /// Move every node that outlives the call at step `idx` out of the caller-saved
    /// registers.
    fn evacuate(&mut self, idx: usize) {
        for r in 0..32u8 {
            let Slot::Node(n) = self.regs[r as usize] else {
                continue;
            };
            let outlives = matches!(self.dag.last_use[n as usize], Some(lu) if lu > idx);
            if !is_caller_saved_reg(r) || !outlives {
                continue;
            }
            self.regs[r as usize] = Slot::Free;
            let pool = callee_pool(self.fr.has_mem);
            let paid = pool
                .iter()
                .copied()
                .filter(|&c| self.fr.used_callee & bit(c) != 0);
            let fresh = pool
                .iter()
                .copied()
                .filter(|&c| self.fr.used_callee & bit(c) == 0);
            let target = paid
                .chain(fresh)
                .find(|&c| !matches!(self.regs[c as usize], Slot::Node(_)));
            match target {
                Some(c) => {
                    self.out.push(Rv32iInstr::Addi {
                        rd: c,
                        rs1: r,
                        imm12: 0,
                    });
                    self.set_reg(n, c);
                }
                None => {
                    let s = self.alloc_spill();
                    self.out.push(Rv32iInstr::Sw {
                        rs1: REG_SP,
                        rs2: r,
                        imm12: s * 4,
                    });
                    self.loc[n as usize] = Some(AtomLoc::Spill(s));
                }
            }
        }
    }

    fn step(&mut self, idx: usize, step: &Step) -> Result<(), String> {
        match step {
            Step::Compute(n) => {
                let Sym32::Op { op, lhs, rhs } = self.dag.kind(*n) else {
                    return Err(format!("node {n} scheduled but not an operation"));
                };
                let imm = match self.dag.kind(rhs) {
                    Sym32::Const(c) if imm_instr(op, c, 0, 0).is_some() => Some(c),
                    _ => None,
                };
                let rs1 = self.operand(lhs, SCRATCH_A)?;
                let rs2 = match imm {
                    Some(_) => REG_ZERO,
                    None => self.operand(rhs, SCRATCH_B)?,
                };
                self.release(lhs, idx);
                self.release(rhs, idx);
                let (rd, spill) = self.define(*n, idx);
                let instr = imm
                    .and_then(|c| imm_instr(op, c, rd, rs1))
                    .unwrap_or_else(|| rr_instr(op, rd, rs1, rs2));
                self.out.push(instr);
                self.finish(rd, spill);
            }
            Step::Load {
                width,
                signed,
                base,
                imm,
                result,
            } => {
                let rs1 = self.operand(*base, SCRATCH_A)?;
                self.release(*base, idx);
                let (rd, spill) = if self.dag.last_use[*result as usize].is_some() {
                    self.define(*result, idx)
                } else {
                    (REG_ZERO, None)
                };
                let imm12 = imm & 0xFFF;
                self.out.push(match (width, signed) {
                    (MemWidth::Byte, true) => Rv32iInstr::Lb { rd, rs1, imm12 },
                    (MemWidth::Byte, false) => Rv32iInstr::Lbu { rd, rs1, imm12 },
                    (MemWidth::Half, true) => Rv32iInstr::Lh { rd, rs1, imm12 },
                    (MemWidth::Half, false) => Rv32iInstr::Lhu { rd, rs1, imm12 },
                    _ => Rv32iInstr::Lw { rd, rs1, imm12 },
                });
                self.finish(rd, spill);
            }
            Step::Store {
                width,
                base,
                imm,
                val,
            } => {
                let rs1 = self.operand(*base, SCRATCH_A)?;
                let rs2 = self.operand(*val, SCRATCH_B)?;
                self.release(*base, idx);
                self.release(*val, idx);
                let imm12 = imm & 0xFFF;
                self.out.push(match width {
                    MemWidth::Byte => Rv32iInstr::Sb { rs1, rs2, imm12 },
                    MemWidth::Half => Rv32iInstr::Sh { rs1, rs2, imm12 },
                    _ => Rv32iInstr::Sw { rs1, rs2, imm12 },
                });
            }
            Step::Call {
                callee,
                args,
                lo,
                hi,
            } => {
                if args.len() > max_arg_words(self.fr.has_mem) {
                    return Err("exceeds ILP32 a0..a7 register arguments".into());
                }
                self.evacuate(idx);
                let mut moves = Vec::with_capacity(args.len() + 1);
                if self.fr.has_mem {
                    moves.push((AtomSrc::Loc(AtomLoc::Reg(REG_S11)), AtomLoc::Reg(REG_A0)));
                }
                let first_arg = first_arg_reg(self.fr.has_mem);
                for (j, &a) in args.iter().enumerate() {
                    moves.push((self.src(a)?, AtomLoc::Reg(first_arg + j as u8)));
                }
                emit_parallel_moves(&mut self.out, &moves, true);
                for &a in args {
                    self.release(a, idx);
                }
                self.flush();
                self.items.push(Item::Call(*callee));
                for r in 0..32u8 {
                    if is_caller_saved_reg(r) {
                        if let Slot::Node(n) = self.regs[r as usize] {
                            self.loc[n as usize] = None;
                        }
                        self.regs[r as usize] = Slot::Free;
                    }
                }
                for (node, r) in [(Some(*lo), REG_A0), (*hi, REG_A1)] {
                    if let Some(node) = node {
                        if self.dag.last_use[node as usize].is_some() {
                            self.set_reg(node, r);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn edge_moves(&mut self, edge: &Edge) -> Result<(), String> {
        let moves = edge
            .args
            .iter()
            .zip(&self.fr.param_words[edge.target])
            .map(|(&a, &to)| Ok((self.src(a)?, to)))
            .collect::<Result<Vec<_>, String>>()?;
        emit_parallel_moves(&mut self.out, &moves, true);
        Ok(())
    }

    fn terminator(&mut self) -> Result<(), String> {
        let dag = self.dag;
        let next = self.fr.cfg.next[self.b];
        match &dag.term {
            Term::Trap => {
                self.out.push(Rv32iInstr::Jal {
                    rd: REG_ZERO,
                    imm21: 0,
                });
                self.flush();
            }
            Term::Return(words) => {
                let moves = words
                    .iter()
                    .enumerate()
                    .map(|(k, &w)| Ok((self.src(w)?, AtomLoc::Reg(REG_A0 + k as u8))))
                    .collect::<Result<Vec<_>, String>>()?;
                emit_parallel_moves(&mut self.out, &moves, true);
                self.flush();
                self.items.push(Item::Epilogue);
            }
            Term::Jump(edge) => {
                self.edge_moves(edge)?;
                self.flush();
                if next != Some(edge.target) {
                    self.items.push(Item::Jump(edge.target));
                }
            }
            Term::BrIf {
                cond,
                then_edge,
                else_edge,
            } => {
                let reg = self.operand(*cond, SCRATCH_A)?;
                // The branch is taken to the second stub, the only one that can fall
                // through: give it the edge to the block placed next.
                let bne = next == Some(then_edge.target);
                let (first, second) = if bne {
                    (else_edge, then_edge)
                } else {
                    (then_edge, else_edge)
                };
                self.flush();
                self.items.push(Item::CondBr { bne, reg });
                self.edge_moves(first)?;
                self.flush();
                self.items.push(Item::Jump(first.target));
                self.items.push(Item::Stub);
                self.edge_moves(second)?;
                self.flush();
                if next != Some(second.target) {
                    self.items.push(Item::Jump(second.target));
                }
            }
        }
        Ok(())
    }
}

fn emit_block(fr: &mut Frame, dag: &Dag, b: usize) -> Result<Vec<Item>, String> {
    let mut g = BlockGen::new(fr, dag, b);
    g.collect_hints();
    for (idx, step) in dag.steps.iter().enumerate() {
        g.step(idx, step)?;
    }
    g.terminator()?;
    Ok(g.items)
}

struct FuncCode {
    prog: Vec<Rv32iInstr>,
    /// Indices are relative to `prog`.
    plan: Rv32iFuncPlan,
    /// `(index of the jal, callee)`.
    calls: Vec<(usize, usize)>,
}

fn jal_imm(from: usize, to: usize, what: &str) -> Result<u32, String> {
    let diff = (to as i64 - from as i64) * 4;
    if !(-1_048_576..=1_048_574).contains(&diff) {
        return Err(format!("{what} offset out of RV32I J-type range"));
    }
    Ok((diff as u32) & 0x1F_FFFF)
}

fn codegen_function(m: &ModuleV2, f: &FunctionV2) -> Result<FuncCode, String> {
    if f.blocks.is_empty() {
        return Err("function has no blocks".into());
    }
    let has_mem = m.mem_size > 0;
    let dags = f
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| plan_block(m, f, block, index))
        .collect::<Result<Vec<_>, String>>()?;
    let cfg = Cfg::new(f);
    let param_locs = assign_param_locs(f, has_mem, &dags, &cfg);
    let mut fr = Frame {
        has_mem,
        param_words: param_locs
            .iter()
            .map(|locs| {
                locs.iter()
                    .flat_map(|&loc| {
                        let (lo, hi) = loc_words(loc);
                        std::iter::once(lo).chain(hi)
                    })
                    .collect()
            })
            .collect(),
        used_callee: if has_mem { bit(REG_S11) } else { 0 },
        spill_slots: 0,
        cfg,
    };
    for words in &fr.param_words {
        for &word in words {
            match word {
                AtomLoc::Reg(r) if is_callee_saved_reg(r) => fr.used_callee |= bit(r),
                AtomLoc::Reg(_) => {}
                AtomLoc::Spill(s) => fr.spill_slots = fr.spill_slots.max(s + 1),
            }
        }
    }
    if fr.param_words[0].len() > max_arg_words(has_mem) {
        return Err("exceeds ILP32 a0..a7 register arguments".into());
    }

    let order = fr.cfg.order.clone();
    let mut block_items: Vec<Vec<Item>> = f.blocks.iter().map(|_| Vec::new()).collect();
    for &b in &order {
        block_items[b] = emit_block(&mut fr, &dags[b], b)?;
    }

    let saved: Vec<u8> = (0..32u8)
        .filter(|&r| fr.used_callee & bit(r) != 0)
        .collect();
    let frame = (((fr.spill_slots + saved.len() as u32 + 1) * 4 + 15) / 16 * 16).max(16);
    if frame > 1024 {
        return Err(format!("frame_bytes {frame} exceeds 1024"));
    }
    let saved_at = |k: usize| frame - 8 - (k as u32) * 4;

    let mut prog = vec![
        Rv32iInstr::Addi {
            rd: REG_SP,
            rs1: REG_SP,
            imm12: 0u32.wrapping_sub(frame) & 0xFFF,
        },
        Rv32iInstr::Sw {
            rs1: REG_SP,
            rs2: REG_RA,
            imm12: frame - 4,
        },
    ];
    for (k, &r) in saved.iter().enumerate() {
        prog.push(Rv32iInstr::Sw {
            rs1: REG_SP,
            rs2: r,
            imm12: saved_at(k),
        });
    }
    let mut entry_moves = Vec::new();
    if has_mem {
        entry_moves.push((AtomSrc::Loc(AtomLoc::Reg(REG_A0)), AtomLoc::Reg(REG_S11)));
    }
    let first_arg = first_arg_reg(has_mem);
    for (k, &to) in fr.param_words[0].iter().enumerate() {
        entry_moves.push((AtomSrc::Loc(AtomLoc::Reg(first_arg + k as u8)), to));
    }
    emit_parallel_moves(&mut prog, &entry_moves, true);

    let mut plans: Vec<Option<Rv32iBlockPlan>> = f.blocks.iter().map(|_| None).collect();
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    let mut branches: Vec<(usize, usize, bool, u8)> = Vec::new();
    let mut calls = Vec::new();
    for &b in &order {
        let start_idx = prog.len() as u32;
        let mut br_idx = 0u32;
        let mut else_stub_idx = 0u32;
        for item in &block_items[b] {
            match *item {
                Item::I(i) => prog.push(i),
                Item::Jump(target) => {
                    jumps.push((prog.len(), target));
                    prog.push(Rv32iInstr::Jal {
                        rd: REG_ZERO,
                        imm21: 0,
                    });
                }
                Item::Call(callee) => {
                    calls.push((prog.len(), callee));
                    prog.push(Rv32iInstr::Jal {
                        rd: REG_RA,
                        imm21: 0,
                    });
                }
                Item::CondBr { bne, reg } => {
                    br_idx = prog.len() as u32;
                    branches.push((prog.len(), b, bne, reg));
                    prog.push(Rv32iInstr::Beq {
                        rs1: reg,
                        rs2: REG_ZERO,
                        imm13: 0,
                    });
                }
                Item::Stub => else_stub_idx = prog.len() as u32,
                Item::Epilogue => {
                    for (k, &r) in saved.iter().enumerate() {
                        prog.push(Rv32iInstr::Lw {
                            rd: r,
                            rs1: REG_SP,
                            imm12: saved_at(k),
                        });
                    }
                    prog.push(Rv32iInstr::Lw {
                        rd: REG_RA,
                        rs1: REG_SP,
                        imm12: frame - 4,
                    });
                    prog.push(Rv32iInstr::Addi {
                        rd: REG_SP,
                        rs1: REG_SP,
                        imm12: frame,
                    });
                    prog.push(Rv32iInstr::Jalr {
                        rd: REG_ZERO,
                        rs1: REG_RA,
                        imm12: 0,
                    });
                }
            }
        }
        plans[b] = Some(Rv32iBlockPlan {
            start_idx,
            end_idx: prog.len() as u32,
            br_idx,
            else_stub_idx,
            param_locs: param_locs[b].clone(),
        });
    }
    let blocks: Vec<Rv32iBlockPlan> = plans
        .into_iter()
        .map(|p| p.ok_or_else(|| "block missing from the layout".to_string()))
        .collect::<Result<_, _>>()?;

    for (at, target) in jumps {
        prog[at] = Rv32iInstr::Jal {
            rd: REG_ZERO,
            imm21: jal_imm(at, blocks[target].start_idx as usize, "jump")?,
        };
    }
    for (at, b, bne, reg) in branches {
        let diff = (blocks[b].else_stub_idx as i64 - at as i64) * 4;
        if !(-4096..=4094).contains(&diff) {
            return Err("branch offset out of RV32I B-type range".into());
        }
        let imm13 = (diff as u32) & 0x1FFF;
        prog[at] = if bne {
            Rv32iInstr::Bne {
                rs1: reg,
                rs2: REG_ZERO,
                imm13,
            }
        } else {
            Rv32iInstr::Beq {
                rs1: reg,
                rs2: REG_ZERO,
                imm13,
            }
        };
    }

    Ok(FuncCode {
        prog,
        plan: Rv32iFuncPlan {
            entry_idx: 0,
            frame_bytes: frame,
            spill_slots: fr.spill_slots,
            saved_regs: saved,
            blocks,
        },
        calls,
    })
}

pub(crate) fn codegen_module(m: &ModuleV2) -> Result<(Rv32iPlan, Vec<u8>), String> {
    let mut prog: Vec<Rv32iInstr> = Vec::new();
    let mut funcs: Vec<Rv32iFuncPlan> = Vec::with_capacity(m.functions.len());
    let mut calls: Vec<(usize, usize)> = Vec::new();
    for f in &m.functions {
        let code = codegen_function(m, f)?;
        let base = prog.len();
        calls.extend(code.calls.iter().map(|&(at, callee)| (base + at, callee)));
        let mut plan = code.plan;
        plan.entry_idx += base as u32;
        for (block, ir) in plan.blocks.iter_mut().zip(&f.blocks) {
            block.start_idx += base as u32;
            block.end_idx += base as u32;
            if matches!(ir.term, TermV2::BrIf { .. }) {
                block.br_idx += base as u32;
                block.else_stub_idx += base as u32;
            }
        }
        prog.extend(code.prog);
        funcs.push(plan);
    }
    for (at, callee) in calls {
        let entry = funcs
            .get(callee)
            .ok_or_else(|| format!("call to unknown function {callee}"))?
            .entry_idx as usize;
        prog[at] = Rv32iInstr::Jal {
            rd: REG_RA,
            imm21: jal_imm(at, entry, "call")?,
        };
    }
    let mut code_bytes = Vec::with_capacity(prog.len() * 4);
    for instr in &prog {
        code_bytes.extend_from_slice(&encode_instr(*instr).to_le_bytes());
    }
    Ok((Rv32iPlan { funcs }, code_bytes))
}
