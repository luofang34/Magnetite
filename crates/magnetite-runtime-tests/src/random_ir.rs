//! Deterministic random MiniIR v2 modules for stressing the untrusted code generators.
//!
//! Every module terminates and never faults: loops have constant trip counts, calls only go
//! to lower-numbered functions, and memory addresses are masked into bounds.

use magnetite_ir_v2::{
    cast_op_valid, mask_val, BinOpV2, BlockV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth,
    ModuleV2, TermV2, MINI_IR_V2_VERSION,
};

pub const TYS: [IntTy; 8] = [
    IntTy::U8,
    IntTy::I8,
    IntTy::U16,
    IntTy::I16,
    IntTy::U32,
    IntTy::I32,
    IntTy::U64,
    IntTy::I64,
];

const OPS: [BinOpV2; 18] = [
    BinOpV2::Add,
    BinOpV2::Sub,
    BinOpV2::And,
    BinOpV2::Or,
    BinOpV2::Xor,
    BinOpV2::Shl,
    BinOpV2::ShrU,
    BinOpV2::ShrS,
    BinOpV2::Eq,
    BinOpV2::Ne,
    BinOpV2::LtU,
    BinOpV2::LeU,
    BinOpV2::GtU,
    BinOpV2::GeU,
    BinOpV2::LtS,
    BinOpV2::LeS,
    BinOpV2::GtS,
    BinOpV2::GeS,
];

const CASTS: [CastOp; 4] = [CastOp::ZExt, CastOp::SExt, CastOp::Trunc, CastOp::Bitcast];
const WIDTHS: [MemWidth; 4] = [
    MemWidth::Byte,
    MemWidth::Half,
    MemWidth::Word,
    MemWidth::DWord,
];

/// Linear memory size of modules generated with `Limits::mem`.
pub const MEM_SIZE: u32 = 256;
/// Keeps an address 8-byte aligned with room for a doubleword below `MEM_SIZE`.
const ADDR_MASK: u64 = (MEM_SIZE - 8) as u64;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len())]
    }

    /// A value biased toward the boundaries where width and sign handling go wrong.
    pub fn interesting(&mut self) -> u64 {
        match self.below(6) {
            0 => self.below(4) as u64,
            1 => u64::MAX - self.below(4) as u64,
            2 => 1u64 << self.below(64),
            3 => (1u64 << self.below(64)).wrapping_sub(1),
            _ => self.next(),
        }
    }
}

/// What a target's calling convention and frame limits allow.
#[derive(Clone, Copy)]
pub struct Limits {
    pub mem: bool,
    pub max_params: usize,
    /// Upper bound on the values forwarded along one edge; above the register count this
    /// forces spill-slot block parameters.
    pub max_forwarded: usize,
}

type Sig = (Vec<IntTy>, IntTy);

struct FnBuilder<'a> {
    rng: &'a mut Rng,
    lim: Limits,
    callees: &'a [Sig],
    value_types: Vec<IntTy>,
    blocks: Vec<BlockV2>,
    cur: usize,
    live: Vec<u32>,
    /// Caps call sites per function so nested loops of calls stay within test step budgets.
    calls_left: usize,
}

impl FnBuilder<'_> {
    fn fresh(&mut self, ty: IntTy) -> u32 {
        self.value_types.push(ty);
        (self.value_types.len() - 1) as u32
    }

    fn push(&mut self, instr: InstrV2) {
        self.blocks[self.cur].instrs.push(instr);
    }

    fn def(&mut self, ty: IntTy) -> u32 {
        let v = self.fresh(ty);
        self.live.push(v);
        v
    }

    fn konst(&mut self, ty: IntTy, val: u64) -> u32 {
        let dst = self.def(ty);
        self.push(InstrV2::Const {
            dst,
            ty,
            val: mask_val(ty, val),
        });
        dst
    }

    /// A live value of type `ty`, or a new constant when there is none (or now and then).
    fn value(&mut self, ty: IntTy) -> u32 {
        let have: Vec<u32> = self
            .live
            .iter()
            .copied()
            .filter(|&v| self.value_types[v as usize] == ty)
            .collect();
        if have.is_empty() || self.rng.below(8) == 0 {
            let val = self.rng.interesting();
            self.konst(ty, val)
        } else {
            self.rng.pick(&have)
        }
    }

    fn address(&mut self) -> u32 {
        let base = self.value(IntTy::U32);
        let mask = self.konst(IntTy::U32, ADDR_MASK);
        let dst = self.def(IntTy::U32);
        self.push(InstrV2::Binary {
            dst,
            op: BinOpV2::And,
            op_ty: IntTy::U32,
            lhs: base,
            rhs: mask,
        });
        dst
    }

    fn instr(&mut self) {
        match self.rng.below(12) {
            0..=4 => {
                let (op, op_ty) = (self.rng.pick(&OPS), self.rng.pick(&TYS));
                let (lhs, rhs) = (self.value(op_ty), self.value(op_ty));
                let dst = self.def(op.result_ty(op_ty));
                self.push(InstrV2::Binary {
                    dst,
                    op,
                    op_ty,
                    lhs,
                    rhs,
                });
            }
            5 | 6 => {
                let (op, src_ty, dst_ty) = loop {
                    let c = (
                        self.rng.pick(&CASTS),
                        self.rng.pick(&TYS),
                        self.rng.pick(&TYS),
                    );
                    if cast_op_valid(c.0, c.1, c.2) {
                        break c;
                    }
                };
                let src = self.value(src_ty);
                let dst = self.def(dst_ty);
                self.push(InstrV2::Cast {
                    dst,
                    op,
                    src_ty,
                    dst_ty,
                    src,
                });
            }
            7 if !self.live.is_empty() => {
                let src = self.rng.pick(&self.live.clone());
                let dst = self.def(self.value_types[src as usize]);
                self.push(InstrV2::Copy { dst, src });
            }
            8 if self.lim.mem => {
                let (width, dst_ty) = loop {
                    let c = (self.rng.pick(&WIDTHS), self.rng.pick(&TYS));
                    if c.0.bits() <= c.1.bit_width() {
                        break c;
                    }
                };
                let addr = self.address();
                let dst = self.def(dst_ty);
                let signed = self.rng.below(2) == 0;
                self.push(InstrV2::Load {
                    dst,
                    width,
                    signed,
                    dst_ty,
                    addr,
                });
            }
            9 if self.lim.mem => {
                let ty = self.rng.pick(&TYS);
                let width = loop {
                    let w = self.rng.pick(&WIDTHS);
                    if w.bits() <= ty.bit_width() {
                        break w;
                    }
                };
                let (addr, val) = (self.address(), self.value(ty));
                self.push(InstrV2::Store { width, addr, val });
            }
            10 if !self.callees.is_empty() && self.calls_left > 0 => {
                self.calls_left -= 1;
                let callee = self.rng.below(self.callees.len());
                let (params, ret) = self.callees[callee].clone();
                let args = params.iter().map(|&t| self.value(t)).collect();
                let dst = self.def(ret);
                self.push(InstrV2::Call {
                    dst,
                    callee: callee as u32,
                    args,
                });
            }
            _ => {
                let ty = self.rng.pick(&TYS);
                let val = self.rng.interesting();
                self.konst(ty, val);
            }
        }
    }

    fn body(&mut self) {
        for _ in 0..self.rng.below(8) {
            self.instr();
        }
    }

    /// A shuffled subset of the live values, at least one, to forward along an edge.
    fn forwarded(&mut self) -> Vec<u32> {
        if self.live.is_empty() {
            self.konst(IntTy::U32, 0);
        }
        let mut pool = self.live.clone();
        let n = 1 + self.rng.below(self.lim.max_forwarded.min(pool.len()));
        (0..n)
            .map(|_| pool.swap_remove(self.rng.below(pool.len())))
            .collect()
    }

    fn new_block(&mut self, tys: &[IntTy]) -> (u32, Vec<u32>) {
        let params: Vec<u32> = tys.iter().map(|&t| self.fresh(t)).collect();
        self.blocks.push(BlockV2 {
            params: params.clone(),
            instrs: Vec::new(),
            term: TermV2::Trap,
        });
        ((self.blocks.len() - 1) as u32, params)
    }

    fn tys_of(&self, vals: &[u32]) -> Vec<IntTy> {
        vals.iter().map(|&v| self.value_types[v as usize]).collect()
    }

    fn enter(&mut self, block: u32, params: Vec<u32>) {
        self.cur = block as usize;
        self.live = params;
    }

    /// Ends the current block with a jump that forwards `args` and continues in the target.
    fn jump_to_new(&mut self, args: Vec<u32>) {
        let (target, params) = self.new_block(&self.tys_of(&args));
        self.blocks[self.cur].term = TermV2::Jump { target, args };
        self.enter(target, params);
    }

    fn diamond(&mut self) {
        let cond_ty = self.rng.pick(&TYS);
        let cond = self.value(cond_ty);
        let (then_args, else_args) = (self.forwarded(), self.forwarded());
        let (then_target, then_params) = self.new_block(&self.tys_of(&then_args));
        let (else_target, else_params) = self.new_block(&self.tys_of(&else_args));
        self.blocks[self.cur].term = TermV2::BrIf {
            cond,
            then_target,
            then_args,
            else_target,
            else_args,
        };

        let join_tys: Vec<IntTy> = (0..1 + self.rng.below(self.lim.max_forwarded))
            .map(|_| self.rng.pick(&TYS))
            .collect();
        let (join, join_params) = self.new_block(&join_tys);
        for (arm, params) in [(then_target, then_params), (else_target, else_params)] {
            self.enter(arm, params);
            self.body();
            let args = join_tys.iter().map(|&t| self.value(t)).collect();
            self.blocks[self.cur].term = TermV2::Jump { target: join, args };
        }
        self.enter(join, join_params);
    }

    fn counted_loop(&mut self) {
        let mut carried = self.forwarded();
        let zero = self.konst(IntTy::U32, 0);
        carried.insert(0, zero);
        let tys = self.tys_of(&carried);
        self.jump_to_new(carried);
        let header = self.cur as u32;

        self.body();
        let trips = 1 + self.rng.below(4) as u64;
        let trips = self.konst(IntTy::U32, trips);
        let counter = self.blocks[self.cur].params[0];
        let cond = self.def(IntTy::U32);
        self.push(InstrV2::Binary {
            dst: cond,
            op: BinOpV2::LtU,
            op_ty: IntTy::U32,
            lhs: counter,
            rhs: trips,
        });
        let mut then_args = self.forwarded();
        then_args.insert(0, counter);
        let else_args = self.forwarded();
        let (body, body_params) = self.new_block(&self.tys_of(&then_args));
        let (exit, exit_params) = self.new_block(&self.tys_of(&else_args));
        self.blocks[self.cur].term = TermV2::BrIf {
            cond,
            then_target: body,
            then_args,
            else_target: exit,
            else_args,
        };

        self.enter(body, body_params);
        let counter = self.live[0];
        self.body();
        let one = self.konst(IntTy::U32, 1);
        let next = self.def(IntTy::U32);
        self.push(InstrV2::Binary {
            dst: next,
            op: BinOpV2::Add,
            op_ty: IntTy::U32,
            lhs: counter,
            rhs: one,
        });
        let mut args = vec![next];
        args.extend(tys[1..].iter().map(|&t| self.value(t)));
        self.blocks[self.cur].term = TermV2::Jump {
            target: header,
            args,
        };

        self.enter(exit, exit_params);
    }
}

fn random_function(
    rng: &mut Rng,
    lim: Limits,
    callees: &[Sig],
    name: Vec<u8>,
) -> (FunctionV2, Sig) {
    let params: Vec<IntTy> = (0..rng.below(lim.max_params + 1))
        .map(|_| rng.pick(&TYS))
        .collect();
    let ret_ty = rng.pick(&TYS);
    let mut b = FnBuilder {
        rng,
        lim,
        callees,
        value_types: Vec::new(),
        blocks: Vec::new(),
        cur: 0,
        live: Vec::new(),
        calls_left: 3,
    };
    let (_, entry_params) = b.new_block(&params);
    b.enter(0, entry_params);
    for _ in 0..1 + b.rng.below(4) {
        b.body();
        match b.rng.below(4) {
            0 => {
                let args = b.forwarded();
                b.jump_to_new(args);
            }
            1 | 2 => b.diamond(),
            _ => b.counted_loop(),
        }
    }
    b.body();
    let val = b.value(ret_ty);
    b.blocks[b.cur].term = TermV2::Return { val };
    let f = FunctionV2 {
        name,
        value_types: b.value_types,
        param_count: params.len() as u32,
        ret_ty,
        blocks: b.blocks,
    };
    (f, (params, ret_ty))
}

/// A valid module whose entry function is the last one, with that function's parameter types.
pub fn random_module(rng: &mut Rng, lim: Limits) -> (ModuleV2, Vec<IntTy>) {
    let mut functions = Vec::new();
    let mut sigs: Vec<Sig> = Vec::new();
    for i in 0..1 + rng.below(3) {
        let (f, sig) = random_function(rng, lim, &sigs, format!("f{i}").into_bytes());
        functions.push(f);
        sigs.push(sig);
    }
    let m = ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags: 0,
        mem_size: if lim.mem { MEM_SIZE } else { 0 },
        entry_func: (functions.len() - 1) as u32,
        functions,
    };
    let entry_params = sigs.pop().unwrap().0;
    (m, entry_params)
}
