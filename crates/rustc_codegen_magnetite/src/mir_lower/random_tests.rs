//! Randomized differential tests for the MiniIR v2 optimization passes that accept any
//! valid function without lowering metadata (`known::settle`, `local::share`, `carry::hand_on`,
//! `branch::test_values`, `prune::drop_unread`, `inline::join_blocks`).

use magnetite_ir_v2::{
    cast_op_valid, eval_v2_module, validate_v2_module, BinOpV2, BlockV2, CastOp, EvalErrorV2,
    FunctionV2, InstrV2, IntTy, MemWidth, ModuleV2, TermV2, MINI_IR_V2_FEATURE_TRAP,
    MINI_IR_V2_VERSION,
};

use super::{branch, carry, data::StaticData, frame, inline, known, local, prune};

const TYS: [IntTy; 8] = [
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

const MEM_SIZE: u32 = 256;
const ADDR_MASK: u64 = (MEM_SIZE - 8) as u64;
const FUEL: u32 = 50_000;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len())]
    }

    fn interesting(&mut self) -> u64 {
        match self.below(7) {
            0 => self.below(4) as u64,
            1 => u64::MAX - self.below(4) as u64,
            2 => 1u64 << self.below(64),
            3 => (1u64 << self.below(64)).wrapping_sub(1),
            4 => 0x100u64 << self.below(8),
            _ => self.next(),
        }
    }
}

#[derive(Clone, Copy)]
struct Config {
    mem: bool,
    traps: bool,
    faulty_mem: bool,
    unmasked_consts: bool,
}

type Sig = (Vec<IntTy>, IntTy);

struct FnBuilder<'a> {
    rng: &'a mut Rng,
    cfg: Config,
    callees: &'a [Sig],
    value_types: Vec<IntTy>,
    blocks: Vec<BlockV2>,
    cur: usize,
    live: Vec<u32>,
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
        let val = if self.cfg.unmasked_consts && self.rng.below(6) == 0 {
            val
        } else {
            val & ty.mask()
        };
        self.push(InstrV2::Const { dst, ty, val });
        dst
    }

    fn value(&mut self, ty: IntTy) -> u32 {
        let have: Vec<u32> = self
            .live
            .iter()
            .copied()
            .filter(|&v| self.value_types[v as usize] == ty)
            .collect();
        if have.is_empty() || self.rng.below(7) == 0 {
            let val = self.rng.interesting();
            self.konst(ty, val)
        } else {
            self.rng.pick(&have)
        }
    }

    fn address(&mut self) -> u32 {
        if self.cfg.faulty_mem && self.rng.below(10) == 0 {
            // Occasionally emit unmasked addresses to test misalignment/OOB trap preservation.
            let base = self.value(IntTy::U32);
            if self.rng.below(2) == 0 {
                return base;
            }
            let off_val = self.rng.pick(&[1, 2, 3, MEM_SIZE as u64, u32::MAX as u64]);
            let off = self.konst(IntTy::U32, off_val);
            let dst = self.def(IntTy::U32);
            self.push(InstrV2::Binary {
                dst,
                op: BinOpV2::Add,
                op_ty: IntTy::U32,
                lhs: base,
                rhs: off,
            });
            return dst;
        }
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

    /// Emits a bit-packing and unpacking sequence to stress `local::share`'s packed-value tracking.
    fn pack_unpack(&mut self) {
        let (wide_ty, lo_ty, hi_ty, shift) = match self.rng.below(3) {
            0 => (IntTy::U32, IntTy::U8, IntTy::U16, self.rng.pick(&[4, 8, 16, 24])),
            1 => (IntTy::U32, IntTy::U16, IntTy::U8, self.rng.pick(&[8, 16, 24])),
            _ => (IntTy::U64, IntTy::U16, IntTy::U32, self.rng.pick(&[8, 16, 32, 48])),
        };
        let lo = self.value(lo_ty);
        let hi = self.value(hi_ty);
        let lo_w = self.def(wide_ty);
        self.push(InstrV2::Cast {
            dst: lo_w,
            op: CastOp::ZExt,
            src_ty: lo_ty,
            dst_ty: wide_ty,
            src: lo,
        });
        let hi_w = self.def(wide_ty);
        self.push(InstrV2::Cast {
            dst: hi_w,
            op: CastOp::ZExt,
            src_ty: hi_ty,
            dst_ty: wide_ty,
            src: hi,
        });
        let sh = self.konst(wide_ty, shift);
        let hi_s = self.def(wide_ty);
        self.push(InstrV2::Binary {
            dst: hi_s,
            op: BinOpV2::Shl,
            op_ty: wide_ty,
            lhs: hi_w,
            rhs: sh,
        });
        let join = self.rng.pick(&[BinOpV2::Or, BinOpV2::Xor, BinOpV2::Add]);
        let packed = self.def(wide_ty);
        self.push(InstrV2::Binary {
            dst: packed,
            op: join,
            op_ty: wide_ty,
            lhs: lo_w,
            rhs: hi_s,
        });
        // Extract high part and low part with shifts/truncations.
        let rsh_val = self.rng.pick(&[shift, 8, 16]);
        let rsh = self.konst(wide_ty, rsh_val);
        let extracted = self.def(wide_ty);
        self.push(InstrV2::Binary {
            dst: extracted,
            op: BinOpV2::ShrU,
            op_ty: wide_ty,
            lhs: packed,
            rhs: rsh,
        });
        let cut_ty = self.rng.pick(&[lo_ty, hi_ty]);
        let cut = self.def(cut_ty);
        self.push(InstrV2::Cast {
            dst: cut,
            op: CastOp::Trunc,
            src_ty: wide_ty,
            dst_ty: cut_ty,
            src: packed,
        });
    }

    fn instr(&mut self) {
        match self.rng.below(15) {
            0..=5 => {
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
            6 | 7 => {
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
            8 if !self.live.is_empty() => {
                let src = self.rng.pick(&self.live.clone());
                let dst = self.def(self.value_types[src as usize]);
                self.push(InstrV2::Copy { dst, src });
            }
            9 | 10 if self.cfg.mem => {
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
            11 if self.cfg.mem => {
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
            12 if !self.callees.is_empty() && self.calls_left > 0 => {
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
            13 => self.pack_unpack(),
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

    fn forwarded(&mut self) -> Vec<u32> {
        if self.live.is_empty() {
            self.konst(IntTy::U32, 0);
        }
        let mut pool = self.live.clone();
        let n = 1 + self.rng.below(4.min(pool.len()));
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

        let join_tys: Vec<IntTy> = (0..1 + self.rng.below(4))
            .map(|_| self.rng.pick(&TYS))
            .collect();
        let (join, join_params) = self.new_block(&join_tys);
        for (i, (arm, params)) in [(then_target, then_params), (else_target, else_params)]
            .into_iter()
            .enumerate()
        {
            self.enter(arm, params);
            self.body();
            if self.cfg.traps && i == 1 && self.rng.below(5) == 0 {
                self.blocks[self.cur].term = TermV2::Trap;
            } else {
                let args = join_tys.iter().map(|&t| self.value(t)).collect();
                self.blocks[self.cur].term = TermV2::Jump { target: join, args };
            }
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
    cfg: Config,
    callees: &[Sig],
    name: Vec<u8>,
) -> (FunctionV2, Sig) {
    let params: Vec<IntTy> = (0..rng.below(5)).map(|_| rng.pick(&TYS)).collect();
    let ret_ty = rng.pick(&TYS);
    let mut b = FnBuilder {
        rng,
        cfg,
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
    if cfg.traps && b.rng.below(10) == 0 {
        b.blocks[b.cur].term = TermV2::Trap;
    } else {
        let val = b.value(ret_ty);
        b.blocks[b.cur].term = TermV2::Return { val };
    }
    let f = FunctionV2 {
        name,
        value_types: b.value_types,
        param_count: params.len() as u32,
        ret_ty,
        blocks: b.blocks,
    };
    (f, (params, ret_ty))
}

fn random_module(rng: &mut Rng, cfg: Config) -> (ModuleV2, Vec<IntTy>) {
    let mut functions = Vec::new();
    let mut sigs: Vec<Sig> = Vec::new();
    for i in 0..1 + rng.below(3) {
        let (f, sig) = random_function(rng, cfg, &sigs, format!("f{i}").into_bytes());
        functions.push(f);
        sigs.push(sig);
    }
    let has_trap = functions
        .iter()
        .any(|f| f.blocks.iter().any(|b| matches!(b.term, TermV2::Trap)));
    let m = ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags: if has_trap { MINI_IR_V2_FEATURE_TRAP } else { 0 },
        mem_size: if cfg.mem { MEM_SIZE } else { 0 },
        entry_func: (functions.len() - 1) as u32,
        functions,
    };
    let entry_params = sigs.pop().unwrap().0;
    (m, entry_params)
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Ok(u64, Vec<u8>),
    Err(EvalErrorV2),
}

fn run(m: &ModuleV2, args: &[u64], init_mem: &[u8]) -> Outcome {
    match eval_v2_module(m, m.entry_func, args, init_mem, FUEL) {
        Ok(o) => Outcome::Ok(o.value, o.mem),
        Err(e) => Outcome::Err(e),
    }
}

fn check_pass(
    seed: u64,
    label: &str,
    before: &ModuleV2,
    inputs: &[Vec<u64>],
    init_mem: &[u8],
    transform: impl Fn(&mut FunctionV2),
) {
    let mut after = before.clone();
    for f in &mut after.functions {
        transform(f);
    }
    assert!(
        validate_v2_module(&after),
        "seed {seed}, pass `{label}` produced invalid module"
    );
    for args in inputs {
        let want = run(before, args, init_mem);
        if want == Outcome::Err(EvalErrorV2::OutOfFuel) {
            continue;
        }
        let got = run(&after, args, init_mem);
        assert_eq!(
            got, want,
            "seed {seed}, pass `{label}`, args {args:?} changed semantics"
        );
    }
}

#[test]
fn standalone_passes_preserve_random_modules() {
    let empty_data = StaticData::new(0);
    for seed in 0..480u64 {
        let mut rng = Rng::new(seed);
        let cfg = Config {
            mem: seed % 4 != 0,
            traps: seed % 2 == 1,
            faulty_mem: seed % 8 == 3,
            unmasked_consts: seed % 5 == 0,
        };
        let (module, param_tys) = random_module(&mut rng, cfg);
        assert!(
            validate_v2_module(&module),
            "seed {seed}: generator produced invalid module"
        );

        let inputs: Vec<Vec<u64>> = (0..4)
            .map(|_| {
                param_tys
                    .iter()
                    .map(|&ty| rng.interesting() & ty.mask())
                    .collect()
            })
            .collect();
        let init_mem: Vec<u8> = if cfg.mem {
            (0..MEM_SIZE).map(|i| (i.wrapping_mul(37).wrapping_add(seed as u32)) as u8).collect()
        } else {
            Vec::new()
        };

        check_pass(seed, "known::settle", &module, &inputs, &init_mem, |f| {
            known::settle(f, &[], &[], &empty_data);
        });
        check_pass(seed, "local::share", &module, &inputs, &init_mem, |f| {
            local::share(f);
        });
        check_pass(seed, "carry::hand_on", &module, &inputs, &init_mem, |f| {
            carry::hand_on(f);
        });
        check_pass(seed, "branch::test_values", &module, &inputs, &init_mem, |f| {
            while branch::test_values(f) {}
        });
        check_pass(seed, "prune::drop_unread", &module, &inputs, &init_mem, |f| {
            prune::drop_unread(f);
        });
        check_pass(seed, "inline::join_blocks", &module, &inputs, &init_mem, |f| {
            inline::join_blocks(f, &mut frame::StackInfo::default());
        });
        check_pass(seed, "combined_pipeline", &module, &inputs, &init_mem, |f| {
            prune::drop_unread(f);
            for _ in 0..4 {
                if !known::settle(f, &[], &[], &empty_data) {
                    break;
                }
                prune::drop_unread(f);
                inline::join_blocks(f, &mut frame::StackInfo::default());
            }
            local::share(f);
            prune::drop_unread(f);
            if carry::hand_on(f) {
                prune::drop_unread(f);
            }
            while branch::test_values(f) {
                prune::drop_unread(f);
            }
        });
    }
}
