//! Dual-engine AArch64 (`A64`) runtime compatibility and 6-engine cross-backend
//! equivalence test suite for MiniIR v2 Gate 1 + Gate 2 (`compile_v2_aarch64_verified`).
//!
//! Runs the **exact same emitted A64 `.text` and `.boot.bin` bytes** (zero post-processing)
//! through:
//! 1. `magnetite_ir_v2::eval_v2_module` (backend-independent MiniIR v2 reference semantics),
//! 2. `disarm64` (`=0.2.0`) independent Armv8-A decoder (cross-checked against `decode_a64_bytes`),
//! 3. `unicorn-engine` (`=2.1.5`, QEMU TCG AArch64, safe API wrapper only),
//! 4. A self-contained `#[forbid(unsafe_code)]` pure-Rust A64 interpreter covering the emitted
//!    subset (checking `sp` 16-byte alignment, `.text` immutability, `x18` + `x19..=x30`
//!    sentinels, linear memory bytes, and inline `b .` traps).
//!
//! Test 6 additionally runs **6-engine cross-backend equivalence** on real `#![no_std]` Rust
//! fixture `.mni2` outputs from `rustc_codegen_magnetite`:
//!   RV32I (Sail 0.17 + `rrs-lib`) vs. Wasm v2 (SpaceWasm + `wasmi`) vs. AArch64 (Unicorn + pure-Rust A64).
//!
//! All non-SpaceWasm code is strictly `#[forbid(unsafe_code)]` (only `mod spacewasm_harness`
//! contains the minimal `unsafe` required by SpaceWasm's `Allocator` / `WasmStream` traits).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use magnetite_cli::cert_aarch64_v2::DEFAULT_AARCH64_BOOT_IMAGE_CONFIG;
use magnetite_cli::examples_v2::{fib_rec, gcd_plus_one, u64_mem_mix};
use magnetite_ir_v2::{
    encode_module_v2, eval_v2_module, mask_val, validate_v2_module, BinOpV2, BlockV2, CastOp, EvalErrorV2,
    EvalOutcomeV2, FunctionV2, InstrV2, IntTy, MemWidth, ModuleV2, TermV2,
    MINI_IR_V2_FEATURE_TRAP, MINI_IR_V2_VERSION,
};
use magnetite_runtime_tests::random_ir::{random_module, Limits, Rng};
use magnetite_v2_opt::compile_v2_aarch64_verified;
use magnetite_v2_validator::{
    build_aarch64_v2_boot_image, decode_a64_bytes, AArch64BootImageConfig, OptBlockRule,
};

// ============================================================================
// SpaceWasm Minimal Harness (only module with unsafe, required by SpaceWasm)
// ============================================================================

mod spacewasm_harness {
    use std::alloc::Layout;
    use std::cell::RefCell;
    use std::ptr::NonNull;

    use magnetite_ir_v2::{mask_val, IntTy};
    use magnetite_v2_validator::wasm_mem_pages;
    use spacewasm::{
        global_allocator, AllocError, Allocator, CodeBuilder, CompilerOptions,
        Engine as SpaceEngine, ExportDesc, InnerVec, Interpreter, InterpreterResult,
        InterpreterRunner, Module as SpaceModule, Ref as SpaceRef, TrapReason,
        ValType as SpaceValType, Value as SpaceValue, WasmMemoryAllocator, WasmRef, WasmStream,
    };

    #[derive(Clone, Copy)]
    enum AllocPhase {
        Unchecked,
        Locked,
    }

    thread_local! {
        static ALLOC_PHASE: RefCell<AllocPhase> = const { RefCell::new(AllocPhase::Unchecked) };
    }

    struct PhaseGuard(AllocPhase);
    impl Drop for PhaseGuard {
        fn drop(&mut self) {
            ALLOC_PHASE.with(|p| p.replace(self.0));
        }
    }

    fn enter_locked_execution() -> PhaseGuard {
        let prev = ALLOC_PHASE.with(|p| p.replace(AllocPhase::Locked));
        PhaseGuard(prev)
    }

    struct SpaceTestAllocator;

    unsafe impl Allocator for SpaceTestAllocator {
        unsafe fn alloc(&self, layout: Layout) -> Result<*mut u8, AllocError> {
            ALLOC_PHASE.with(|p| {
                if matches!(*p.borrow(), AllocPhase::Locked) {
                    panic!("SpaceWasm unexpectedly allocated heap memory during execution");
                }
            });
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                Err(AllocError::AllocationFailed)
            } else {
                Ok(ptr)
            }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            ALLOC_PHASE.with(|p| {
                if matches!(*p.borrow(), AllocPhase::Locked) {
                    panic!("SpaceWasm unexpectedly deallocated heap memory during execution");
                }
            });
            unsafe { std::alloc::dealloc(ptr, layout) }
        }
    }

    global_allocator!(SpaceTestAllocator, SpaceTestAllocator);

    struct SpaceMemAllocator;
    impl WasmMemoryAllocator for SpaceMemAllocator {
        fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
            unsafe { NonNull::new(std::alloc::alloc(layout)).ok_or(AllocError::AllocationFailed) }
        }

        fn reallocate(
            &self,
            ptr: NonNull<u8>,
            old_layout: Layout,
            layout: Layout,
        ) -> Result<NonNull<u8>, AllocError> {
            unsafe {
                NonNull::new(std::alloc::realloc(ptr.as_ptr(), old_layout, layout.size()))
                    .ok_or(AllocError::AllocationFailed)
            }
        }

        fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) }
        }
    }

    struct SliceStream {
        buf: Vec<u8>,
        consumed: bool,
    }

    impl SliceStream {
        fn new(bytes: &[u8]) -> Self {
            Self {
                buf: bytes.to_vec(),
                consumed: false,
            }
        }
    }

    impl WasmStream for SliceStream {
        fn read(&mut self) -> Result<Option<InnerVec<u8>>, u8> {
            if self.consumed {
                return Ok(None);
            }
            self.consumed = true;
            let inner = unsafe {
                InnerVec::from_raw_parts(self.buf.as_mut_ptr(), self.buf.len(), self.buf.len())
            };
            Ok(Some(inner))
        }

        fn return_(&mut self, _chunk: InnerVec<u8>) {}
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum WasmOutcome {
        Ok { value: u64, mem: Vec<u8> },
        Trapped { mem: Vec<u8> },
    }

    pub fn exec_spacewasm_v2(
        wasm_bytes: &[u8],
        param_types: &[IntTy],
        ret_ty: IntTy,
        mem_size: u32,
        args: &[u64],
        init_mem: &[u8],
    ) -> WasmOutcome {
        const MAX_CTRL: usize = 512;
        const MAX_STACK: usize = 1024;
        let mut engine = SpaceEngine::new(1024, 256, spacewasm::vec![]).expect("SpaceWasm Engine::new");
        let mut code_builder = CodeBuilder::new(CompilerOptions {
            allow_memory_grow: false,
            max_backpatch_iterations: None,
            max_code_pages: 64,
        })
        .expect("SpaceWasm CodeBuilder::new");
        let mut stream = SliceStream::new(wasm_bytes);
        let mem_alloc = spacewasm::Rc::new(SpaceMemAllocator)
            .expect("SpaceMemAllocator Rc")
            .into_wasm_memory_allocator();

        let module = SpaceModule::new::<MAX_CTRL, MAX_STACK>(
            "",
            &mut stream,
            &mut engine.store,
            &mut code_builder,
            mem_alloc,
        )
        .expect("SpaceWasm Module::new must decode and validate");
        if mem_size > 0 {
            let expected_pages = wasm_mem_pages(mem_size);
            match module.memory.as_ref().expect("memory 0") {
                spacewasm::MemoryKind::Owned(m) => {
                    assert_eq!(m.mem_type().initial_pages, expected_pages);
                    assert_eq!(m.mem_type().max_pages, Some(expected_pages));
                }
                other => panic!("unexpected memory kind: {other:?}"),
            }
        }
        let module_ref = engine.push_module(module).expect("push_module");
        if mem_size > 0 {
            engine
                .store
                .get_memory(module_ref)
                .store(0, init_mem)
                .expect("init memory");
        }
        let func_ref = {
            let loaded = &engine.store.modules()[module_ref.0 as usize];
            let export = loaded
                .exports
                .iter()
                .find(|e| e.name == "main")
                .expect("export main");
            let ExportDesc::Func(func_idx) = export.desc else {
                panic!("export main must be func");
            };
            let SpaceRef::Module(idx) = loaded.get_func_ref(func_idx).expect("func ref") else {
                panic!("expected module func ref");
            };
            WasmRef {
                module: module_ref,
                index: idx,
            }
        };
        let sw_args: Vec<SpaceValue> = param_types
            .iter()
            .zip(args.iter())
            .map(|(&ty, &v)| {
                let masked = mask_val(ty, v);
                if ty.is_64() {
                    SpaceValue::I64(masked as i64)
                } else {
                    SpaceValue::I32(masked as u32 as i32)
                }
            })
            .collect();

        let run_res = {
            let _locked = enter_locked_execution();
            engine.invoke(func_ref, &sw_args).expect("invoke");
            Interpreter.run(code_builder.pages(), &mut engine, 2_000_000)
        };
        let out_mem = if mem_size > 0 {
            engine
                .store
                .get_memory(module_ref)
                .load(0, mem_size as usize)
                .expect("read mem")
                .to_vec()
        } else {
            Vec::new()
        };
        match run_res {
            InterpreterResult::Finished => {
                let val = engine.result.expect("result");
                let value = if ret_ty.is_64() {
                    match val.to_value(SpaceValType::I64) {
                        SpaceValue::I64(i) => i as u64,
                        other => panic!("expected I64, got {other:?}"),
                    }
                } else {
                    match val.to_value(SpaceValType::I32) {
                        SpaceValue::I32(i) => i as u32 as u64,
                        other => panic!("expected I32, got {other:?}"),
                    }
                };
                WasmOutcome::Ok {
                    value,
                    mem: out_mem,
                }
            }
            InterpreterResult::Trap(TrapReason::Unreachable) => {
                WasmOutcome::Trapped { mem: out_mem }
            }
            other => panic!("unexpected SpaceWasm outcome: {other:?}"),
        }
    }
}

// ============================================================================
// Pure-Rust A64 Interpreter (#[forbid(unsafe_code)])
// ============================================================================

#[forbid(unsafe_code)]
mod a64_interp {
    use magnetite_v2_validator::{
        decode_a64_word, sext19, sext26, A64Instr, COND_EQ, COND_GE, COND_GT, COND_HI, COND_HS,
        COND_LE, COND_LO, COND_LS, COND_LT, COND_NE,
    };

    pub const B_DOT_WORD: u32 = 0x1400_0000;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum A64Outcome {
        Ok { value: u64, mem: Vec<u8> },
        Trapped { trap_pc: u64, mem: Vec<u8> },
    }

    #[derive(Clone, Copy)]
    struct Flags {
        n: bool,
        z: bool,
        c: bool,
        v: bool,
    }

    impl Flags {
        fn eval(self, cond: u8) -> bool {
            match cond & 0xF {
                COND_EQ => self.z,
                COND_NE => !self.z,
                COND_HS => self.c,
                COND_LO => !self.c,
                COND_HI => self.c && !self.z,
                COND_LS => !self.c || self.z,
                COND_GE => self.n == self.v,
                COND_LT => self.n != self.v,
                COND_GT => !self.z && (self.n == self.v),
                COND_LE => self.z || (self.n != self.v),
                0xE | 0xF => true,
                other => panic!("unsupported A64 condition code {other:#x}"),
            }
        }
    }

    struct MemRegion {
        base: u64,
        data: Vec<u8>,
        writable: bool,
    }

    struct Machine {
        regs: [u64; 31],
        sp: u64,
        pc: u64,
        flags: Flags,
        regions: Vec<MemRegion>,
    }

    impl Machine {
        fn get_zr(&self, r: u8) -> u64 {
            if r == 31 {
                0
            } else {
                self.regs[r as usize]
            }
        }

        fn set_zr(&mut self, r: u8, sf: bool, val: u64) {
            if r < 31 {
                self.regs[r as usize] = if sf { val } else { val as u32 as u64 };
            }
        }

        fn get_sp(&self, r: u8) -> u64 {
            if r == 31 {
                self.sp
            } else {
                self.regs[r as usize]
            }
        }

        fn set_sp(&mut self, r: u8, sf: bool, val: u64) {
            let v = if sf { val } else { val as u32 as u64 };
            if r == 31 {
                assert_eq!(v % 16, 0, "AAPCS64 violation: sp=0x{v:x} not 16-byte aligned");
                self.sp = v;
            } else {
                self.regs[r as usize] = v;
            }
        }

        fn read_bytes(&self, addr: u64, len: usize) -> Vec<u8> {
            for reg in &self.regions {
                if addr >= reg.base {
                    let off = (addr - reg.base) as usize;
                    if off.checked_add(len).is_some_and(|end| end <= reg.data.len()) {
                        return reg.data[off..off + len].to_vec();
                    }
                }
            }
            panic!("A64 interpreter out-of-bounds read at 0x{addr:016x} len={len}");
        }

        fn read_u32(&self, addr: u64) -> u32 {
            let b = self.read_bytes(addr, 4);
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        }

        fn read_u64(&self, addr: u64) -> u64 {
            let b = self.read_bytes(addr, 8);
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }

        fn write_bytes(&mut self, addr: u64, bytes: &[u8]) {
            for reg in &mut self.regions {
                if addr >= reg.base {
                    let off = (addr - reg.base) as usize;
                    if off
                        .checked_add(bytes.len())
                        .is_some_and(|end| end <= reg.data.len())
                    {
                        assert!(
                            reg.writable,
                            "A64 interpreter write to immutable region (e.g. .text) at 0x{addr:016x}"
                        );
                        reg.data[off..off + bytes.len()].copy_from_slice(bytes);
                        return;
                    }
                }
            }
            panic!(
                "A64 interpreter out-of-bounds write at 0x{addr:016x} len={}",
                bytes.len()
            );
        }

        fn step(&mut self) {
            assert_eq!(self.pc % 4, 0, "unaligned PC 0x{:016x}", self.pc);
            assert_eq!(
                self.sp % 16,
                0,
                "AAPCS64 violation: sp=0x{:016x} misaligned at pc=0x{:016x}",
                self.sp,
                self.pc
            );
            let w = self.read_u32(self.pc);
            let ins = decode_a64_word(w)
                .unwrap_or_else(|| panic!("invalid A64 word 0x{w:08x} at pc=0x{:016x}", self.pc));
            let mut next_pc = self.pc.wrapping_add(4);

            match ins {
                A64Instr::Movz { sf, rd, imm16, hw } => {
                    let v = (imm16 as u64) << ((hw as u32) * 16);
                    self.set_zr(rd, sf, v);
                }
                A64Instr::Movk { sf, rd, imm16, hw } => {
                    let shift = (hw as u32) * 16;
                    let mask = !(0xFFFFu64 << shift);
                    let cur = self.get_zr(rd);
                    let v = (cur & mask) | ((imm16 as u64) << shift);
                    self.set_zr(rd, sf, v);
                }
                A64Instr::OrrReg { sf, rd, rn, rm } => {
                    self.set_zr(rd, sf, self.get_zr(rn) | self.get_zr(rm));
                }
                A64Instr::AndReg { sf, rd, rn, rm } => {
                    self.set_zr(rd, sf, self.get_zr(rn) & self.get_zr(rm));
                }
                A64Instr::EorReg { sf, rd, rn, rm } => {
                    self.set_zr(rd, sf, self.get_zr(rn) ^ self.get_zr(rm));
                }
                A64Instr::AddReg { sf, rd, rn, rm } => {
                    self.set_zr(rd, sf, self.get_zr(rn).wrapping_add(self.get_zr(rm)));
                }
                A64Instr::SubReg { sf, rd, rn, rm } => {
                    self.set_zr(rd, sf, self.get_zr(rn).wrapping_sub(self.get_zr(rm)));
                }
                A64Instr::SubsReg { sf, rd, rn, rm } => {
                    let (a, b) = (self.get_zr(rn), self.get_zr(rm));
                    if sf {
                        let res = a.wrapping_sub(b);
                        self.flags = Flags {
                            n: (res >> 63) != 0,
                            z: res == 0,
                            c: a >= b,
                            v: (((a ^ b) & (a ^ res)) >> 63) != 0,
                        };
                        self.set_zr(rd, true, res);
                    } else {
                        let (a32, b32) = (a as u32, b as u32);
                        let res = a32.wrapping_sub(b32);
                        self.flags = Flags {
                            n: (res >> 31) != 0,
                            z: res == 0,
                            c: a32 >= b32,
                            v: (((a32 ^ b32) & (a32 ^ res)) >> 31) != 0,
                        };
                        self.set_zr(rd, false, res as u64);
                    }
                }
                A64Instr::AddExtUxtw { rd, rn, rm } => {
                    let lhs = self.get_sp(rn);
                    let rhs = (self.get_zr(rm) as u32) as u64;
                    self.set_sp(rd, true, lhs.wrapping_add(rhs));
                }
                A64Instr::AddImm { sf, rd, rn, imm12 } => {
                    self.set_sp(rd, sf, self.get_sp(rn).wrapping_add(imm12 as u64));
                }
                A64Instr::SubImm { sf, rd, rn, imm12 } => {
                    self.set_sp(rd, sf, self.get_sp(rn).wrapping_sub(imm12 as u64));
                }
                A64Instr::Lslv { sf, rd, rn, rm } => {
                    if sf {
                        let sh = (self.get_zr(rm) & 63) as u32;
                        self.set_zr(rd, true, self.get_zr(rn).wrapping_shl(sh));
                    } else {
                        let sh = (self.get_zr(rm) & 31) as u32;
                        self.set_zr(rd, false, (self.get_zr(rn) as u32).wrapping_shl(sh) as u64);
                    }
                }
                A64Instr::Lsrv { sf, rd, rn, rm } => {
                    if sf {
                        let sh = (self.get_zr(rm) & 63) as u32;
                        self.set_zr(rd, true, self.get_zr(rn).wrapping_shr(sh));
                    } else {
                        let sh = (self.get_zr(rm) & 31) as u32;
                        self.set_zr(rd, false, (self.get_zr(rn) as u32).wrapping_shr(sh) as u64);
                    }
                }
                A64Instr::Asrv { sf, rd, rn, rm } => {
                    if sf {
                        let sh = (self.get_zr(rm) & 63) as u32;
                        self.set_zr(rd, true, (self.get_zr(rn) as i64).wrapping_shr(sh) as u64);
                    } else {
                        let sh = (self.get_zr(rm) & 31) as u32;
                        self.set_zr(
                            rd,
                            false,
                            ((self.get_zr(rn) as u32 as i32).wrapping_shr(sh) as u32) as u64,
                        );
                    }
                }
                A64Instr::Csinc {
                    sf,
                    rd,
                    rn,
                    rm,
                    cond,
                } => {
                    let v = if self.flags.eval(cond) {
                        self.get_zr(rn)
                    } else {
                        self.get_zr(rm).wrapping_add(1)
                    };
                    self.set_zr(rd, sf, v);
                }
                A64Instr::Sbfm {
                    sf,
                    rd,
                    rn,
                    immr,
                    imms,
                } => {
                    assert_eq!(immr, 0, "only sxtb/sxth/sxtw supported");
                    let src = self.get_zr(rn);
                    let v = match (sf, imms) {
                        (_, 7) => ((src as u8 as i8) as i64) as u64,
                        (_, 15) => ((src as u16 as i16) as i64) as u64,
                        (true, 31) => ((src as u32 as i32) as i64) as u64,
                        _ => panic!("unsupported sbfm sf={sf} imms={imms}"),
                    };
                    self.set_zr(rd, sf, v);
                }
                A64Instr::Ldrb { rt, rn } => {
                    let b = self.read_bytes(self.get_sp(rn), 1)[0];
                    self.set_zr(rt, false, b as u64);
                }
                A64Instr::Ldrh { rt, rn } => {
                    let b = self.read_bytes(self.get_sp(rn), 2);
                    self.set_zr(rt, false, u16::from_le_bytes([b[0], b[1]]) as u64);
                }
                A64Instr::LdrW { rt, rn } => {
                    let v = self.read_u32(self.get_sp(rn));
                    self.set_zr(rt, false, v as u64);
                }
                A64Instr::LdrsbW { rt, rn } => {
                    let b = self.read_bytes(self.get_sp(rn), 1)[0] as i8;
                    self.set_zr(rt, false, (b as i32 as u32) as u64);
                }
                A64Instr::LdrshW { rt, rn } => {
                    let b = self.read_bytes(self.get_sp(rn), 2);
                    let h = i16::from_le_bytes([b[0], b[1]]);
                    self.set_zr(rt, false, (h as i32 as u32) as u64);
                }
                A64Instr::LdrsbX { rt, rn } => {
                    let b = self.read_bytes(self.get_sp(rn), 1)[0] as i8;
                    self.set_zr(rt, true, b as i64 as u64);
                }
                A64Instr::LdrshX { rt, rn } => {
                    let b = self.read_bytes(self.get_sp(rn), 2);
                    let h = i16::from_le_bytes([b[0], b[1]]);
                    self.set_zr(rt, true, h as i64 as u64);
                }
                A64Instr::LdrswX { rt, rn } => {
                    let v = self.read_u32(self.get_sp(rn)) as i32;
                    self.set_zr(rt, true, v as i64 as u64);
                }
                A64Instr::Strb { rt, rn } => {
                    let v = self.get_zr(rt) as u8;
                    self.write_bytes(self.get_sp(rn), &[v]);
                }
                A64Instr::Strh { rt, rn } => {
                    let v = (self.get_zr(rt) as u16).to_le_bytes();
                    self.write_bytes(self.get_sp(rn), &v);
                }
                A64Instr::StrW { rt, rn } => {
                    let v = (self.get_zr(rt) as u32).to_le_bytes();
                    self.write_bytes(self.get_sp(rn), &v);
                }
                A64Instr::LdrXImm { rt, rn, imm12 } => {
                    let addr = self.get_sp(rn).wrapping_add((imm12 as u64) * 8);
                    let v = self.read_u64(addr);
                    self.set_zr(rt, true, v);
                }
                A64Instr::StrXImm { rt, rn, imm12 } => {
                    let addr = self.get_sp(rn).wrapping_add((imm12 as u64) * 8);
                    let v = self.get_zr(rt).to_le_bytes();
                    self.write_bytes(addr, &v);
                }
                A64Instr::B { imm26 } => {
                    next_pc = self.pc.wrapping_add(sext26(imm26).wrapping_mul(4));
                }
                A64Instr::Bl { imm26 } => {
                    self.regs[30] = self.pc.wrapping_add(4);
                    next_pc = self.pc.wrapping_add(sext26(imm26).wrapping_mul(4));
                }
                A64Instr::Cbz { sf, rt, imm19 } => {
                    let v = if sf {
                        self.get_zr(rt)
                    } else {
                        self.get_zr(rt) as u32 as u64
                    };
                    if v == 0 {
                        next_pc = self.pc.wrapping_add(sext19(imm19).wrapping_mul(4));
                    }
                }
                A64Instr::Cbnz { sf, rt, imm19 } => {
                    let v = if sf {
                        self.get_zr(rt)
                    } else {
                        self.get_zr(rt) as u32 as u64
                    };
                    if v != 0 {
                        next_pc = self.pc.wrapping_add(sext19(imm19).wrapping_mul(4));
                    }
                }
                A64Instr::Ret => {
                    next_pc = self.regs[30];
                }
            }
            self.pc = next_pc;
        }
    }

    pub fn callee_sentinel(r: u8) -> u64 {
        0xCAFE_BABE_1900_0000u64 ^ ((r as u64) * 0x0101_0101_0101_0101u64)
    }

    pub fn run_text(
        code_bytes: &[u8],
        entry_idx: u32,
        mem_size: u32,
        args: &[u64],
        init_mem: &[u8],
        ret_mask: u64,
    ) -> A64Outcome {
        const CODE_BASE: u64 = 0x4000_0000;
        const RET_PC: u64 = 0x4000_F000;
        const STACK_LO: u64 = 0x4001_0000;
        const STACK_SIZE: usize = 0x1_0000;
        const STACK_TOP: u64 = STACK_LO + STACK_SIZE as u64;
        const MEM_BASE: u64 = 0x4003_0000;

        let mut regions = vec![
            MemRegion {
                base: CODE_BASE,
                data: code_bytes.to_vec(),
                writable: false,
            },
            MemRegion {
                base: STACK_LO,
                data: vec![0xAAu8; STACK_SIZE],
                writable: true,
            },
        ];
        if mem_size > 0 {
            let mut m = vec![0u8; mem_size as usize];
            m[..init_mem.len()].copy_from_slice(init_mem);
            regions.push(MemRegion {
                base: MEM_BASE,
                data: m,
                writable: true,
            });
        }

        let mut mach = Machine {
            regs: [0u64; 31],
            sp: STACK_TOP,
            pc: CODE_BASE + (entry_idx as u64) * 4,
            flags: Flags {
                n: false,
                z: false,
                c: false,
                v: false,
            },
            regions,
        };
        // Populate x18 (platform register) and callee-saved x19..=x29 with distinct sentinels.
        for r in 18u8..=29 {
            mach.regs[r as usize] = callee_sentinel(r);
        }
        mach.regs[30] = RET_PC;
        let mut arg_reg = 0usize;
        if mem_size > 0 {
            mach.regs[0] = MEM_BASE;
            arg_reg = 1;
        }
        for &a in args {
            mach.regs[arg_reg] = a;
            arg_reg += 1;
        }

        let mut steps = 0usize;
        while mach.pc != RET_PC {
            assert!(steps < 500_000, "pure-Rust A64 interpreter step limit exceeded");
            if mach.read_u32(mach.pc) == B_DOT_WORD {
                let mem = if mem_size > 0 {
                    mach.regions[2].data.clone()
                } else {
                    Vec::new()
                };
                return A64Outcome::Trapped {
                    trap_pc: mach.pc,
                    mem,
                };
            }
            mach.step();
            steps += 1;
        }

        assert_eq!(mach.sp, STACK_TOP, "sp not restored on return");
        for r in 18u8..=29 {
            assert_eq!(
                mach.regs[r as usize],
                callee_sentinel(r),
                "register x{r} clobbered by callee"
            );
        }
        assert_eq!(mach.regs[30], RET_PC, "x30 (lr) clobbered by callee");
        let mem = if mem_size > 0 {
            mach.regions[2].data.clone()
        } else {
            Vec::new()
        };
        A64Outcome::Ok {
            value: mach.regs[0] & ret_mask,
            mem,
        }
    }

    pub fn run_boot(
        image_bytes: &[u8],
        cfg_image_base: u64,
        cfg_stack_top: u64,
        cfg_stack_budget: u64,
        cfg_args_base: u64,
        cfg_mem_base: u64,
        halt_pc: u64,
        mem_size: u32,
        args: &[u64],
        init_mem: &[u8],
        ret_mask: u64,
    ) -> A64Outcome {
        let mut arg_bytes = Vec::with_capacity(args.len() * 8);
        for &a in args {
            arg_bytes.extend_from_slice(&a.to_le_bytes());
        }
        let mut regions = vec![
            MemRegion {
                base: cfg_image_base,
                data: image_bytes.to_vec(),
                writable: false,
            },
            MemRegion {
                base: cfg_stack_top - cfg_stack_budget,
                data: vec![0x5Au8; cfg_stack_budget as usize],
                writable: true,
            },
        ];
        if !arg_bytes.is_empty() {
            regions.push(MemRegion {
                base: cfg_args_base,
                data: arg_bytes,
                writable: false,
            });
        }
        let mem_region_idx = if mem_size > 0 {
            let mut m = vec![0u8; mem_size as usize];
            m[..init_mem.len()].copy_from_slice(init_mem);
            let idx = regions.len();
            regions.push(MemRegion {
                base: cfg_mem_base,
                data: m,
                writable: true,
            });
            Some(idx)
        } else {
            None
        };

        // Start from dirty arbitrary reset register values (proving stub independence from reset state).
        let mut dirty_regs = [0u64; 31];
        for (i, slot) in dirty_regs.iter_mut().enumerate() {
            *slot = 0xDEAD_BEEF_0000_0000u64 ^ ((i as u64 + 1).wrapping_mul(0x1111_2222_3333_4444u64));
        }
        let mut mach = Machine {
            regs: dirty_regs,
            sp: 0x0000_DEAD_BEEF_0000u64, // intentionally valid-aligned junk before stub sets sp
            pc: cfg_image_base,
            flags: Flags {
                n: true,
                z: true,
                c: false,
                v: true,
            },
            regions,
        };
        // Temporarily allow misaligned reset sp before stub executes `add sp, x9, #0`.
        mach.sp = 0xDEAD_BEEF_0000_0007u64;
        // Step through startup stub until `sp` is set (first 5 instructions).
        for _ in 0..5 {
            let w = mach.read_u32(mach.pc);
            let ins = decode_a64_word(w).expect("valid boot stub instr");
            match ins {
                A64Instr::Movz { sf, rd, imm16, hw } => {
                    mach.set_zr(rd, sf, (imm16 as u64) << ((hw as u32) * 16));
                    mach.pc += 4;
                }
                A64Instr::Movk { sf, rd, imm16, hw } => {
                    let sh = (hw as u32) * 16;
                    let cur = mach.get_zr(rd);
                    mach.set_zr(rd, sf, (cur & !(0xFFFFu64 << sh)) | ((imm16 as u64) << sh));
                    mach.pc += 4;
                }
                A64Instr::AddImm { sf, rd, rn, imm12 } => {
                    mach.set_sp(rd, sf, mach.get_sp(rn).wrapping_add(imm12 as u64));
                    mach.pc += 4;
                }
                other => panic!("unexpected boot stub prologue instr: {other:?}"),
            }
        }
        assert_eq!(mach.sp, cfg_stack_top, "boot stub must initialize sp = stack_top");

        let mut steps = 0usize;
        while mach.pc != halt_pc {
            assert!(steps < 500_000, "pure-Rust A64 boot interpreter step limit exceeded");
            if mach.read_u32(mach.pc) == B_DOT_WORD {
                let mem = mem_region_idx
                    .map(|idx| mach.regions[idx].data.clone())
                    .unwrap_or_default();
                return A64Outcome::Trapped {
                    trap_pc: mach.pc,
                    mem,
                };
            }
            mach.step();
            steps += 1;
        }
        assert_eq!(mach.sp, cfg_stack_top, "boot image did not restore sp");
        assert_eq!(mach.regs[30], halt_pc, "boot image did not reach halt_pc via x30");
        for r in 18u8..=29 {
            assert_eq!(
                mach.regs[r as usize],
                dirty_regs[r as usize],
                "boot image clobbered x{r}"
            );
        }
        let mem = mem_region_idx
            .map(|idx| mach.regions[idx].data.clone())
            .unwrap_or_default();
        A64Outcome::Ok {
            value: mach.regs[0] & ret_mask,
            mem,
        }
    }
}

// ============================================================================
// Unicorn AArch64 Runner (#[forbid(unsafe_code)])
// ============================================================================

#[forbid(unsafe_code)]
mod unicorn_runner {
    use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
    use unicorn_engine::{RegisterARM64, Unicorn};

    use crate::a64_interp::{callee_sentinel, A64Outcome, B_DOT_WORD};

    fn page_up(n: u64) -> u64 {
        ((n + 0xFFF) & !0xFFF).max(0x1000)
    }

    fn x_reg(r: u8) -> RegisterARM64 {
        match r {
            0 => RegisterARM64::X0,
            1 => RegisterARM64::X1,
            2 => RegisterARM64::X2,
            3 => RegisterARM64::X3,
            4 => RegisterARM64::X4,
            5 => RegisterARM64::X5,
            6 => RegisterARM64::X6,
            7 => RegisterARM64::X7,
            8 => RegisterARM64::X8,
            9 => RegisterARM64::X9,
            10 => RegisterARM64::X10,
            11 => RegisterARM64::X11,
            12 => RegisterARM64::X12,
            13 => RegisterARM64::X13,
            14 => RegisterARM64::X14,
            15 => RegisterARM64::X15,
            16 => RegisterARM64::X16,
            17 => RegisterARM64::X17,
            18 => RegisterARM64::X18,
            19 => RegisterARM64::X19,
            20 => RegisterARM64::X20,
            21 => RegisterARM64::X21,
            22 => RegisterARM64::X22,
            23 => RegisterARM64::X23,
            24 => RegisterARM64::X24,
            25 => RegisterARM64::X25,
            26 => RegisterARM64::X26,
            27 => RegisterARM64::X27,
            28 => RegisterARM64::X28,
            29 => RegisterARM64::X29,
            30 => RegisterARM64::X30,
            _ => panic!("invalid GPR index {r}"),
        }
    }

    pub fn run_text(
        code_bytes: &[u8],
        entry_idx: u32,
        mem_size: u32,
        args: &[u64],
        init_mem: &[u8],
        ret_mask: u64,
    ) -> A64Outcome {
        const CODE_BASE: u64 = 0x4000_0000;
        const RET_PC: u64 = 0x4000_F000;
        const STACK_LO: u64 = 0x4001_0000;
        const STACK_SIZE: u64 = 0x1_0000;
        const STACK_TOP: u64 = STACK_LO + STACK_SIZE;
        const MEM_BASE: u64 = 0x4003_0000;

        let code_map = page_up(code_bytes.len() as u64).max(0x1_0000);
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, None::<u64>)
            .expect("Unicorn ARM64 init");

        // Strictly non-writable executable code region!
        uc.mem_map(CODE_BASE, code_map, Prot::READ | Prot::EXEC)
            .expect("map .text RX");
        uc.mem_write(CODE_BASE, code_bytes).expect("write .text");
        // Strictly non-executable RW stack region!
        uc.mem_map(STACK_LO, STACK_SIZE, Prot::READ | Prot::WRITE)
            .expect("map stack RW");
        if mem_size > 0 {
            uc.mem_map(MEM_BASE, page_up(mem_size as u64), Prot::READ | Prot::WRITE)
                .expect("map linear mem RW");
            uc.mem_write(MEM_BASE, init_mem).expect("write init_mem");
        }

        uc.reg_write(RegisterARM64::SP, STACK_TOP).unwrap();
        for r in 18u8..=29 {
            uc.reg_write(x_reg(r), callee_sentinel(r)).unwrap();
        }
        uc.reg_write(RegisterARM64::X30, RET_PC).unwrap();
        let mut arg_reg = 0u8;
        if mem_size > 0 {
            uc.reg_write(RegisterARM64::X0, MEM_BASE).unwrap();
            arg_reg = 1;
        }
        for &a in args {
            uc.reg_write(x_reg(arg_reg), a).unwrap();
            arg_reg += 1;
        }

        uc.add_code_hook(CODE_BASE, CODE_BASE + code_bytes.len() as u64, |u, addr, _sz| {
            let mut buf = [0u8; 4];
            if u.mem_read(addr, &mut buf).is_ok() && u32::from_le_bytes(buf) == B_DOT_WORD {
                *u.get_data_mut() = Some(addr);
                let _ = u.emu_stop();
            }
        })
        .expect("add trap hook");

        let start_pc = CODE_BASE + (entry_idx as u64) * 4;
        uc.emu_start(start_pc, RET_PC, 0, 500_000)
            .expect("Unicorn emu_start");

        let mem = if mem_size > 0 {
            uc.mem_read_as_vec(MEM_BASE, mem_size as usize)
                .expect("read lin mem")
        } else {
            Vec::new()
        };
        if let Some(trap_pc) = *uc.get_data() {
            return A64Outcome::Trapped { trap_pc, mem };
        }
        assert_eq!(uc.reg_read(RegisterARM64::PC).unwrap(), RET_PC);
        assert_eq!(uc.reg_read(RegisterARM64::SP).unwrap(), STACK_TOP);
        for r in 18u8..=29 {
            assert_eq!(
                uc.reg_read(x_reg(r)).unwrap(),
                callee_sentinel(r),
                "Unicorn: x{r} clobbered"
            );
        }
        assert_eq!(uc.reg_read(RegisterARM64::X30).unwrap(), RET_PC);
        A64Outcome::Ok {
            value: uc.reg_read(RegisterARM64::X0).unwrap() & ret_mask,
            mem,
        }
    }

    pub fn run_boot(
        image_bytes: &[u8],
        cfg_image_base: u64,
        cfg_stack_top: u64,
        cfg_stack_budget: u64,
        cfg_args_base: u64,
        cfg_mem_base: u64,
        halt_pc: u64,
        mem_size: u32,
        args: &[u64],
        init_mem: &[u8],
        ret_mask: u64,
    ) -> A64Outcome {
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, None::<u64>)
            .expect("Unicorn ARM64 init");

        uc.mem_map(cfg_image_base, page_up(image_bytes.len() as u64), Prot::READ | Prot::EXEC)
            .expect("map boot image RX");
        uc.mem_write(cfg_image_base, image_bytes)
            .expect("write boot image");
        uc.mem_map(
            cfg_stack_top - cfg_stack_budget,
            page_up(cfg_stack_budget),
            Prot::READ | Prot::WRITE,
        )
        .expect("map stack RW");
        if !args.is_empty() {
            let mut arg_bytes = Vec::with_capacity(args.len() * 8);
            for &a in args {
                arg_bytes.extend_from_slice(&a.to_le_bytes());
            }
            uc.mem_map(cfg_args_base, page_up(arg_bytes.len() as u64), Prot::READ)
                .expect("map args RO");
            uc.mem_write(cfg_args_base, &arg_bytes).expect("write args");
        }
        if mem_size > 0 {
            uc.mem_map(cfg_mem_base, page_up(mem_size as u64), Prot::READ | Prot::WRITE)
                .expect("map mem RW");
            uc.mem_write(cfg_mem_base, init_mem).expect("write mem");
        }

        // Arbitrary dirty reset register state before jumping to image_base.
        let mut dirty_regs = [0u64; 31];
        for (i, slot) in dirty_regs.iter_mut().enumerate() {
            *slot = 0xDEAD_BEEF_0000_0000u64 ^ ((i as u64 + 1).wrapping_mul(0x1111_2222_3333_4444u64));
            uc.reg_write(x_reg(i as u8), *slot).unwrap();
        }
        uc.reg_write(RegisterARM64::SP, 0xDEAD_BEEF_0000_0007u64)
            .unwrap();

        uc.add_code_hook(
            cfg_image_base,
            cfg_image_base + image_bytes.len() as u64,
            |u, addr, _sz| {
                let mut buf = [0u8; 4];
                if u.mem_read(addr, &mut buf).is_ok() && u32::from_le_bytes(buf) == B_DOT_WORD {
                    *u.get_data_mut() = Some(addr);
                    let _ = u.emu_stop();
                }
            },
        )
        .expect("add boot halt/trap hook");

        uc.emu_start(cfg_image_base, cfg_image_base + image_bytes.len() as u64, 0, 500_000)
            .expect("Unicorn boot emu_start");

        let stop_pc = uc.get_data().expect("Unicorn must stop on b . (halt or trap)");
        let mem = if mem_size > 0 {
            uc.mem_read_as_vec(cfg_mem_base, mem_size as usize)
                .expect("read lin mem")
        } else {
            Vec::new()
        };
        if stop_pc != halt_pc {
            return A64Outcome::Trapped {
                trap_pc: stop_pc,
                mem,
            };
        }
        assert_eq!(uc.reg_read(RegisterARM64::SP).unwrap(), cfg_stack_top);
        assert_eq!(uc.reg_read(RegisterARM64::X30).unwrap(), halt_pc);
        for r in 18u8..=29 {
            assert_eq!(
                uc.reg_read(x_reg(r)).unwrap(),
                dirty_regs[r as usize],
                "Unicorn boot: x{r} clobbered"
            );
        }
        A64Outcome::Ok {
            value: uc.reg_read(RegisterARM64::X0).unwrap() & ret_mask,
            mem,
        }
    }
}

// ============================================================================
// Common Helpers (#[forbid(unsafe_code)])
// ============================================================================

#[forbid(unsafe_code)]
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[forbid(unsafe_code)]
fn disarm64_check_bytes(label: &str, bytes: &[u8]) {
    assert!(
        !bytes.is_empty() && bytes.len() % 4 == 0,
        "{label}: code length {} must be positive multiple of 4",
        bytes.len()
    );
    let our_instrs = decode_a64_bytes(bytes)
        .unwrap_or_else(|| panic!("{label}: decode_a64_bytes rejected bytes"));
    assert_eq!(our_instrs.len(), bytes.len() / 4);
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let decoded = disarm64::decoder::decode(word);
        assert!(
            decoded.is_some(),
            "{label}: disarm64 failed to decode word[{i}]=0x{word:08x} (our={:?})",
            our_instrs[i]
        );
    }
}

#[forbid(unsafe_code)]
fn entry_sig(m: &ModuleV2) -> (Vec<IntTy>, IntTy) {
    let f = &m.functions[m.entry_func as usize];
    let pt = f.blocks[0].params.iter().map(|&v| f.value_types[v as usize]).collect();
    (pt, f.ret_ty)
}

#[forbid(unsafe_code)]
fn ret_mask(ty: IntTy) -> u64 {
    mask_val(ty, u64::MAX)
}

#[forbid(unsafe_code)]
fn assert_aarch64_matches_ref(label: &str, m: &ModuleV2, args: &[u64], init_mem: &[u8]) {
    let art = compile_v2_aarch64_verified(m)
        .unwrap_or_else(|e| panic!("{label}: compile_v2_aarch64_verified failed: {e:?}"));
    disarm64_check_bytes(label, &art.code_bytes);

    let (_, ret_ty) = entry_sig(m);
    let mask = ret_mask(ret_ty);
    let entry_idx = art.plan.funcs[m.entry_func as usize].entry_idx;

    let ref_res = eval_v2_module(m, m.entry_func, args, init_mem, 200_000);
    let interp = a64_interp::run_text(&art.code_bytes, entry_idx, m.mem_size, args, init_mem, mask);
    let unicorn = unicorn_runner::run_text(&art.code_bytes, entry_idx, m.mem_size, args, init_mem, mask);

    match ref_res {
        Ok(EvalOutcomeV2 { value, mem }) => {
            let expected = a64_interp::A64Outcome::Ok {
                value: mask_val(ret_ty, value),
                mem,
            };
            assert_eq!(interp, expected, "{label}({args:?}): pure-Rust A64 vs ref mismatch");
            assert_eq!(unicorn, expected, "{label}({args:?}): Unicorn vs ref mismatch");
        }
        Err(EvalErrorV2::Trapped) => {
            let (t1, m1) = match interp {
                a64_interp::A64Outcome::Trapped { trap_pc, mem } => (trap_pc, mem),
                other => panic!("{label}({args:?}): pure-Rust A64 expected trap, got {other:?}"),
            };
            let (t2, m2) = match unicorn {
                a64_interp::A64Outcome::Trapped { trap_pc, mem } => (trap_pc, mem),
                other => panic!("{label}({args:?}): Unicorn expected trap, got {other:?}"),
            };
            assert_eq!(t1, t2, "{label}({args:?}): trap PC mismatch");
            assert_eq!(m1, m2, "{label}({args:?}): pre-trap memory mismatch");
        }
        Err(other) => panic!("{label}({args:?}): unexpected ref error {other:?}"),
    }
}

#[forbid(unsafe_code)]
fn assert_boot_matches_ref(
    label: &str,
    m: &ModuleV2,
    cfg: AArch64BootImageConfig,
    args: &[u64],
    init_mem: &[u8],
) {
    let art = compile_v2_aarch64_verified(m)
        .unwrap_or_else(|e| panic!("{label}: compile_v2_aarch64_verified failed: {e:?}"));
    let boot = build_aarch64_v2_boot_image(
        m,
        &art.opt_module,
        &art.opt_cert,
        &art.plan,
        &art.code_bytes,
        cfg,
    )
    .unwrap_or_else(|| panic!("{label}: build_aarch64_v2_boot_image rejected"));
    disarm64_check_bytes(&format!("{label}.boot"), &boot.image_bytes);

    let halt_pc = cfg.image_base + boot.halt_offset as u64;
    let (_, ret_ty) = entry_sig(m);
    let mask = ret_mask(ret_ty);
    let ref_res = eval_v2_module(m, m.entry_func, args, init_mem, 200_000);
    let interp = a64_interp::run_boot(
        &boot.image_bytes,
        cfg.image_base,
        cfg.stack_top,
        cfg.stack_budget,
        cfg.args_base,
        cfg.mem_base,
        halt_pc,
        m.mem_size,
        args,
        init_mem,
        mask,
    );
    let unicorn = unicorn_runner::run_boot(
        &boot.image_bytes,
        cfg.image_base,
        cfg.stack_top,
        cfg.stack_budget,
        cfg.args_base,
        cfg.mem_base,
        halt_pc,
        m.mem_size,
        args,
        init_mem,
        mask,
    );
    match ref_res {
        Ok(EvalOutcomeV2 { value, mem }) => {
            let expected = a64_interp::A64Outcome::Ok {
                value: mask_val(ret_ty, value),
                mem,
            };
            assert_eq!(interp, expected, "{label} boot({args:?}): pure-Rust A64 vs ref");
            assert_eq!(unicorn, expected, "{label} boot({args:?}): Unicorn vs ref");
        }
        Err(EvalErrorV2::Trapped) => {
            let (t1, m1) = match interp {
                a64_interp::A64Outcome::Trapped { trap_pc, mem } => (trap_pc, mem),
                other => panic!("{label} boot({args:?}): pure-Rust A64 expected trap, got {other:?}"),
            };
            let (t2, m2) = match unicorn {
                a64_interp::A64Outcome::Trapped { trap_pc, mem } => (trap_pc, mem),
                other => panic!("{label} boot({args:?}): Unicorn expected trap, got {other:?}"),
            };
            assert_eq!(t1, t2, "{label} boot({args:?}): trap PC mismatch");
            assert_ne!(t1, halt_pc, "{label} boot({args:?}): trap PC must not equal halt_pc");
            assert!(
                t1 >= cfg.image_base + boot.stub_bytes_len as u64
                    && t1 + 4 <= cfg.image_base + boot.image_bytes.len() as u64,
                "{label} boot({args:?}): trap PC 0x{t1:x} outside .text"
            );
            assert_eq!(m1, m2, "{label} boot({args:?}): pre-trap memory mismatch");
        }
        Err(other) => panic!("{label} boot({args:?}): unexpected ref error {other:?}"),
    }
}

static CLI_RUN_LOCK: Mutex<()> = Mutex::new(());

#[forbid(unsafe_code)]
fn run_magnetite_cli(args: &[&str]) -> std::process::ExitStatus {
    let _guard = CLI_RUN_LOCK.lock().unwrap();
    Command::new("cargo")
        .current_dir(repo_root())
        .args(["run", "--quiet", "-p", "magnetite-cli", "--"])
        .args(args)
        .status()
        .expect("invoke magnetite-cli")
}

// ============================================================================
// 1. Committed Artifacts Reproduction, disarm64, and Reset-to-Halt Boot
// ============================================================================

#[test]
#[forbid(unsafe_code)]
fn committed_aarch64_v2_artifacts_reproduce_decode_and_execute() {
    let root = repo_root();
    let committed_gcd_bin = std::fs::read(root.join("artifacts/gcd_plus_one.aarch64.v2.bin"))
        .expect("committed gcd_plus_one.aarch64.v2.bin");
    let committed_gcd_boot = std::fs::read(root.join("artifacts/gcd_plus_one.aarch64.v2.boot.bin"))
        .expect("committed gcd_plus_one.aarch64.v2.boot.bin");
    let committed_mem_bin = std::fs::read(root.join("artifacts/u64_mem_mix.aarch64.v2.bin"))
        .expect("committed u64_mem_mix.aarch64.v2.bin");

    let gcd = gcd_plus_one();
    let gcd_art = compile_v2_aarch64_verified(&gcd).expect("compile gcd_plus_one");
    assert_eq!(committed_gcd_bin, gcd_art.code_bytes, "gcd_plus_one .bin drift");

    let gcd_boot = build_aarch64_v2_boot_image(
        &gcd,
        &gcd_art.opt_module,
        &gcd_art.opt_cert,
        &gcd_art.plan,
        &gcd_art.code_bytes,
        DEFAULT_AARCH64_BOOT_IMAGE_CONFIG,
    )
    .expect("build gcd_plus_one boot image");
    assert_eq!(committed_gcd_boot, gcd_boot.image_bytes, "gcd_plus_one .boot.bin drift");

    let mem_mod = u64_mem_mix();
    let mem_art = compile_v2_aarch64_verified(&mem_mod).expect("compile u64_mem_mix");
    assert_eq!(committed_mem_bin, mem_art.code_bytes, "u64_mem_mix .bin drift");

    disarm64_check_bytes("gcd_plus_one.bin", &committed_gcd_bin);
    disarm64_check_bytes("gcd_plus_one.boot.bin", &committed_gcd_boot);
    disarm64_check_bytes("u64_mem_mix.bin", &committed_mem_bin);

    for &(a, b) in &[(48u64, 18), (1071, 462), (0, 0), (17, 0), (29, 29), (1000, 35), (999, 37)] {
        assert_aarch64_matches_ref("gcd_plus_one", &gcd, &[a, b], &[]);
        assert_boot_matches_ref("gcd_plus_one", &gcd, DEFAULT_AARCH64_BOOT_IMAGE_CONFIG, &[a, b], &[]);
    }

    let mut init_mem = vec![0u8; mem_mod.mem_size as usize];
    for (i, byte) in init_mem.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(13).wrapping_add(7);
    }
    for &addr in &[0u64, 8, 16, 24] {
        assert_aarch64_matches_ref(
            "u64_mem_mix",
            &mem_mod,
            &[addr, 0x0123_4567_89AB_CDEF],
            &init_mem,
        );
    }
}

// ============================================================================
// 2. Recursive Multi-Call (`fib_rec`) & CFG Showcase (dead block, trampolines, CSE)
// ============================================================================

#[forbid(unsafe_code)]
fn cfg_showcase_module() -> ModuleV2 {
    let f = FunctionV2 {
        name: b"cfg_showcase".to_vec(),
        value_types: vec![
            IntTy::U32, // 0: a
            IntTy::U32, // 1: b
            IntTy::U32, // 2: t0 = a + b
            IntTy::U32, // 3: t1 = a + b (CSE dup)
            IntTy::U32, // 4: t2 = t0 ^ t1 (= 0)
            IntTy::U32, // 5: c = 1
            IntTy::U32, // 6: tramp1 p
            IntTy::U32, // 7: tramp2 p
            IntTy::U32, // 8: dead p
            IntTy::U32, // 9: dead res
            IntTy::U32, // 10: done p
            IntTy::U32, // 11: done res
        ],
        param_count: 2,
        ret_ty: IntTy::U32,
        blocks: vec![
            // 0: entry with CSE + const branch
            BlockV2 {
                params: vec![0, 1],
                instrs: vec![
                    InstrV2::Binary { dst: 2, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 0, rhs: 1 },
                    InstrV2::Binary { dst: 3, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 0, rhs: 1 },
                    InstrV2::Binary { dst: 4, op: BinOpV2::Xor, op_ty: IntTy::U32, lhs: 2, rhs: 3 },
                    InstrV2::Const { dst: 5, ty: IntTy::U32, val: 1 },
                ],
                term: TermV2::BrIf {
                    cond: 5,
                    then_target: 1,
                    then_args: vec![2],
                    else_target: 3,
                    else_args: vec![4],
                },
            },
            // 1: trampoline -> 2
            BlockV2 {
                params: vec![6],
                instrs: vec![],
                term: TermV2::Jump { target: 2, args: vec![6] },
            },
            // 2: trampoline -> 4
            BlockV2 {
                params: vec![7],
                instrs: vec![],
                term: TermV2::Jump { target: 4, args: vec![7] },
            },
            // 3: dead block
            BlockV2 {
                params: vec![8],
                instrs: vec![InstrV2::Binary { dst: 9, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 8, rhs: 8 }],
                term: TermV2::Return { val: 9 },
            },
            // 4: done
            BlockV2 {
                params: vec![10],
                instrs: vec![InstrV2::Binary { dst: 11, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 10, rhs: 10 }],
                term: TermV2::Return { val: 11 },
            },
        ],
    };
    ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags: 0,
        mem_size: 0,
        entry_func: 0,
        functions: vec![f],
    }
}

#[test]
#[forbid(unsafe_code)]
fn fib_rec_and_cfg_showcase_dual_engine() {
    let fib = fib_rec();
    for n in 0u64..=12 {
        assert_aarch64_matches_ref("fib_rec", &fib, &[n], &[]);
    }

    let cfg = cfg_showcase_module();
    let art = compile_v2_aarch64_verified(&cfg).expect("compile cfg_showcase");
    assert!(
        art.opt_cert.funcs[0].blocks.iter().any(|r| matches!(r, OptBlockRule::Dead)),
        "expected Gate 1 to eliminate dead block"
    );
    assert!(
        art.opt_cert.funcs[0]
            .blocks
            .iter()
            .any(|r| matches!(r, OptBlockRule::FoldedTrampoline)),
        "expected Gate 1 to fold trampolines"
    );
    for &(a, b) in &[(0u64, 0), (1, 2), (100, 200), (0xFFFF_FFFF, 7)] {
        assert_aarch64_matches_ref("cfg_showcase", &cfg, &[a, b], &[]);
    }
}

// ============================================================================
// 3. All 18 BinOpV2 x 8 IntTy, All 4 CastOp, Narrow Shifts, All 4 MemWidth
// ============================================================================

#[test]
#[forbid(unsafe_code)]
fn all_18_binops_x_8_widths_and_all_casts_and_mem_widths() {
    let ops = [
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
    let tys = [
        IntTy::U8,
        IntTy::I8,
        IntTy::U16,
        IntTy::I16,
        IntTy::U32,
        IntTy::I32,
        IntTy::U64,
        IntTy::I64,
    ];
    for &ty in &tys {
        for &op in &ops {
            let is_cmp = matches!(
                op,
                BinOpV2::Eq
                    | BinOpV2::Ne
                    | BinOpV2::LtU
                    | BinOpV2::LeU
                    | BinOpV2::GtU
                    | BinOpV2::GeU
                    | BinOpV2::LtS
                    | BinOpV2::LeS
                    | BinOpV2::GtS
                    | BinOpV2::GeS
            );
            let dst_ty = if is_cmp { IntTy::U32 } else { ty };
            let m = ModuleV2 {
                version: MINI_IR_V2_VERSION,
                feature_flags: 0,
                mem_size: 0,
                entry_func: 0,
                functions: vec![FunctionV2 {
                    name: b"binop".to_vec(),
                    value_types: vec![ty, ty, dst_ty],
                    param_count: 2,
                    ret_ty: dst_ty,
                    blocks: vec![BlockV2 {
                        params: vec![0, 1],
                        instrs: vec![InstrV2::Binary {
                            dst: 2,
                            op,
                            op_ty: ty,
                            lhs: 0,
                            rhs: 1,
                        }],
                        term: TermV2::Return { val: 2 },
                    }],
                }],
            };
            let pairs = [
                (0u64, 0u64),
                (1, 0),
                (0, 1),
                (0x80, 0x7F),
                (0x8000, 0x7FFF),
                (0x8000_0000, 0x7FFF_FFFF),
                (0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF),
                (0xFF, 8),   // tests narrow shift masking (& 7)
                (0xF5, 19),  // tests narrow shift masking (& 7 / & 15)
                (0xFFFF_FFFF_FFFF_FFFF, 63),
                (0x1234_5678_9ABC_DEF0, 33),
            ];
            for &(a, b) in &pairs {
                assert_aarch64_matches_ref(
                    &format!("binop_{op:?}_{ty:?}"),
                    &m,
                    &[mask_val(ty, a), mask_val(ty, b)],
                    &[],
                );
            }
        }
    }

    let casts = [CastOp::ZExt, CastOp::SExt, CastOp::Trunc, CastOp::Bitcast];
    for &src_ty in &tys {
        for &dst_ty in &tys {
            for &op in &casts {
                let valid = match op {
                    CastOp::ZExt | CastOp::SExt => src_ty.bit_width() < dst_ty.bit_width(),
                    CastOp::Trunc => src_ty.bit_width() > dst_ty.bit_width(),
                    CastOp::Bitcast => src_ty.bit_width() == dst_ty.bit_width(),
                };
                if !valid {
                    continue;
                }
                let m = ModuleV2 {
                    version: MINI_IR_V2_VERSION,
                    feature_flags: 0,
                    mem_size: 0,
                    entry_func: 0,
                    functions: vec![FunctionV2 {
                        name: b"cast".to_vec(),
                        value_types: vec![src_ty, dst_ty],
                        param_count: 1,
                        ret_ty: dst_ty,
                        blocks: vec![BlockV2 {
                            params: vec![0],
                            instrs: vec![InstrV2::Cast {
                                dst: 1,
                                op,
                                src_ty,
                                dst_ty,
                                src: 0,
                            }],
                            term: TermV2::Return { val: 1 },
                        }],
                    }],
                };
                for &v in &[0u64, 1, 0x7F, 0x80, 0xFF, 0x8001, 0x8000_0005, 0xFEDC_BA98_7654_3210] {
                    assert_aarch64_matches_ref(
                        &format!("cast_{op:?}_{src_ty:?}_{dst_ty:?}"),
                        &m,
                        &[mask_val(src_ty, v)],
                        &[],
                    );
                }
            }
        }
    }

    // All 4 MemWidth signed & unsigned loads/stores
    let mem_cases: &[(MemWidth, bool, IntTy)] = &[
        (MemWidth::Byte, false, IntTy::U8),
        (MemWidth::Byte, false, IntTy::U32),
        (MemWidth::Byte, false, IntTy::U64),
        (MemWidth::Byte, true, IntTy::I8),
        (MemWidth::Byte, true, IntTy::I32),
        (MemWidth::Byte, true, IntTy::I64),
        (MemWidth::Half, false, IntTy::U16),
        (MemWidth::Half, false, IntTy::U32),
        (MemWidth::Half, false, IntTy::U64),
        (MemWidth::Half, true, IntTy::I16),
        (MemWidth::Half, true, IntTy::I32),
        (MemWidth::Half, true, IntTy::I64),
        (MemWidth::Word, false, IntTy::U32),
        (MemWidth::Word, false, IntTy::U64),
        (MemWidth::Word, true, IntTy::I32),
        (MemWidth::Word, true, IntTy::I64),
        (MemWidth::DWord, false, IntTy::U64),
        (MemWidth::DWord, true, IntTy::I64),
    ];
    for &(width, signed, dst_ty) in mem_cases {
        let m = ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: 0,
            mem_size: 64,
            entry_func: 0,
            functions: vec![FunctionV2 {
                name: b"mem_rw".to_vec(),
                value_types: vec![IntTy::U32, dst_ty, dst_ty],
                param_count: 2,
                ret_ty: dst_ty,
                blocks: vec![BlockV2 {
                    params: vec![0, 1],
                    instrs: vec![
                        InstrV2::Store { width, addr: 0, val: 1 },
                        InstrV2::Load { dst: 2, width, signed, dst_ty, addr: 0 },
                    ],
                    term: TermV2::Return { val: 2 },
                }],
            }],
        };
        let init_mem = vec![0xA5u8; 64];
        for &v in &[0u64, 0x7F, 0x80, 0xFF, 0x8001, 0x8000_0005, 0xFEDC_BA98_7654_3210] {
            assert_aarch64_matches_ref(
                &format!("mem_{width:?}_{signed}_{dst_ty:?}"),
                &m,
                &[16, mask_val(dst_ty, v)],
                &init_mem,
            );
        }
    }
}

// ============================================================================
// 4. TermV2::Trap (`b .`) with Pre-Trap Store Persistence (.text + .boot.bin + .mni2)
// ============================================================================

/// The generator is untrusted, so its failure mode is a rejected compile, not a wrong one:
/// every random module must compile, pass both gates, and run like the reference.
#[test]
#[forbid(unsafe_code)]
fn random_programs_validate_and_match_reference() {
    for seed in 0..600u64 {
        let mut rng = Rng::new(seed);
        let mem = seed % 2 == 0;
        let lim = Limits {
            mem,
            max_params: if mem { 7 } else { 8 },
            max_forwarded: [4, 12, 40][(seed % 3) as usize],
        };
        let (m, param_tys) = random_module(&mut rng, lim);
        assert!(validate_v2_module(&m), "seed {seed}: invalid random module");
        let init_mem: Vec<u8> = (0..m.mem_size).map(|_| rng.next() as u8).collect();
        for _ in 0..2 {
            let args: Vec<u64> =
                param_tys.iter().map(|&t| mask_val(t, rng.interesting())).collect();
            assert_aarch64_matches_ref(&format!("random seed {seed}"), &m, &args, &init_mem);
        }
    }
}

#[forbid(unsafe_code)]
fn trap_with_store_module() -> ModuleV2 {
    ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags: MINI_IR_V2_FEATURE_TRAP,
        mem_size: 32,
        entry_func: 0,
        functions: vec![FunctionV2 {
            name: b"store_then_maybe_trap".to_vec(),
            value_types: vec![IntTy::U32, IntTy::U32, IntTy::U32, IntTy::U32, IntTy::U32],
            param_count: 2,
            ret_ty: IntTy::U32,
            blocks: vec![
                BlockV2 {
                    params: vec![0, 1],
                    instrs: vec![
                        InstrV2::Const { dst: 2, ty: IntTy::U32, val: 0 },
                        InstrV2::Store { width: MemWidth::Word, addr: 2, val: 0 },
                    ],
                    term: TermV2::BrIf {
                        cond: 1,
                        then_target: 1,
                        then_args: vec![],
                        else_target: 2,
                        else_args: vec![0],
                    },
                },
                BlockV2 {
                    params: vec![],
                    instrs: vec![],
                    term: TermV2::Trap,
                },
                BlockV2 {
                    params: vec![3],
                    instrs: vec![InstrV2::Binary {
                        dst: 4,
                        op: BinOpV2::Add,
                        op_ty: IntTy::U32,
                        lhs: 3,
                        rhs: 3,
                    }],
                    term: TermV2::Return { val: 4 },
                },
            ],
        }],
    }
}

#[test]
#[forbid(unsafe_code)]
fn trap_inline_b_dot_and_mni2_roundtrip() {
    let m = trap_with_store_module();
    let init_mem = vec![0x11u8; 32];

    // Non-trapping and trapping paths on both .text and .boot.bin
    for &(val, do_trap) in &[(0x1234_5678u64, 0u64), (0xCAFE_BABEu64, 1u64)] {
        assert_aarch64_matches_ref("trap_store", &m, &[val, do_trap], &init_mem);
        assert_boot_matches_ref(
            "trap_store",
            &m,
            DEFAULT_AARCH64_BOOT_IMAGE_CONFIG,
            &[val, do_trap],
            &init_mem,
        );
    }

    // Verify pre-trap store actually persisted into linear memory
    let art = compile_v2_aarch64_verified(&m).expect("compile trap_store");
    let entry_idx = art.plan.funcs[0].entry_idx;
    let trap_out = unicorn_runner::run_text(
        &art.code_bytes,
        entry_idx,
        m.mem_size,
        &[0xDEAD_BEEF, 1],
        &init_mem,
        u32::MAX as u64,
    );
    match trap_out {
        a64_interp::A64Outcome::Trapped { mem, .. } => {
            assert_eq!(&mem[0..4], &0xDEAD_BEEFu32.to_le_bytes());
        }
        other => panic!("expected trap with persisted store, got {other:?}"),
    }

    // Round-trip via CLI `--in-ir` with MINI_IR_V2_FEATURE_TRAP
    let tmp = std::env::temp_dir().join(format!("magnetite-a64-trap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let ir_path = tmp.join("trap.mni2");
    let out_bin = tmp.join("trap.bin");
    std::fs::write(&ir_path, encode_module_v2(&m)).unwrap();
    let st = run_magnetite_cli(&[
        "compile-aarch64-v2",
        "--in-ir",
        ir_path.to_str().unwrap(),
        "--out-bin",
        out_bin.to_str().unwrap(),
    ]);
    assert!(st.success(), "CLI must accept valid MINI_IR_V2_FEATURE_TRAP .mni2");
    assert_eq!(std::fs::read(&out_bin).unwrap(), art.code_bytes);
    let _ = std::fs::remove_dir_all(&tmp);
}

// ============================================================================
// 5. CLI --dump-ir / --in-ir Round-Trip & Fail-Closed Rejection
// ============================================================================

#[test]
#[forbid(unsafe_code)]
fn cli_dump_ir_in_ir_roundtrip_and_fail_closed() {
    let tmp = std::env::temp_dir().join(format!("magnetite-a64-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let ir = tmp.join("gcd_plus_one.mni2");
    let b1 = tmp.join("g1.bin");
    let m1 = tmp.join("g1.json");
    let boot1 = tmp.join("g1.boot.bin");
    let bm1 = tmp.join("g1.boot.json");
    let b2 = tmp.join("g2.bin");
    let m2 = tmp.join("g2.json");
    let boot2 = tmp.join("g2.boot.bin");
    let bm2 = tmp.join("g2.boot.json");

    assert!(run_magnetite_cli(&[
        "compile-aarch64-v2",
        "gcd_plus_one",
        "--dump-ir",
        ir.to_str().unwrap(),
        "--out-bin",
        b1.to_str().unwrap(),
        "--out-manifest",
        m1.to_str().unwrap(),
        "--out-boot-img",
        boot1.to_str().unwrap(),
        "--out-boot-manifest",
        bm1.to_str().unwrap(),
    ])
    .success());

    assert!(run_magnetite_cli(&[
        "compile-aarch64-v2",
        "--in-ir",
        ir.to_str().unwrap(),
        "--out-bin",
        b2.to_str().unwrap(),
        "--out-manifest",
        m2.to_str().unwrap(),
        "--out-boot-img",
        boot2.to_str().unwrap(),
        "--out-boot-manifest",
        bm2.to_str().unwrap(),
    ])
    .success());

    assert_eq!(std::fs::read(&b1).unwrap(), std::fs::read(&b2).unwrap());
    assert_eq!(std::fs::read(&m1).unwrap(), std::fs::read(&m2).unwrap());
    assert_eq!(std::fs::read(&boot1).unwrap(), std::fs::read(&boot2).unwrap());
    assert_eq!(std::fs::read(&bm1).unwrap(), std::fs::read(&bm2).unwrap());

    // Fail-closed: missing MINI_IR_V2_FEATURE_TRAP must exit non-zero and write NO outputs.
    let bad = ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags: 0,
        mem_size: 0,
        entry_func: 0,
        functions: vec![FunctionV2 {
            name: b"bad".to_vec(),
            value_types: vec![],
            param_count: 0,
            ret_ty: IntTy::U32,
            blocks: vec![BlockV2 {
                params: vec![],
                instrs: vec![],
                term: TermV2::Trap,
            }],
        }],
    };
    let bad_ir = tmp.join("bad.mni2");
    let bad_dump = tmp.join("bad_dump.mni2");
    let bad_bin = tmp.join("bad.bin");
    let bad_man = tmp.join("bad.json");
    let bad_cert = tmp.join("Bad.lean");
    let bad_boot = tmp.join("bad.boot.bin");
    std::fs::write(&bad_ir, encode_module_v2(&bad)).unwrap();

    let st = run_magnetite_cli(&[
        "compile-aarch64-v2",
        "--in-ir",
        bad_ir.to_str().unwrap(),
        "--dump-ir",
        bad_dump.to_str().unwrap(),
        "--out-bin",
        bad_bin.to_str().unwrap(),
        "--out-manifest",
        bad_man.to_str().unwrap(),
        "--emit-cert",
        bad_cert.to_str().unwrap(),
        "--out-boot-img",
        bad_boot.to_str().unwrap(),
    ]);
    assert!(!st.success(), "CLI must fail-closed on invalid .mni2");
    for p in [&bad_dump, &bad_bin, &bad_man, &bad_cert, &bad_boot] {
        assert!(!p.exists(), "must not write {} on failure", p.display());
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

// ============================================================================
// 6. 6-Engine Cross-Backend Equivalence (rustc_codegen_magnetite `.mni2` ->
//    RV32I [Sail 0.17 + rrs-lib] vs Wasm v2 [SpaceWasm + wasmi] vs
//    AArch64 [Unicorn + pure-Rust A64])
// ============================================================================

#[forbid(unsafe_code)]
mod six_engine {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    use magnetite_ir_v2::{decode_module_v2, mask_val, IntTy, ModuleV2};
    use magnetite_v2_opt::{
        compile_v2_aarch64_verified, compile_v2_verified, compile_v2_wasm_verified,
    };
    use rrs_lib::instruction_executor::InstructionExecutor;
    use rrs_lib::{HartState, MemAccessSize, Memory as RrsMemory};

    use crate::a64_interp::{self, A64Outcome};
    use crate::disarm64_check_bytes;
    use crate::entry_sig;
    use crate::repo_root;
    use crate::ret_mask;
    use crate::spacewasm_harness::{exec_spacewasm_v2, WasmOutcome};
    use crate::unicorn_runner;

    const NIGHTLY_TOOLCHAIN: &str = "nightly-2026-11-25";
    const RV32I_TARGET: &str = "riscv32i-unknown-none-elf";
    const JAL_ZERO_SELF_WORD: u32 = 0x0000_006F;
    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    static BUILT_BACKEND: OnceLock<PathBuf> = OnceLock::new();

    fn backend_dylib_path() -> &'static Path {
        BUILT_BACKEND
            .get_or_init(|| {
                let crate_dir = repo_root().join("crates/rustc_codegen_magnetite");
                let manifest = crate_dir.join("Cargo.toml");
                let out = Command::new("cargo")
                    .args([
                        &format!("+{NIGHTLY_TOOLCHAIN}"),
                        "build",
                        "--release",
                        "--manifest-path",
                        manifest.to_str().unwrap(),
                    ])
                    .output()
                    .expect("build rustc_codegen_magnetite");
                assert!(
                    out.status.success(),
                    "failed to build rustc_codegen_magnetite:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
                crate_dir.join(format!("target/release/librustc_codegen_magnetite.{ext}"))
            })
            .as_path()
    }

    fn sail_sim_path() -> PathBuf {
        let p = repo_root().join(".tools/sail-riscv/bin/sail_riscv_sim");
        assert!(p.is_file(), "Sail simulator missing at {}", p.display());
        p
    }

    pub fn compile_fixture_to_mni2(
        fixture_file: &str,
        opt_level: &str,
        overflow_checks: bool,
    ) -> ModuleV2 {
        let dylib = backend_dylib_path();
        let src = repo_root()
            .join("crates/rustc_codegen_magnetite/fixtures")
            .join(fixture_file);
        let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir().join(format!("magnetite-6eng-{}-{uid}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let out_obj = tmp.join("out.o");
        let ir_path = tmp.join("out.mni2");
        let ovf = if overflow_checks {
            "overflow-checks=on"
        } else {
            "overflow-checks=off"
        };

        let out = Command::new("rustc")
            .env("MAGNETITE_DUMP_IR", ir_path.to_str().unwrap())
            .args([
                &format!("+{NIGHTLY_TOOLCHAIN}"),
                &format!("--target={RV32I_TARGET}"),
                &format!("-Zcodegen-backend={}", dylib.display()),
                "--crate-type=lib",
                "-C",
                &format!("opt-level={opt_level}"),
                "-C",
                ovf,
                "--emit=obj",
                "-o",
                out_obj.to_str().unwrap(),
                src.to_str().unwrap(),
            ])
            .output()
            .expect("invoke nightly rustc");
        let bytes = std::fs::read(&ir_path).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(
            out.status.success(),
            "rustc failed on {fixture_file}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        decode_module_v2(&bytes).expect("decode dumped .mni2")
    }

    fn exec_wasmi_v2(
        wasm_bytes: &[u8],
        param_types: &[IntTy],
        ret_ty: IntTy,
        mem_size: u32,
        args: &[u64],
        init_mem: &[u8],
    ) -> WasmOutcome {
        let mut cfg = wasmi::Config::default();
        cfg.wasm_multi_value(false)
            .wasm_mutable_global(false)
            .wasm_saturating_float_to_int(false)
            .wasm_sign_extension(false)
            .wasm_bulk_memory(false)
            .wasm_reference_types(false)
            .wasm_tail_call(false)
            .wasm_extended_const(false)
            .wasm_multi_memory(false)
            .wasm_memory64(false);
        let engine = wasmi::Engine::new(&cfg);
        let module = wasmi::Module::new(&engine, wasm_bytes).expect("wasmi Module::new");
        let mut store = wasmi::Store::new(&engine, ());
        let instance = wasmi::Linker::<()>::new(&engine)
            .instantiate_and_start(&mut store, &module)
            .expect("wasmi instantiate");
        let mem_opt = if mem_size > 0 {
            let mem = instance.get_memory(&store, "memory").expect("wasmi memory");
            mem.write(&mut store, 0, init_mem).expect("wasmi init mem");
            Some(mem)
        } else {
            None
        };
        let func = instance.get_func(&store, "main").expect("wasmi main");
        let wi_args: Vec<wasmi::Val> = param_types
            .iter()
            .zip(args.iter())
            .map(|(&ty, &v)| {
                let m = mask_val(ty, v);
                if ty.is_64() {
                    wasmi::Val::I64(m as i64)
                } else {
                    wasmi::Val::I32(m as u32 as i32)
                }
            })
            .collect();
        let mut out_val = [if ret_ty.is_64() {
            wasmi::Val::I64(0)
        } else {
            wasmi::Val::I32(0)
        }];
        let res = func.call(&mut store, &wi_args, &mut out_val);
        let mem = if let Some(m) = mem_opt {
            let mut buf = vec![0u8; mem_size as usize];
            m.read(&store, 0, &mut buf).expect("wasmi read mem");
            buf
        } else {
            Vec::new()
        };
        match res {
            Ok(()) => {
                let value = match &out_val[0] {
                    wasmi::Val::I32(i) => *i as u32 as u64,
                    wasmi::Val::I64(i) => *i as u64,
                    other => panic!("unexpected wasmi val: {other:?}"),
                };
                WasmOutcome::Ok { value, mem }
            }
            Err(_) => WasmOutcome::Trapped { mem },
        }
    }

    struct SimpleRam {
        data: Vec<u8>,
    }

    impl RrsMemory for SimpleRam {
        fn read_mem(&mut self, addr: u32, size: MemAccessSize) -> Option<u32> {
            let w = match size {
                MemAccessSize::Byte => 1,
                MemAccessSize::HalfWord => 2,
                MemAccessSize::Word => 4,
            };
            let s = addr as usize;
            if s % w != 0 || s + w > self.data.len() {
                return None;
            }
            let mut buf = [0u8; 4];
            buf[..w].copy_from_slice(&self.data[s..s + w]);
            Some(u32::from_le_bytes(buf))
        }

        fn write_mem(&mut self, addr: u32, size: MemAccessSize, val: u32) -> bool {
            let w = match size {
                MemAccessSize::Byte => 1,
                MemAccessSize::HalfWord => 2,
                MemAccessSize::Word => 4,
            };
            let s = addr as usize;
            if s % w != 0 || s + w > self.data.len() {
                return false;
            }
            self.data[s..s + w].copy_from_slice(&val.to_le_bytes()[..w]);
            true
        }
    }

    fn pack_rv32i_abi_args(
        mem_size: u32,
        param_types: &[IntTy],
        args: &[u64],
        mem_base: u32,
    ) -> Vec<u32> {
        let mut regs = Vec::new();
        if mem_size > 0 {
            regs.push(mem_base);
        }
        for (&ty, &v) in param_types.iter().zip(args.iter()) {
            let masked = mask_val(ty, v);
            regs.push(masked as u32);
            if ty.is_64() {
                regs.push((masked >> 32) as u32);
            }
        }
        regs
    }

    fn enc_addi(rd: u32, rs1: u32, imm: i32) -> u32 {
        (((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (rd << 7) | 0x13
    }
    fn enc_lui(rd: u32, imm_hi: u32) -> u32 {
        (imm_hi & 0xFFFF_F000) | (rd << 7) | 0x37
    }
    fn enc_sw(rs1: u32, rs2: u32, imm: i32) -> u32 {
        let u = (imm as u32) & 0xFFF;
        ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (2 << 12) | ((u & 0x1F) << 7) | 0x23
    }
    fn enc_jal(rd: u32, offset: i32) -> u32 {
        let u = offset as u32;
        (((u >> 20) & 1) << 31)
            | (((u >> 1) & 0x3FF) << 21)
            | (((u >> 11) & 1) << 20)
            | (((u >> 12) & 0xFF) << 12)
            | (rd << 7)
            | 0x6F
    }
    fn emit_li(words: &mut Vec<u32>, rd: u32, val: u32) {
        let hi = val.wrapping_add(0x800) & 0xFFFF_F000;
        let lo = val.wrapping_sub(hi) as i32;
        if hi != 0 {
            words.push(enc_lui(rd, hi));
            if lo != 0 {
                words.push(enc_addi(rd, rd, lo));
            }
        } else {
            words.push(enc_addi(rd, 0, lo));
        }
    }

    fn build_sail_elf32(
        base: u32,
        entry: u32,
        image: &[u8],
        sig_start: u32,
        sig_end: u32,
    ) -> Vec<u8> {
        let seg_off = 0x1000u32;
        let shstrtab: &[u8] = b"\0.shstrtab\0.strtab\0.symtab\0.text\0";
        let strtab: &[u8] = b"\0begin_signature\0end_signature\0";
        let mut symtab = vec![0u8; 16];
        for (no, val) in [(1u32, sig_start), (17u32, sig_end)] {
            symtab.extend_from_slice(&no.to_le_bytes());
            symtab.extend_from_slice(&val.to_le_bytes());
            symtab.extend_from_slice(&0u32.to_le_bytes());
            symtab.push(1 << 4);
            symtab.push(0);
            symtab.extend_from_slice(&0xFFF1u16.to_le_bytes());
        }
        let text_end = seg_off + image.len() as u32;
        let shstr_off = (text_end + 3) & !3;
        let str_off = (shstr_off + shstrtab.len() as u32 + 3) & !3;
        let sym_off = (str_off + strtab.len() as u32 + 3) & !3;
        let shoff = (sym_off + symtab.len() as u32 + 3) & !3;
        let mut elf = vec![0u8; shoff as usize + 5 * 40];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 1;
        elf[5] = 1;
        elf[6] = 1;
        elf[16..18].copy_from_slice(&2u16.to_le_bytes());
        elf[18..20].copy_from_slice(&243u16.to_le_bytes());
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[24..28].copy_from_slice(&entry.to_le_bytes());
        elf[28..32].copy_from_slice(&52u32.to_le_bytes());
        elf[32..36].copy_from_slice(&shoff.to_le_bytes());
        elf[40..42].copy_from_slice(&52u16.to_le_bytes());
        elf[42..44].copy_from_slice(&32u16.to_le_bytes());
        elf[44..46].copy_from_slice(&1u16.to_le_bytes());
        elf[46..48].copy_from_slice(&40u16.to_le_bytes());
        elf[48..50].copy_from_slice(&5u16.to_le_bytes());
        elf[50..52].copy_from_slice(&1u16.to_le_bytes());
        elf[52..56].copy_from_slice(&1u32.to_le_bytes());
        elf[56..60].copy_from_slice(&seg_off.to_le_bytes());
        elf[60..64].copy_from_slice(&base.to_le_bytes());
        elf[64..68].copy_from_slice(&base.to_le_bytes());
        elf[68..72].copy_from_slice(&(image.len() as u32).to_le_bytes());
        elf[72..76].copy_from_slice(&(image.len() as u32).to_le_bytes());
        elf[76..80].copy_from_slice(&7u32.to_le_bytes());
        elf[80..84].copy_from_slice(&0x1000u32.to_le_bytes());
        elf[seg_off as usize..seg_off as usize + image.len()].copy_from_slice(image);
        elf[shstr_off as usize..shstr_off as usize + shstrtab.len()].copy_from_slice(shstrtab);
        elf[str_off as usize..str_off as usize + strtab.len()].copy_from_slice(strtab);
        elf[sym_off as usize..sym_off as usize + symtab.len()].copy_from_slice(&symtab);
        let wsh = |buf: &mut [u8],
                   idx: usize,
                   name: u32,
                   ty: u32,
                   flags: u32,
                   addr: u32,
                   off: u32,
                   sz: u32,
                   link: u32,
                   info: u32,
                   align: u32,
                   ent: u32| {
            let p = shoff as usize + idx * 40;
            buf[p..p + 4].copy_from_slice(&name.to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&ty.to_le_bytes());
            buf[p + 8..p + 12].copy_from_slice(&flags.to_le_bytes());
            buf[p + 12..p + 16].copy_from_slice(&addr.to_le_bytes());
            buf[p + 16..p + 20].copy_from_slice(&off.to_le_bytes());
            buf[p + 20..p + 24].copy_from_slice(&sz.to_le_bytes());
            buf[p + 24..p + 28].copy_from_slice(&link.to_le_bytes());
            buf[p + 28..p + 32].copy_from_slice(&info.to_le_bytes());
            buf[p + 32..p + 36].copy_from_slice(&align.to_le_bytes());
            buf[p + 36..p + 40].copy_from_slice(&ent.to_le_bytes());
        };
        wsh(&mut elf, 1, 1, 3, 0, 0, shstr_off, shstrtab.len() as u32, 0, 0, 1, 0);
        wsh(&mut elf, 2, 11, 3, 0, 0, str_off, strtab.len() as u32, 0, 0, 1, 0);
        wsh(&mut elf, 3, 19, 2, 0, 0, sym_off, symtab.len() as u32, 2, 1, 4, 16);
        wsh(&mut elf, 4, 27, 1, 6, base, seg_off, image.len() as u32, 0, 0, 4, 0);
        elf
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Rv32iOutcome {
        Ok { value: u64, mem: Vec<u8> },
        Trapped,
    }

    fn run_rv32i_rrs(
        code_bytes: &[u8],
        entry_idx: u32,
        mem_size: u32,
        param_types: &[IntTy],
        ret_ty: IntTy,
        args: &[u64],
        init_mem: &[u8],
    ) -> Rv32iOutcome {
        const BASE_PC: u32 = 0x1000;
        const RET_PC: u32 = 0x0200;
        let code_span = ((code_bytes.len() as u32 + 0xFFF) & !0xFFF).max(0x4000);
        let init_sp = BASE_PC + code_span + 0x3000;
        let mem_base = init_sp + 0x2000;
        let mem_span = ((mem_size + 0xFFF) & !0xFFF).max(0x2000);
        let mut ram = SimpleRam {
            data: vec![0u8; (mem_base + mem_span) as usize],
        };
        ram.data[BASE_PC as usize..BASE_PC as usize + code_bytes.len()].copy_from_slice(code_bytes);
        if mem_size > 0 {
            ram.data[mem_base as usize..mem_base as usize + mem_size as usize]
                .copy_from_slice(init_mem);
        }
        let mut hart = HartState::new();
        hart.pc = BASE_PC + entry_idx * 4;
        hart.registers[1] = RET_PC;
        hart.registers[2] = init_sp;
        for (i, &w) in pack_rv32i_abi_args(mem_size, param_types, args, mem_base)
            .iter()
            .enumerate()
        {
            hart.registers[10 + i] = w;
        }
        let mut prev_pc = u32::MAX;
        let mut steps = 0usize;
        while hart.pc != RET_PC {
            assert!(steps < 300_000, "rrs-lib step limit exceeded");
            let cur_pc = hart.pc;
            let word = ram.read_mem(cur_pc, MemAccessSize::Word).unwrap();
            if word == JAL_ZERO_SELF_WORD && cur_pc == prev_pc {
                return Rv32iOutcome::Trapped;
            }
            prev_pc = cur_pc;
            let mut exec = InstructionExecutor {
                hart_state: &mut hart,
                mem: &mut ram,
            };
            exec.step().expect("rrs-lib step");
            steps += 1;
        }
        let value = if ret_ty.is_64() {
            (hart.registers[10] as u64) | ((hart.registers[11] as u64) << 32)
        } else {
            mask_val(ret_ty, hart.registers[10] as u64)
        };
        let mem = if mem_size > 0 {
            ram.data[mem_base as usize..(mem_base + mem_size) as usize].to_vec()
        } else {
            Vec::new()
        };
        Rv32iOutcome::Ok { value, mem }
    }

    fn run_rv32i_sail(
        code_bytes: &[u8],
        entry_idx: u32,
        mem_size: u32,
        param_types: &[IntTy],
        ret_ty: IntTy,
        args: &[u64],
        init_mem: &[u8],
        expect_trap: bool,
    ) -> Rv32iOutcome {
        const BASE_VADDR: u32 = 0x8000_0000;
        let harness_off = ((code_bytes.len() as u32 + 0xFFF) & !0xFFF).max(0x4000);
        let stack_top_off = harness_off + 0x4000;
        let sig_off = harness_off + 0x5000;
        let lin_mem_off = sig_off + 64;
        let mem_aligned = ((mem_size + 3) / 4) * 4;
        let mut image = vec![0u8; (sig_off + 0x1000 + mem_aligned) as usize];
        image[..code_bytes.len()].copy_from_slice(code_bytes);
        if mem_size > 0 {
            image[lin_mem_off as usize..lin_mem_off as usize + init_mem.len()]
                .copy_from_slice(init_mem);
        }
        let mut words = Vec::new();
        emit_li(&mut words, 2, BASE_VADDR + stack_top_off);
        for (i, &w) in pack_rv32i_abi_args(mem_size, param_types, args, BASE_VADDR + lin_mem_off)
            .iter()
            .enumerate()
        {
            emit_li(&mut words, 10 + i as u32, w);
        }
        let call_pc = BASE_VADDR + harness_off + (words.len() as u32) * 4;
        let target_pc = BASE_VADDR + entry_idx * 4;
        words.push(enc_jal(1, (target_pc as i64 - call_pc as i64) as i32));
        emit_li(&mut words, 5, BASE_VADDR + sig_off);
        words.push(enc_sw(5, 10, 0));
        words.push(enc_sw(5, 11, 4));
        let stop_pc = BASE_VADDR + harness_off + (words.len() as u32) * 4;
        words.push(enc_jal(0, 0));
        for (i, &w) in words.iter().enumerate() {
            let p = harness_off as usize + i * 4;
            image[p..p + 4].copy_from_slice(&w.to_le_bytes());
        }
        let elf = build_sail_elf32(
            BASE_VADDR,
            BASE_VADDR + harness_off,
            &image,
            BASE_VADDR + sig_off,
            BASE_VADDR + lin_mem_off + mem_aligned,
        );
        let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp =
            std::env::temp_dir().join(format!("magnetite-6eng-sail-{}-{uid}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let elf_path = tmp.join("t.elf");
        let sig_path = tmp.join("sig.txt");
        let trace_path = tmp.join("trace.txt");
        std::fs::write(&elf_path, &elf).unwrap();

        let mut cmd = Command::new(sail_sim_path());
        cmd.args([
            "--rv32",
            "--stop-at-pc",
            &format!("0x{stop_pc:08x}"),
            "--inst-limit",
            if expect_trap { "20000" } else { "500000" },
        ]);
        if expect_trap {
            cmd.arg("--trace-instr");
        } else {
            cmd.args([
                "--test-signature",
                sig_path.to_str().unwrap(),
                "--signature-granularity",
                "4",
            ]);
        }
        cmd.args([
            "--trace-exception",
            "--trace-output",
            trace_path.to_str().unwrap(),
            elf_path.to_str().unwrap(),
        ]);
        let out = cmd.output().expect("invoke sail_riscv_sim");
        let sig = std::fs::read_to_string(&sig_path).unwrap_or_default();
        let trace = std::fs::read_to_string(&trace_path).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(
            out.status.success(),
            "sail failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        if expect_trap {
            let lines: Vec<&str> = trace
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            let last = lines.last().expect("sail trap trace");
            assert!(last.to_ascii_lowercase().contains("0x0000006f"));
            let (_, rest) = last.split_once("]: ").expect("sail trace format");
            let pc_tok = rest.split_whitespace().next().expect("pc token");
            let trap_pc = u32::from_str_radix(pc_tok.trim_start_matches("0x"), 16).unwrap();
            assert_ne!(trap_pc, stop_pc);
            assert!(trap_pc >= BASE_VADDR && trap_pc + 4 <= BASE_VADDR + code_bytes.len() as u32);
            return Rv32iOutcome::Trapped;
        }
        let sig_words: Vec<u32> = sig
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| u32::from_str_radix(l, 16).unwrap())
            .collect();
        let value = if ret_ty.is_64() {
            (sig_words[0] as u64) | ((sig_words[1] as u64) << 32)
        } else {
            mask_val(ret_ty, sig_words[0] as u64)
        };
        let mut mem = Vec::new();
        if mem_size > 0 {
            for &w in &sig_words[16..] {
                mem.extend_from_slice(&w.to_le_bytes());
            }
            mem.truncate(mem_size as usize);
        }
        Rv32iOutcome::Ok { value, mem }
    }

    fn find_func_idx(m: &ModuleV2, name: &str) -> u32 {
        m.functions
            .iter()
            .position(|f| f.name.as_slice() == name.as_bytes())
            .unwrap_or_else(|| panic!("function '{name}' not found")) as u32
    }

    pub fn assert_6_engines_agree(
        base_mod: &ModuleV2,
        func_name: &str,
        args: &[u64],
        init_mem: &[u8],
        expect_trap: bool,
    ) {
        let mut m = base_mod.clone();
        m.entry_func = find_func_idx(&m, func_name);
        let (param_types, ret_ty) = entry_sig(&m);
        let mask = ret_mask(ret_ty);

        let rv_art = compile_v2_verified(&m).expect("RV32I verified pipeline");
        let wa_art = compile_v2_wasm_verified(&m).expect("Wasm v2 verified pipeline");
        let a64_art = compile_v2_aarch64_verified(&m).expect("AArch64 verified pipeline");
        disarm64_check_bytes(func_name, &a64_art.code_bytes);

        let rv_entry = rv_art.plan.funcs[m.entry_func as usize].entry_idx;
        let a64_entry = a64_art.plan.funcs[m.entry_func as usize].entry_idx;

        let rrs = run_rv32i_rrs(&rv_art.code_bytes, rv_entry, m.mem_size, &param_types, ret_ty, args, init_mem);
        let sail = run_rv32i_sail(&rv_art.code_bytes, rv_entry, m.mem_size, &param_types, ret_ty, args, init_mem, expect_trap);
        let sw = exec_spacewasm_v2(&wa_art.wasm_bytes, &param_types, ret_ty, m.mem_size, args, init_mem);
        let wi = exec_wasmi_v2(&wa_art.wasm_bytes, &param_types, ret_ty, m.mem_size, args, init_mem);
        let a64_i = a64_interp::run_text(&a64_art.code_bytes, a64_entry, m.mem_size, args, init_mem, mask);
        let a64_u = unicorn_runner::run_text(&a64_art.code_bytes, a64_entry, m.mem_size, args, init_mem, mask);

        if expect_trap {
            assert_eq!(rrs, Rv32iOutcome::Trapped, "rrs expected trap for {func_name}({args:?})");
            assert_eq!(sail, Rv32iOutcome::Trapped, "Sail expected trap for {func_name}({args:?})");
            assert!(matches!(sw, WasmOutcome::Trapped { .. }), "SpaceWasm expected trap for {func_name}({args:?})");
            assert!(matches!(wi, WasmOutcome::Trapped { .. }), "wasmi expected trap for {func_name}({args:?})");
            assert!(matches!(a64_i, A64Outcome::Trapped { .. }), "pure-Rust A64 expected trap for {func_name}({args:?})");
            assert!(matches!(a64_u, A64Outcome::Trapped { .. }), "Unicorn expected trap for {func_name}({args:?})");
        } else {
            let (val, mem) = match (&rrs, &sail) {
                (Rv32iOutcome::Ok { value: v1, mem: m1 }, Rv32iOutcome::Ok { value: v2, mem: m2 }) => {
                    assert_eq!(v1, v2, "rrs vs Sail value mismatch in {func_name}({args:?})");
                    assert_eq!(m1, m2, "rrs vs Sail mem mismatch in {func_name}({args:?})");
                    (*v1, m1.clone())
                }
                other => panic!("unexpected RV32I outcome in {func_name}: {other:?}"),
            };
            let exp_w = WasmOutcome::Ok { value: val, mem: mem.clone() };
            let exp_a = A64Outcome::Ok { value: val, mem };
            assert_eq!(sw, exp_w, "SpaceWasm vs RV32I mismatch in {func_name}({args:?})");
            assert_eq!(wi, exp_w, "wasmi vs RV32I mismatch in {func_name}({args:?})");
            assert_eq!(a64_i, exp_a, "pure-Rust A64 vs RV32I mismatch in {func_name}({args:?})");
            assert_eq!(a64_u, exp_a, "Unicorn vs RV32I mismatch in {func_name}({args:?})");
        }
    }
}

#[test]
#[forbid(unsafe_code)]
fn six_engine_cross_backend_equivalence_from_rustc_mni2() {
    use six_engine::{assert_6_engines_agree, compile_fixture_to_mni2};

    let arith = compile_fixture_to_mni2("pure_arith_loops.rs", "2", false);
    assert_6_engines_agree(&arith, "gcd_u32", &[1071, 462], &[], false);
    assert_6_engines_agree(&arith, "fib_iter_u32", &[12], &[], false);
    assert_6_engines_agree(&arith, "clamp_i32", &[(-50i32) as u32 as u64, (-10i32) as u32 as u64, 10], &[], false);
    assert_6_engines_agree(&arith, "rotl_mix_u64", &[0x1234_5678_9ABC_DEF0, 0x0F0F_0F0F_F0F0_F0F0, 19], &[], false);
    assert_6_engines_agree(&arith, "sum_to_n_rec", &[10], &[], false);
    assert_6_engines_agree(&arith, "classify_u8", &[200], &[], false);

    let mem_mod = compile_fixture_to_mni2("linear_mem_checksum.rs", "2", false);
    let init_mem = vec![0x33u8; mem_mod.mem_size as usize];
    assert_6_engines_agree(&mem_mod, "write_and_checksum_u32", &[64, 12, 0xCAFE_BABE], &init_mem, false);
    let mut mem_bytes = vec![0u8; mem_mod.mem_size as usize];
    for (i, &b) in [-128i8, -1, 0, 1, 42, -55, 127, -10].iter().enumerate() {
        mem_bytes[128 + i] = b as u8;
    }
    assert_6_engines_agree(&mem_mod, "sum_signed_bytes", &[128, 8], &mem_bytes, false);

    let div_mod = compile_fixture_to_mni2("arith_div_rem_checked.rs", "2", true);
    assert_6_engines_agree(&div_mod, "div_u32_checked", &[100, 7], &[], false);
    assert_6_engines_agree(&div_mod, "div_u32_checked", &[100, 0], &[], true);
    assert_6_engines_agree(&div_mod, "div_i32_checked", &[i32::MIN as u32 as u64, (-1i32) as u32 as u64], &[], true);
    assert_6_engines_agree(&div_mod, "rem_i64_checked", &[i64::MIN as u64, (-1i64) as u64], &[], true);
    assert_6_engines_agree(&div_mod, "div_u64_checked", &[0xFFFF_FFFF_FFFF_FFFF, 13], &[], false);
    assert_6_engines_agree(&div_mod, "div_u64_checked", &[42, 0], &[], true);

    let assert_mod = compile_fixture_to_mni2("unsupported_assert.rs", "2", true);
    assert_6_engines_agree(&assert_mod, "shift_with_assert_u32", &[0x1234, 4], &[], false);
    assert_6_engines_agree(&assert_mod, "shift_with_assert_u32", &[0x1234, 32], &[], true);
}
