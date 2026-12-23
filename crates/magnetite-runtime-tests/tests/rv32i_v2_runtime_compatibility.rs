//! Dual-engine RV32I compatibility tests for the MiniIR v2 verified translation-validation
//! pipeline (`magnetite-ir-v2` -> untrusted `magnetite-v2-opt` -> Lean-verified Gate 1 & Gate 2
//! in `magnetite-v2-validator` -> final raw RV32I `.text` bytes).
//!
//! Executes the exact validated RV32I `.text` bytes on TWO independent RV32I reference engines:
//! 1. Pinned official RISC-V International Sail golden reference simulator (`sail-riscv` v0.17);
//! 2. Pure-Rust `rrs-lib = 0.1.0` with unified RAM, write-journal stack+linear-memory isolation,
//!    and `.text` immutability checks;
//! plus `riscv-decode = 0.2.3` disassembly validation, cross-checked against `eval_v2_module`.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use magnetite_ir_v2::{
    eval_v2_module, validate_v2_module, BinOpV2, BlockV2, CastOp, FunctionV2, InstrV2, IntTy,
    MemWidth, ModuleV2, TermV2, MINI_IR_V2_VERSION,
};
use magnetite_runtime_tests::random_ir::{random_module, Limits, Rng};
use magnetite_v2_opt::{compile_v2_baseline, compile_v2_verified, VerifiedRv32iV2Artifact};
use riscv_decode::Instruction as DecodedInstr;
use rrs_lib::instruction_executor::InstructionExecutor;
use rrs_lib::{HartState, MemAccessSize, Memory};

const CALLEE_SAVED_REGS: [usize; 12] = [8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27];
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn sentinel_for_reg(r: usize) -> u32 {
    0xA500_0000 ^ ((r as u32) * 0x0101_0101) ^ 0x005A_C33C
}

fn canary_byte(addr: u32) -> u8 {
    addr.wrapping_mul(131).wrapping_add(0x5A) as u8
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn sail_sim_path() -> PathBuf {
    let p = repo_root().join(".tools/sail-riscv/bin/sail_riscv_sim");
    assert!(
        p.is_file(),
        "Pinned Sail RISC-V simulator not found at {}. Run `./scripts/setup-tools.sh` first.",
        p.display()
    );
    p
}

fn validate_disassembly_v2(code_bytes: &[u8]) {
    assert_eq!(code_bytes.len() % 4, 0);
    assert!(!code_bytes.is_empty());
    for (idx, chunk) in code_bytes.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let decoded = riscv_decode::decode(word).unwrap_or_else(|e| {
            panic!(
                "riscv-decode rejected word 0x{word:08X} at offset {}: {e:?}",
                idx * 4
            )
        });
        match decoded {
            DecodedInstr::Add(_)
            | DecodedInstr::Sub(_)
            | DecodedInstr::Sll(_)
            | DecodedInstr::Slt(_)
            | DecodedInstr::Sltu(_)
            | DecodedInstr::Xor(_)
            | DecodedInstr::Srl(_)
            | DecodedInstr::Sra(_)
            | DecodedInstr::Or(_)
            | DecodedInstr::And(_)
            | DecodedInstr::Addi(_)
            | DecodedInstr::Slti(_)
            | DecodedInstr::Sltiu(_)
            | DecodedInstr::Xori(_)
            | DecodedInstr::Ori(_)
            | DecodedInstr::Andi(_)
            | DecodedInstr::Slli(_)
            | DecodedInstr::Srli(_)
            | DecodedInstr::Srai(_)
            | DecodedInstr::Lb(_)
            | DecodedInstr::Lbu(_)
            | DecodedInstr::Lh(_)
            | DecodedInstr::Lhu(_)
            | DecodedInstr::Lw(_)
            | DecodedInstr::Sb(_)
            | DecodedInstr::Sh(_)
            | DecodedInstr::Sw(_)
            | DecodedInstr::Beq(_)
            | DecodedInstr::Bne(_)
            | DecodedInstr::Blt(_)
            | DecodedInstr::Bge(_)
            | DecodedInstr::Bltu(_)
            | DecodedInstr::Bgeu(_)
            | DecodedInstr::Lui(_)
            | DecodedInstr::Auipc(_)
            | DecodedInstr::Jal(_)
            | DecodedInstr::Jalr(_) => {}
            other => panic!(
                "non-RV32I instruction decoded at offset {}: {other:?}",
                idx * 4
            ),
        }
    }
}

struct RecordingRam {
    data: Vec<u8>,
    writes: Vec<(u32, usize)>,
}

impl RecordingRam {
    fn new_with_canaries(size: usize) -> Self {
        Self {
            data: (0..size as u32).map(canary_byte).collect(),
            writes: Vec::new(),
        }
    }

    fn load_bytes_untracked(&mut self, addr: u32, bytes: &[u8]) {
        let start = addr as usize;
        self.data[start..start + bytes.len()].copy_from_slice(bytes);
    }
}

impl Memory for RecordingRam {
    fn read_mem(&mut self, addr: u32, size: MemAccessSize) -> Option<u32> {
        let width = match size {
            MemAccessSize::Byte => 1,
            MemAccessSize::HalfWord => 2,
            MemAccessSize::Word => 4,
        };
        if (addr as usize) % width != 0 {
            return None;
        }
        let start = addr as usize;
        if start + width > self.data.len() {
            return None;
        }
        let mut buf = [0u8; 4];
        buf[..width].copy_from_slice(&self.data[start..start + width]);
        Some(u32::from_le_bytes(buf))
    }

    fn write_mem(&mut self, addr: u32, size: MemAccessSize, store_data: u32) -> bool {
        let width = match size {
            MemAccessSize::Byte => 1,
            MemAccessSize::HalfWord => 2,
            MemAccessSize::Word => 4,
        };
        if (addr as usize) % width != 0 {
            return false;
        }
        let start = addr as usize;
        if start + width > self.data.len() {
            return false;
        }
        let bytes = store_data.to_le_bytes();
        self.data[start..start + width].copy_from_slice(&bytes[..width]);
        self.writes.push((addr, width));
        true
    }
}

fn pack_abi_args(m: &ModuleV2, func_idx: usize, args: &[u64], mem_base: u32) -> Vec<u32> {
    let f = &m.functions[func_idx];
    let mut regs = Vec::new();
    if m.mem_size > 0 {
        regs.push(mem_base);
    }
    for (&p, &val) in f.blocks[0].params.iter().zip(args.iter()) {
        let ty = f.value_types[p as usize];
        let masked = magnetite_ir_v2::mask_val(ty, val);
        regs.push(masked as u32);
        if ty.is_64() {
            regs.push((masked >> 32) as u32);
        }
    }
    assert!(regs.len() <= 8);
    regs
}

/// Run a verified MiniIR v2 artifact on `rrs-lib`, checking ABI, stack/linear-mem isolation,
/// `.text` immutability, return value (32-bit or 64-bit), final linear memory, and dynamic step count.
fn run_v2_on_rrs(
    m: &ModuleV2,
    art: &VerifiedRv32iV2Artifact,
    func_idx: usize,
    args: &[u64],
    init_mem: &[u8],
) -> (u64, Vec<u8>, usize) {
    const RAM_SIZE: usize = 64 * 1024;
    const BASE_PC: u32 = 0x1000;
    const RETURN_PC: u32 = 0x0200;
    const INIT_SP: u32 = 0x8000;
    const STACK_BUDGET: u32 = 0x2000; // [0x6000, 0x8000)
    const MEM_BASE: u32 = 0xA000;

    let mut ram = RecordingRam::new_with_canaries(RAM_SIZE);
    ram.load_bytes_untracked(BASE_PC, &art.code_bytes);
    if m.mem_size > 0 {
        ram.load_bytes_untracked(MEM_BASE, init_mem);
    }

    let entry_pc = BASE_PC + art.plan.funcs[func_idx].entry_idx * 4;
    let abi_args = pack_abi_args(m, func_idx, args, MEM_BASE);

    let mut hart = HartState::new();
    hart.pc = entry_pc;
    hart.registers[1] = RETURN_PC;
    hart.registers[2] = INIT_SP;
    for (i, &w) in abi_args.iter().enumerate() {
        hart.registers[10 + i] = w;
    }
    for &r in &CALLEE_SAVED_REGS {
        hart.registers[r] = sentinel_for_reg(r);
    }

    let mut steps = 0usize;
    let max_steps = 200_000usize;
    while hart.pc != RETURN_PC {
        assert!(
            steps < max_steps,
            "rrs-lib exceeded step limit at pc=0x{:08X}",
            hart.pc
        );
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step()
            .unwrap_or_else(|e| panic!("rrs-lib trapped at pc=0x{:08X}: {e:?}", hart.pc));
        steps += 1;
    }

    assert_eq!(hart.pc, RETURN_PC);
    assert_eq!(hart.registers[0], 0);
    assert_eq!(hart.registers[1], RETURN_PC);
    assert_eq!(hart.registers[2], INIT_SP);
    for &r in &CALLEE_SAVED_REGS {
        assert_eq!(
            hart.registers[r],
            sentinel_for_reg(r),
            "callee-saved register x{r} clobbered"
        );
    }

    let stack_low = INIT_SP - STACK_BUDGET;
    let mem_end = MEM_BASE + m.mem_size;
    for &(addr, width) in &ram.writes {
        for b in 0..width as u32 {
            let ba = addr + b;
            let in_stack = ba >= stack_low && ba < INIT_SP;
            let in_mem = m.mem_size > 0 && ba >= MEM_BASE && ba < mem_end;
            assert!(
                in_stack || in_mem,
                "rrs-lib: illegal write at 0x{ba:08X} outside stack/linear-mem"
            );
        }
    }

    let code_end = BASE_PC + art.code_bytes.len() as u32;
    assert_eq!(
        &ram.data[BASE_PC as usize..code_end as usize],
        art.code_bytes.as_slice(),
        "rrs-lib: .text modified in unified RAM"
    );

    let f = &m.functions[func_idx];
    let ret_val = if f.ret_ty.is_64() {
        (hart.registers[10] as u64) | ((hart.registers[11] as u64) << 32)
    } else {
        magnetite_ir_v2::mask_val(f.ret_ty, hart.registers[10] as u64)
    };
    let final_mem = if m.mem_size > 0 {
        ram.data[MEM_BASE as usize..mem_end as usize].to_vec()
    } else {
        Vec::new()
    };
    (ret_val, final_mem, steps)
}

// ============================================================================
// Engine 1: Official RISC-V Sail Golden Reference Simulator (`sail-riscv` 0.17)
// ============================================================================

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
    let b20 = (u >> 20) & 1;
    let b10_1 = (u >> 1) & 0x3FF;
    let b11 = (u >> 11) & 1;
    let b19_12 = (u >> 12) & 0xFF;
    (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | 0x6F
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

fn build_sail_exec_elf32(
    base_vaddr: u32,
    entry_vaddr: u32,
    image: &[u8],
    sig_start: u32,
    sig_end: u32,
) -> Vec<u8> {
    let ehdr_size = 52u32;
    let phdr_size = 32u32;
    let shdr_size = 40u32;
    let seg_file_off = 0x1000u32;
    let shstrtab: &[u8] = b"\0.shstrtab\0.strtab\0.symtab\0.text\0";
    let strtab: &[u8] = b"\0begin_signature\0end_signature\0";

    let mut symtab = Vec::new();
    symtab.extend_from_slice(&[0u8; 16]); // null sym
    for (name_off, val) in [(1u32, sig_start), (17u32, sig_end)] {
        symtab.extend_from_slice(&name_off.to_le_bytes());
        symtab.extend_from_slice(&val.to_le_bytes());
        symtab.extend_from_slice(&0u32.to_le_bytes());
        symtab.push((1 << 4) | 0); // STB_GLOBAL | STT_NOTYPE
        symtab.push(0);
        symtab.extend_from_slice(&0xFFF1u16.to_le_bytes()); // SHN_ABS
    }

    let text_end = seg_file_off + image.len() as u32;
    let shstrtab_off = (text_end + 3) & !3;
    let strtab_off = (shstrtab_off + shstrtab.len() as u32 + 3) & !3;
    let symtab_off = (strtab_off + strtab.len() as u32 + 3) & !3;
    let shoff = (symtab_off + symtab.len() as u32 + 3) & !3;

    let mut elf = vec![0u8; shoff as usize + 5 * shdr_size as usize];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 1;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&243u16.to_le_bytes()); // EM_RISCV
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&entry_vaddr.to_le_bytes());
    elf[28..32].copy_from_slice(&ehdr_size.to_le_bytes());
    elf[32..36].copy_from_slice(&shoff.to_le_bytes());
    elf[40..42].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    elf[42..44].copy_from_slice(&(phdr_size as u16).to_le_bytes());
    elf[44..46].copy_from_slice(&1u16.to_le_bytes());
    elf[46..48].copy_from_slice(&(shdr_size as u16).to_le_bytes());
    elf[48..50].copy_from_slice(&5u16.to_le_bytes());
    elf[50..52].copy_from_slice(&1u16.to_le_bytes());

    // PT_LOAD
    let ph = ehdr_size as usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 4..ph + 8].copy_from_slice(&seg_file_off.to_le_bytes());
    elf[ph + 8..ph + 12].copy_from_slice(&base_vaddr.to_le_bytes());
    elf[ph + 12..ph + 16].copy_from_slice(&base_vaddr.to_le_bytes());
    elf[ph + 16..ph + 20].copy_from_slice(&(image.len() as u32).to_le_bytes());
    elf[ph + 20..ph + 24].copy_from_slice(&(image.len() as u32).to_le_bytes());
    elf[ph + 24..ph + 28].copy_from_slice(&7u32.to_le_bytes()); // PF_R|PF_W|PF_X
    elf[ph + 28..ph + 32].copy_from_slice(&0x1000u32.to_le_bytes());

    elf[seg_file_off as usize..seg_file_off as usize + image.len()].copy_from_slice(image);
    elf[shstrtab_off as usize..shstrtab_off as usize + shstrtab.len()].copy_from_slice(shstrtab);
    elf[strtab_off as usize..strtab_off as usize + strtab.len()].copy_from_slice(strtab);
    elf[symtab_off as usize..symtab_off as usize + symtab.len()].copy_from_slice(&symtab);

    let write_sh = |buf: &mut [u8],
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
                    entsize: u32| {
        let p = shoff as usize + idx * shdr_size as usize;
        buf[p..p + 4].copy_from_slice(&name.to_le_bytes());
        buf[p + 4..p + 8].copy_from_slice(&ty.to_le_bytes());
        buf[p + 8..p + 12].copy_from_slice(&flags.to_le_bytes());
        buf[p + 12..p + 16].copy_from_slice(&addr.to_le_bytes());
        buf[p + 16..p + 20].copy_from_slice(&off.to_le_bytes());
        buf[p + 20..p + 24].copy_from_slice(&sz.to_le_bytes());
        buf[p + 24..p + 28].copy_from_slice(&link.to_le_bytes());
        buf[p + 28..p + 32].copy_from_slice(&info.to_le_bytes());
        buf[p + 32..p + 36].copy_from_slice(&align.to_le_bytes());
        buf[p + 36..p + 40].copy_from_slice(&entsize.to_le_bytes());
    };
    write_sh(&mut elf, 1, 1, 3, 0, 0, shstrtab_off, shstrtab.len() as u32, 0, 0, 1, 0);
    write_sh(&mut elf, 2, 11, 3, 0, 0, strtab_off, strtab.len() as u32, 0, 0, 1, 0);
    write_sh(&mut elf, 3, 19, 2, 0, 0, symtab_off, symtab.len() as u32, 2, 1, 4, 16);
    write_sh(&mut elf, 4, 27, 1, 6, base_vaddr, seg_file_off, image.len() as u32, 0, 0, 4, 0);
    elf
}

/// Run a verified MiniIR v2 artifact on pinned official Sail RISC-V v0.17 (`sail_riscv_sim --rv32`),
/// verifying return value (32-bit or 64-bit), `sp`, `ra`, all 12 callee-saved `s0..s11`,
/// final linear memory bytes, and empty exception trace.
fn run_v2_on_sail(
    m: &ModuleV2,
    art: &VerifiedRv32iV2Artifact,
    func_idx: usize,
    args: &[u64],
    init_mem: &[u8],
) -> (u64, Vec<u8>) {
    const BASE_VADDR: u32 = 0x8000_0000;
    const CODE_OFF: u32 = 0x0000;
    const HARNESS_OFF: u32 = 0x4000;
    const STACK_TOP_OFF: u32 = 0x8000;
    const SIG_OFF: u32 = 0x9000; // 16 words of reg snapshot + padded linear memory
    const IMAGE_SIZE: usize = 0xC000;

    let mem_aligned = ((m.mem_size + 3) / 4) * 4;
    let lin_mem_off: u32 = SIG_OFF + 64; // Place linear memory right inside signature window!
    let lin_mem_vaddr = BASE_VADDR + lin_mem_off;
    let sig_start = BASE_VADDR + SIG_OFF;
    let sig_end = BASE_VADDR + lin_mem_off + mem_aligned;

    let mut image = vec![0u8; IMAGE_SIZE];
    image[CODE_OFF as usize..CODE_OFF as usize + art.code_bytes.len()]
        .copy_from_slice(&art.code_bytes);
    if m.mem_size > 0 {
        image[lin_mem_off as usize..lin_mem_off as usize + init_mem.len()]
            .copy_from_slice(init_mem);
    }

    let abi_args = pack_abi_args(m, func_idx, args, lin_mem_vaddr);
    let mut words: Vec<u32> = Vec::new();
    emit_li(&mut words, 2, BASE_VADDR + STACK_TOP_OFF); // sp
    for &r in &CALLEE_SAVED_REGS {
        emit_li(&mut words, r as u32, sentinel_for_reg(r));
    }
    for (i, &w) in abi_args.iter().enumerate() {
        emit_li(&mut words, 10 + i as u32, w);
    }
    let call_pc = BASE_VADDR + HARNESS_OFF + (words.len() as u32) * 4;
    let target_pc = BASE_VADDR + CODE_OFF + art.plan.funcs[func_idx].entry_idx * 4;
    let rel = (target_pc as i64 - call_pc as i64) as i32;
    words.push(enc_jal(1, rel));
    let expected_ra = call_pc + 4;

    // Save a0, a1, sp, ra, s0..s11 into signature buffer (16 words = 64 bytes)
    emit_li(&mut words, 5, sig_start); // t0 = sig_start
    words.push(enc_sw(5, 10, 0)); // a0
    words.push(enc_sw(5, 11, 4)); // a1
    words.push(enc_sw(5, 2, 8)); // sp
    words.push(enc_sw(5, 1, 12)); // ra
    for (i, &r) in CALLEE_SAVED_REGS.iter().enumerate() {
        words.push(enc_sw(5, r as u32, 16 + (i as i32) * 4));
    }
    let stop_pc = BASE_VADDR + HARNESS_OFF + (words.len() as u32) * 4;
    words.push(enc_jal(0, 0)); // halt loop

    for (i, &w) in words.iter().enumerate() {
        let p = HARNESS_OFF as usize + i * 4;
        image[p..p + 4].copy_from_slice(&w.to_le_bytes());
    }

    let elf_bytes = build_sail_exec_elf32(
        BASE_VADDR,
        BASE_VADDR + HARNESS_OFF,
        &image,
        sig_start,
        sig_end,
    );

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-v2-sail-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let elf_path = tmp_dir.join("test.elf");
    let sig_path = tmp_dir.join("sig.txt");
    let trace_path = tmp_dir.join("trace.txt");
    std::fs::write(&elf_path, &elf_bytes).unwrap();

    let out = Command::new(sail_sim_path())
        .args([
            "--rv32",
            "--stop-at-pc",
            &format!("0x{stop_pc:08x}"),
            "--inst-limit",
            "500000",
            "--test-signature",
            sig_path.to_str().unwrap(),
            "--signature-granularity",
            "4",
            "--trace-exception",
            "--trace-output",
            trace_path.to_str().unwrap(),
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke sail_riscv_sim");

    let trace = std::fs::read_to_string(&trace_path).unwrap_or_default();
    let sig_txt = std::fs::read_to_string(&sig_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        out.status.success(),
        "Sail RISC-V failed: status={:?}\nstdout={}\nstderr={}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        trace.trim().is_empty(),
        "Sail RISC-V raised unexpected exception(s):\n{trace}"
    );

    let sig_words: Vec<u32> = sig_txt
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| u32::from_str_radix(l.trim(), 16).unwrap())
        .collect();
    assert!(sig_words.len() >= 16);
    assert_eq!(sig_words[2], BASE_VADDR + STACK_TOP_OFF, "Sail: sp mismatch");
    assert_eq!(sig_words[3], expected_ra, "Sail: ra mismatch");
    for (i, &r) in CALLEE_SAVED_REGS.iter().enumerate() {
        assert_eq!(
            sig_words[4 + i],
            sentinel_for_reg(r),
            "Sail: callee-saved x{r} clobbered"
        );
    }

    let f = &m.functions[func_idx];
    let ret_val = if f.ret_ty.is_64() {
        (sig_words[0] as u64) | ((sig_words[1] as u64) << 32)
    } else {
        magnetite_ir_v2::mask_val(f.ret_ty, sig_words[0] as u64)
    };
    let mut final_mem = Vec::new();
    if m.mem_size > 0 {
        for &w in &sig_words[16..] {
            final_mem.extend_from_slice(&w.to_le_bytes());
        }
        final_mem.truncate(m.mem_size as usize);
    }
    (ret_val, final_mem)
}

fn cross_check_v2(
    m: &ModuleV2,
    func_idx: usize,
    args: &[u64],
    init_mem: &[u8],
    fuel: u32,
) -> (VerifiedRv32iV2Artifact, usize) {
    let expected = eval_v2_module(m, func_idx as u32, args, init_mem, fuel)
        .expect("reference eval_v2_module must succeed");
    let art = compile_v2_verified(m).expect("verified v2 pipeline (Gate 1 + Gate 2) must pass");
    validate_disassembly_v2(&art.code_bytes);

    let (rrs_val, rrs_mem, rrs_steps) = run_v2_on_rrs(m, &art, func_idx, args, init_mem);
    let (sail_val, sail_mem) = run_v2_on_sail(m, &art, func_idx, args, init_mem);

    assert_eq!(rrs_val, expected.value, "rrs-lib return value mismatch");
    assert_eq!(sail_val, expected.value, "Sail RISC-V return value mismatch");
    assert_eq!(rrs_mem, expected.mem, "rrs-lib linear memory mismatch");
    assert_eq!(sail_mem, expected.mem, "Sail RISC-V linear memory mismatch");
    (art, rrs_steps)
}

/// Random programs: both gates accept the optimizing and the baseline generator's output, and
/// the validated code computes what the reference evaluator computes. Every 60th program also
/// runs on Sail.
#[test]
fn random_programs_validate_and_match_reference() {
    for seed in 0..600u64 {
        let mut rng = Rng::new(seed);
        let mem = seed % 2 == 0;
        let lim = Limits {
            mem,
            // A 64-bit argument takes two of the eight argument registers.
            max_params: if mem { 3 } else { 4 },
            max_forwarded: [4, 12, 40][(seed % 3) as usize],
        };
        let (m, param_tys) = random_module(&mut rng, lim);
        assert!(validate_v2_module(&m), "seed {seed}: invalid random module");
        let init_mem: Vec<u8> = (0..m.mem_size).map(|_| rng.next() as u8).collect();
        let entry = m.entry_func as usize;
        let builds = [
            ("optimized", compile_v2_verified(&m)),
            ("baseline", compile_v2_baseline(&m)),
        ]
        .map(|(kind, r)| r.unwrap_or_else(|e| panic!("seed {seed}: {kind} build failed: {e:?}")));
        for _ in 0..2 {
            let args: Vec<u64> = param_tys
                .iter()
                .map(|&t| magnetite_ir_v2::mask_val(t, rng.interesting()))
                .collect();
            let expected = eval_v2_module(&m, m.entry_func, &args, &init_mem, 200_000)
                .unwrap_or_else(|e| panic!("seed {seed}: reference evaluator failed: {e:?}"));
            for art in &builds {
                let (val, mem_out, _) = run_v2_on_rrs(&m, art, entry, &args, &init_mem);
                assert_eq!(val, expected.value, "seed {seed} {args:?}: rrs-lib return value");
                assert_eq!(mem_out, expected.mem, "seed {seed} {args:?}: rrs-lib linear memory");
            }
            if seed % 60 == 0 {
                let (val, mem_out) = run_v2_on_sail(&m, &builds[0], entry, &args, &init_mem);
                assert_eq!(val, expected.value, "seed {seed} {args:?}: Sail return value");
                assert_eq!(mem_out, expected.mem, "seed {seed} {args:?}: Sail linear memory");
            }
        }
    }
}

#[test]
fn v2_all_18_binops_across_all_8_int_widths_on_sail_and_rrs() {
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
    let sample_pairs: &[(u64, u64)] = &[
        (0, 0),
        (1, 0),
        (0x80, 1),
        (0xFFFF_FFFF_FFFF_FFFF, 1),
        (0x8000_0000_0000_0001, 35),
        (0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210),
        (0x0000_0000_7FFF_FFFF, 0x0000_0000_8000_0000),
    ];

    for ty in tys {
        // Pack all 18 ops as 18 functions in ONE module so Sail runs cleanly & quickly per type!
        let mut funcs = Vec::new();
        for (idx, &op) in ops.iter().enumerate() {
            let ret_ty = op.result_ty(ty);
            funcs.push(FunctionV2 {
                name: format!("op_{idx}").into_bytes(),
                value_types: vec![ty, ty, ret_ty],
                param_count: 2,
                ret_ty,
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
            });
        }
        let m = ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: 0,
            mem_size: 0,
            entry_func: 0,
            functions: funcs,
        };
        let art = compile_v2_verified(&m).expect("all-ops module must pass Gate 1 + Gate 2");
        validate_disassembly_v2(&art.code_bytes);

        for (fi, &op) in ops.iter().enumerate() {
            for &(a, b) in sample_pairs {
                let exp = eval_v2_module(&m, fi as u32, &[a, b], &[], 10).unwrap();
                let (rrs_v, _, _) = run_v2_on_rrs(&m, &art, fi, &[a, b], &[]);
                assert_eq!(
                    rrs_v, exp.value,
                    "rrs mismatch for ty={ty:?} op={op:?} a=0x{a:x} b=0x{b:x}"
                );
            }
            // Also cross-check on official Sail RISC-V v0.17 for critical edge input
            let (a, b) = (0x8000_0000_0000_0001u64, 35u64);
            let exp = eval_v2_module(&m, fi as u32, &[a, b], &[], 10).unwrap();
            let (sail_v, _) = run_v2_on_sail(&m, &art, fi, &[a, b], &[]);
            assert_eq!(
                sail_v, exp.value,
                "Sail mismatch for ty={ty:?} op={op:?} a=0x{a:x} b=0x{b:x}"
            );
        }
    }
}

#[test]
fn v2_recursive_fibonacci_and_loop_gcd_on_sail_and_rrs() {
    // Function 0: recursive fib(n: u32) -> u32
    let fib = FunctionV2 {
        name: b"fib".to_vec(),
        value_types: vec![
            IntTy::U32, // 0: n
            IntTy::U32, // 1: 2
            IntTy::U32, // 2: n < 2
            IntTy::U32, // 3: base n
            IntTy::U32, // 4: rec n
            IntTy::U32, // 5: 1
            IntTy::U32, // 6: n - 1
            IntTy::U32, // 7: fib(n - 1)
            IntTy::U32, // 8: 2
            IntTy::U32, // 9: n - 2
            IntTy::U32, // 10: fib(n - 2)
            IntTy::U32, // 11: sum
        ],
        param_count: 1,
        ret_ty: IntTy::U32,
        blocks: vec![
            BlockV2 {
                params: vec![0],
                instrs: vec![
                    InstrV2::Const { dst: 1, ty: IntTy::U32, val: 2 },
                    InstrV2::Binary { dst: 2, op: BinOpV2::LtU, op_ty: IntTy::U32, lhs: 0, rhs: 1 },
                ],
                term: TermV2::BrIf {
                    cond: 2,
                    then_target: 1,
                    then_args: vec![0],
                    else_target: 2,
                    else_args: vec![0],
                },
            },
            BlockV2 {
                params: vec![3],
                instrs: vec![],
                term: TermV2::Return { val: 3 },
            },
            BlockV2 {
                params: vec![4],
                instrs: vec![
                    InstrV2::Const { dst: 5, ty: IntTy::U32, val: 1 },
                    InstrV2::Binary { dst: 6, op: BinOpV2::Sub, op_ty: IntTy::U32, lhs: 4, rhs: 5 },
                    InstrV2::Call { dst: 7, callee: 0, args: vec![6] },
                    InstrV2::Const { dst: 8, ty: IntTy::U32, val: 2 },
                    InstrV2::Binary { dst: 9, op: BinOpV2::Sub, op_ty: IntTy::U32, lhs: 4, rhs: 8 },
                    InstrV2::Call { dst: 10, callee: 0, args: vec![9] },
                    InstrV2::Binary { dst: 11, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 7, rhs: 10 },
                ],
                term: TermV2::Return { val: 11 },
            },
        ],
    };

    let m = ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags: 0,
        mem_size: 0,
        entry_func: 0,
        functions: vec![fib],
    };

    let base = compile_v2_baseline(&m).unwrap();
    let (opt, opt_steps) = cross_check_v2(&m, 0, &[10], &[], 5000);
    let (base_val, _, base_steps) = run_v2_on_rrs(&m, &base, 0, &[10], &[]);
    assert_eq!(base_val, 55);
    assert!(
        opt.stats.rv32i_instrs < base.stats.rv32i_instrs,
        "code size: opt={} instrs vs base={} instrs",
        opt.stats.rv32i_instrs,
        base.stats.rv32i_instrs
    );
    assert!(
        opt_steps < base_steps,
        "dynamic instructions: opt={opt_steps} vs base={base_steps}"
    );
    eprintln!(
        "fib(10): code size {} -> {} bytes ({:.1}% smaller), dynamic steps {} -> {}",
        base.stats.rv32i_bytes,
        opt.stats.rv32i_bytes,
        100.0 * (1.0 - opt.stats.rv32i_bytes as f64 / base.stats.rv32i_bytes as f64),
        base_steps,
        opt_steps
    );
}

#[test]
fn v2_linear_memory_loop_checksum_and_64bit_casts_on_sail_and_rrs() {
    // Helper mix(acc: u32, b: u8) -> u32
    let mix = FunctionV2 {
        name: b"mix".to_vec(),
        value_types: vec![
            IntTy::U32, // 0: acc
            IntTy::U8,  // 1: b
            IntTy::U32, // 2: zext b
            IntTy::U32, // 3: acc ^ zext b
            IntTy::U32, // 4: 5
            IntTy::U32, // 5: x << 5
            IntTy::U32, // 6: 3
            IntTy::U32, // 7: x >> 3
            IntTy::U32, // 8: (x << 5) + (x >> 3)
            IntTy::U32, // 9: 0x9E37_79B9
            IntTy::U32, // 10: res
        ],
        param_count: 2,
        ret_ty: IntTy::U32,
        blocks: vec![BlockV2 {
            params: vec![0, 1],
            instrs: vec![
                InstrV2::Cast { dst: 2, op: CastOp::ZExt, src_ty: IntTy::U8, dst_ty: IntTy::U32, src: 1 },
                InstrV2::Binary { dst: 3, op: BinOpV2::Xor, op_ty: IntTy::U32, lhs: 0, rhs: 2 },
                InstrV2::Const { dst: 4, ty: IntTy::U32, val: 5 },
                InstrV2::Binary { dst: 5, op: BinOpV2::Shl, op_ty: IntTy::U32, lhs: 3, rhs: 4 },
                InstrV2::Const { dst: 6, ty: IntTy::U32, val: 3 },
                InstrV2::Binary { dst: 7, op: BinOpV2::ShrU, op_ty: IntTy::U32, lhs: 3, rhs: 6 },
                InstrV2::Binary { dst: 8, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 5, rhs: 7 },
                InstrV2::Const { dst: 9, ty: IntTy::U32, val: 0x9E37_79B9 },
                InstrV2::Binary { dst: 10, op: BinOpV2::Xor, op_ty: IntTy::U32, lhs: 8, rhs: 9 },
            ],
            term: TermV2::Return { val: 10 },
        }],
    };

    // checksum(len: u32) -> u32: loops over mem[0..len], updates mem[i] = mix(acc, mem[i]) as u8
    let checksum = FunctionV2 {
        name: b"checksum".to_vec(),
        value_types: vec![
            IntTy::U32, // 0: len
            IntTy::U32, // 1: init acc
            IntTy::U32, // 2: init i = 0
            IntTy::U32, // 3: loop len
            IntTy::U32, // 4: loop acc
            IntTy::U32, // 5: loop i
            IntTy::U32, // 6: i < len
            IntTy::U32, // 7: body len
            IntTy::U32, // 8: body acc
            IntTy::U32, // 9: body i
            IntTy::U8,  // 10: b = load u8 mem[i]
            IntTy::U32, // 11: acc2 = mix(acc, b)
            IntTy::U8,  // 12: trunc u8 acc2
            IntTy::U32, // 13: 1
            IntTy::U32, // 14: i + 1
            IntTy::U32, // 15: done acc
        ],
        param_count: 1,
        ret_ty: IntTy::U32,
        blocks: vec![
            BlockV2 {
                params: vec![0],
                instrs: vec![
                    InstrV2::Const { dst: 1, ty: IntTy::U32, val: 0x1234_5678 },
                    InstrV2::Const { dst: 2, ty: IntTy::U32, val: 0 },
                ],
                term: TermV2::Jump {
                    target: 1,
                    args: vec![0, 1, 2],
                },
            },
            BlockV2 {
                params: vec![3, 4, 5],
                instrs: vec![InstrV2::Binary {
                    dst: 6,
                    op: BinOpV2::LtU,
                    op_ty: IntTy::U32,
                    lhs: 5,
                    rhs: 3,
                }],
                term: TermV2::BrIf {
                    cond: 6,
                    then_target: 2,
                    then_args: vec![3, 4, 5],
                    else_target: 3,
                    else_args: vec![4],
                },
            },
            BlockV2 {
                params: vec![7, 8, 9],
                instrs: vec![
                    InstrV2::Load {
                        dst: 10,
                        width: MemWidth::Byte,
                        signed: false,
                        dst_ty: IntTy::U8,
                        addr: 9,
                    },
                    InstrV2::Call {
                        dst: 11,
                        callee: 0,
                        args: vec![8, 10],
                    },
                    InstrV2::Cast {
                        dst: 12,
                        op: CastOp::Trunc,
                        src_ty: IntTy::U32,
                        dst_ty: IntTy::U8,
                        src: 11,
                    },
                    InstrV2::Store {
                        width: MemWidth::Byte,
                        addr: 9,
                        val: 12,
                    },
                    InstrV2::Const { dst: 13, ty: IntTy::U32, val: 1 },
                    InstrV2::Binary {
                        dst: 14,
                        op: BinOpV2::Add,
                        op_ty: IntTy::U32,
                        lhs: 9,
                        rhs: 13,
                    },
                ],
                term: TermV2::Jump {
                    target: 1,
                    args: vec![7, 11, 14],
                },
            },
            BlockV2 {
                params: vec![15],
                instrs: vec![],
                term: TermV2::Return { val: 15 },
            },
        ],
    };

    let m = ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags: 0,
        mem_size: 32,
        entry_func: 1,
        functions: vec![mix, checksum],
    };
    let init_mem: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
    let (art, steps) = cross_check_v2(&m, 1, &[24], &init_mem, 500);
    let base = compile_v2_baseline(&m).unwrap();
    let (_, _, base_steps) = run_v2_on_rrs(&m, &base, 1, &[24], &init_mem);
    assert!(art.stats.rv32i_bytes < base.stats.rv32i_bytes);
    assert!(steps < base_steps);
    eprintln!(
        "checksum(24 bytes): code size {} -> {} bytes, dynamic steps {} -> {}",
        base.stats.rv32i_bytes, art.stats.rv32i_bytes, base_steps, steps
    );
}

fn parse_cert_u8_bytes(cert_src: &str) -> Vec<u8> {
    let start = cert_src
        .find("def certArtifactBytes : List UInt8 := [")
        .expect("certArtifactBytes def missing");
    let rest = &cert_src[start..];
    let open = rest.find('[').unwrap() + 1;
    let close = rest[open..].find(']').unwrap() + open;
    let body = &rest[open..close];
    body.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|tok| {
            let hex = tok
                .strip_prefix("0x")
                .unwrap_or_else(|| panic!("expected 0x byte literal, got {tok}"));
            u8::from_str_radix(hex, 16).expect("valid hex byte")
        })
        .collect()
}

fn parse_cert_nat_def(cert_src: &str, name: &str) -> u32 {
    let prefix = format!("def {name} : Nat := ");
    for line in cert_src.lines() {
        if let Some(rest) = line.trim().strip_prefix(&prefix) {
            return rest
                .trim()
                .parse::<u32>()
                .unwrap_or_else(|e| panic!("failed to parse {name} = '{rest}': {e}"));
        }
    }
    panic!("certificate definition `{name}` not found");
}

fn parse_cert_plan_entry_indices(cert_src: &str) -> Vec<u32> {
    let start = cert_src
        .find("def certPlan : Rv32iPlan :=")
        .expect("certPlan def missing");
    let end = cert_src[start..]
        .find("def certArtifactBytes")
        .expect("certArtifactBytes after certPlan");
    let plan_src = &cert_src[start..start + end];
    let mut out = Vec::new();
    for line in plan_src.lines() {
        if let Some(pos) = line.find("entryIdx :=") {
            let after = line[pos + "entryIdx :=".len()..].trim();
            let num_str = after.trim_end_matches(',').trim();
            out.push(
                num_str
                    .parse::<u32>()
                    .unwrap_or_else(|e| panic!("bad entryIdx '{num_str}': {e}")),
            );
        }
    }
    out
}

/// Independently parse a committed RV32I `ET_REL` ELF32 file with `object::read::elf::ElfFile32`
/// and cross-check header fields, `.text` bytes, `certArtifactBytes`, and every global `STT_FUNC`
/// symbol's `st_value` against the Lean certificate's `certPlan` `entryIdx * 4` and `certEntryIdx * 4`.
fn verify_committed_v2_elf_and_cert(
    name: &str,
    m: &ModuleV2,
    cert_rel_path: &str,
    expected_stack_bound_substr: &str,
) -> Vec<u8> {
    use magnetite_cli::elf32::REL_TEXT_FILE_OFFSET;
    use object::elf;
    use object::read::elf::{ElfFile32, FileHeader};
    use object::{LittleEndian, Object, ObjectSection, ObjectSymbol, SymbolKind, SymbolSection};
    use std::path::Path;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let committed_bin =
        std::fs::read(repo_root.join(format!("artifacts/{name}.rv32i.v2.bin"))).unwrap();
    let committed_elf =
        std::fs::read(repo_root.join(format!("artifacts/{name}.rv32i.v2.elf"))).unwrap();
    let committed_manifest =
        std::fs::read_to_string(repo_root.join(format!("artifacts/{name}.rv32i.v2.manifest.json")))
            .unwrap();
    let committed_cert = std::fs::read_to_string(repo_root.join(cert_rel_path)).unwrap();

    // 1. Fresh verified pipeline matches committed .bin and Lean certArtifactBytes byte-for-byte.
    let art = compile_v2_verified(m).unwrap_or_else(|e| panic!("{name} must pass Gate 1+2: {e:?}"));
    assert_eq!(committed_bin, art.code_bytes, "{name} .bin mismatch");
    let cert_bytes = parse_cert_u8_bytes(&committed_cert);
    assert_eq!(
        cert_bytes, committed_bin,
        "{name} Lean certArtifactBytes must match committed .bin byte-for-byte"
    );
    assert!(
        committed_manifest.contains(expected_stack_bound_substr),
        "{name} manifest missing expected stack_bound `{expected_stack_bound_substr}`:\n{committed_manifest}"
    );

    // 2. Independent ELF32 parsing via `object` crate (zero reliance on our own ELF encoder).
    let elf_file = ElfFile32::<LittleEndian>::parse(committed_elf.as_slice())
        .unwrap_or_else(|e| panic!("{name}: object ELF32 parse failed: {e}"));
    let hdr = elf_file.elf_header();
    assert_eq!(hdr.e_type(LittleEndian), elf::ET_REL, "{name}: expected ET_REL");
    assert_eq!(
        hdr.e_machine(LittleEndian),
        elf::EM_RISCV,
        "{name}: expected EM_RISCV"
    );
    assert_eq!(hdr.e_entry(LittleEndian), 0, "{name}: ET_REL e_entry must be 0");

    let text_sec = elf_file
        .section_by_name(".text")
        .unwrap_or_else(|| panic!("{name}: missing .text section"));
    let text_data = text_sec.data().expect("read .text data");
    assert_eq!(
        text_data,
        committed_bin.as_slice(),
        "{name}: ELF .text section bytes must equal committed .bin verbatim"
    );
    assert_eq!(
        &committed_elf[REL_TEXT_FILE_OFFSET..REL_TEXT_FILE_OFFSET + committed_bin.len()],
        committed_bin.as_slice()
    );

    // 3. Parse every entryIdx from the Lean certificate's certPlan + certEntryFunc/certEntryIdx.
    let cert_entry_func = parse_cert_nat_def(&committed_cert, "certEntryFunc") as usize;
    let cert_entry_idx = parse_cert_nat_def(&committed_cert, "certEntryIdx");
    let cert_plan_entries = parse_cert_plan_entry_indices(&committed_cert);
    assert_eq!(cert_entry_func, m.entry_func as usize);
    assert_eq!(cert_plan_entries.len(), m.functions.len());
    assert_eq!(cert_plan_entries[cert_entry_func], cert_entry_idx);

    // 4. Inspect EVERY global function symbol in `.symtab` via `object` (exact symbol list, no substring hacks).
    let mut elf_func_syms: Vec<(String, u64, u64)> = Vec::new();
    for sym in elf_file.symbols() {
        let raw = sym.elf_symbol();
        if raw.st_bind() == elf::STB_GLOBAL && raw.st_type() == elf::STT_FUNC {
            assert_eq!(sym.kind(), SymbolKind::Text);
            assert!(sym.is_global());
            let sym_name = sym.name().expect("valid UTF-8 symbol name").to_string();
            assert_eq!(
                sym.section(),
                SymbolSection::Section(text_sec.index()),
                "{name}: symbol `{sym_name}` must be bound to .text"
            );
            elf_func_syms.push((sym_name, sym.address(), sym.size()));
        }
    }

    assert_eq!(
        elf_func_syms.len(),
        m.functions.len(),
        "{name}: expected exact {} global STT_FUNC symbols in .symtab, found {:?}",
        m.functions.len(),
        elf_func_syms
    );

    for (idx, ((f, &plan_entry_idx), (sym_name, sym_addr, sym_size))) in m
        .functions
        .iter()
        .zip(cert_plan_entries.iter())
        .zip(elf_func_syms.iter())
        .enumerate()
    {
        let expected_name = std::str::from_utf8(&f.name).expect("ASCII fn name");
        assert_eq!(
            sym_name, expected_name,
            "{name}: symbol #{idx} name mismatch"
        );
        let expected_offset = (plan_entry_idx as u64) * 4;
        assert_eq!(
            *sym_addr, expected_offset,
            "{name}: ELF symbol `{sym_name}` st_value ({sym_addr}) != cert entryIdx*4 ({expected_offset})"
        );
        if idx == cert_entry_func {
            assert_eq!(
                *sym_addr,
                (cert_entry_idx as u64) * 4,
                "{name}: entry symbol `{sym_name}` st_value != certEntryIdx*4"
            );
        }
        assert!(*sym_size > 0, "{name}: symbol `{sym_name}` has zero size");
        assert!(
            (*sym_addr as usize) + (*sym_size as usize) <= committed_bin.len(),
            "{name}: symbol `{sym_name}` exceeds .text bounds"
        );
    }

    committed_bin
}

#[test]
fn committed_rv32i_v2_artifacts_elf_symbols_certs_and_both_engines() {
    use magnetite_cli::examples_v2::{fib_rec, gcd_plus_one, u64_mem_mix};

    // 1. gcd_plus_one: multi-function loop, acyclic static cert (32 bytes)
    let m_gcd = gcd_plus_one();
    let bin_gcd = verify_committed_v2_elf_and_cert(
        "gcd_plus_one",
        &m_gcd,
        "lean/Magnetite/Certificates/SampleRv32iV2Cert.lean",
        "\"stack_bound\": \"static\"",
    );
    for &(a, b, expected) in &[
        (1071u64, 462u64, 22u64),
        (48, 18, 7),
        (17, 13, 2),
        (9, 0, 10),
        (270, 192, 7),
    ] {
        let (checked_art, _) = cross_check_v2(&m_gcd, 1, &[a, b], &[], 200);
        assert_eq!(checked_art.code_bytes, bin_gcd);
        let ev = eval_v2_module(&m_gcd, 1, &[a, b], &[], 200).unwrap();
        assert_eq!(ev.value, expected);
    }

    // 2. u64_mem_mix: linear memory + 64-bit arithmetic/shifts/casts, acyclic static cert (32 bytes)
    let m_mem = u64_mem_mix();
    let bin_mem = verify_committed_v2_elf_and_cert(
        "u64_mem_mix",
        &m_mem,
        "lean/Magnetite/Certificates/SampleRv32iV2MemCert.lean",
        "\"stack_bound\": \"static\"",
    );
    let init_mem: Vec<u8> = vec![
        0x78, 0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB, 0x90, // u64 LE at offset 0
        0xFE, // i8 = -2 at offset 8 (tests sign-extension to i64)
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
    ];
    for &(a, sh) in &[
        (0x0000_0001_0000_0005u64, 3u64),
        (0xFFFF_FFFF_FFFF_FFFFu64, 17u64),
        (0x1234_5678_9ABC_DEF0u64, 63u64),
    ] {
        let (checked_art, _) = cross_check_v2(&m_mem, 0, &[a, sh], &init_mem, 200);
        assert_eq!(checked_art.code_bytes, bin_mem);
    }

    // 3. fib_rec: recursive self-calls, depth-parameterised conditional cert (`call-depth × 16 bytes`)
    let m_fib = fib_rec();
    let bin_fib = verify_committed_v2_elf_and_cert(
        "fib_rec",
        &m_fib,
        "lean/Magnetite/Certificates/SampleRv32iV2RecCert.lean",
        "\"stack_bound\": \"call-depth × 16 bytes\"",
    );
    for &(n, expected) in &[(0u64, 0u64), (1, 1), (5, 5), (8, 21), (10, 55)] {
        let (checked_art, _) = cross_check_v2(&m_fib, 0, &[n], &[], 2000);
        assert_eq!(checked_art.code_bytes, bin_fib);
        let ev = eval_v2_module(&m_fib, 0, &[n], &[], 2000).unwrap();
        assert_eq!(ev.value, expected);
    }
}

// ============================================================================
// Standalone Bootable RV32I Flat Images — Zero-Harness Reset-to-Halt Boot Tests
// ============================================================================

struct BasedRecordingRam {
    base_addr: u32,
    data: Vec<u8>,
    writes: Vec<(u32, usize)>,
}

impl BasedRecordingRam {
    fn new_with_canaries(base_addr: u32, size: usize) -> Self {
        Self {
            base_addr,
            data: (0..size as u32)
                .map(|i| canary_byte(base_addr.wrapping_add(i)))
                .collect(),
            writes: Vec::new(),
        }
    }

    fn load_bytes_untracked(&mut self, addr: u32, bytes: &[u8]) {
        let off = addr
            .checked_sub(self.base_addr)
            .expect("address below RAM base") as usize;
        self.data[off..off + bytes.len()].copy_from_slice(bytes);
    }

    fn slice(&self, addr: u32, len: usize) -> &[u8] {
        let off = addr
            .checked_sub(self.base_addr)
            .expect("address below RAM base") as usize;
        &self.data[off..off + len]
    }
}

impl Memory for BasedRecordingRam {
    fn read_mem(&mut self, addr: u32, size: MemAccessSize) -> Option<u32> {
        let width = match size {
            MemAccessSize::Byte => 1,
            MemAccessSize::HalfWord => 2,
            MemAccessSize::Word => 4,
        };
        if (addr as usize) % width != 0 {
            return None;
        }
        let off = addr.checked_sub(self.base_addr)? as usize;
        if off + width > self.data.len() {
            return None;
        }
        let mut buf = [0u8; 4];
        buf[..width].copy_from_slice(&self.data[off..off + width]);
        Some(u32::from_le_bytes(buf))
    }

    fn write_mem(&mut self, addr: u32, size: MemAccessSize, store_data: u32) -> bool {
        let width = match size {
            MemAccessSize::Byte => 1,
            MemAccessSize::HalfWord => 2,
            MemAccessSize::Word => 4,
        };
        if (addr as usize) % width != 0 {
            return false;
        }
        let Some(off) = addr.checked_sub(self.base_addr).map(|x| x as usize) else {
            return false;
        };
        if off + width > self.data.len() {
            return false;
        }
        let bytes = store_data.to_le_bytes();
        self.data[off..off + width].copy_from_slice(&bytes[..width]);
        self.writes.push((addr, width));
        true
    }
}

fn flatten_entry_args_le(m: &ModuleV2, args: &[u64]) -> Vec<u8> {
    let f = &m.functions[m.entry_func as usize];
    let mut out = Vec::new();
    for (&p, &val) in f.blocks[0].params.iter().zip(args.iter()) {
        let ty = f.value_types[p as usize];
        let masked = magnetite_ir_v2::mask_val(ty, val);
        out.extend_from_slice(&(masked as u32).to_le_bytes());
        if ty.is_64() {
            out.extend_from_slice(&((masked >> 32) as u32).to_le_bytes());
        }
    }
    out
}

/// Boot a standalone flat image on `rrs-lib` directly from `pc = cfg.image_base` with ZERO
/// register setup (in fact, every GPR `x1..x31` is pre-filled with non-zero reset garbage!).
fn boot_image_on_rrs(
    m: &ModuleV2,
    cfg: magnetite_v2_validator::BootImageConfig,
    image_bytes: &[u8],
    halt_offset: u32,
    args: &[u64],
    init_mem: &[u8],
) -> (u64, Vec<u8>, usize) {
    const RAM_SIZE: usize = 0xC000;
    let halt_pc = cfg.image_base.wrapping_add(halt_offset);
    let args_bytes = flatten_entry_args_le(m, args);

    let mut ram = BasedRecordingRam::new_with_canaries(cfg.image_base, RAM_SIZE);
    ram.load_bytes_untracked(cfg.image_base, image_bytes);
    if !args_bytes.is_empty() {
        ram.load_bytes_untracked(cfg.args_base, &args_bytes);
    }
    if m.mem_size > 0 {
        ram.load_bytes_untracked(cfg.mem_base, init_mem);
    }

    // Zero register setup beyond pc = cfg.image_base; deliberately fill x1..x31 with garbage.
    let mut hart = HartState::new();
    hart.pc = cfg.image_base;
    for r in 1..32 {
        hart.registers[r] = 0xDEAD_0000u32 | (r as u32);
    }

    let mut steps = 0usize;
    let max_steps = 200_000usize;
    while hart.pc != halt_pc {
        assert!(
            steps < max_steps,
            "rrs-lib boot exceeded step limit at pc=0x{:08X}",
            hart.pc
        );
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step()
            .unwrap_or_else(|e| panic!("rrs-lib boot trapped at pc=0x{:08X}: {e:?}", hart.pc));
        steps += 1;
    }

    let parked_regs = hart.registers;
    let writes_at_halt = ram.writes.len();
    // Verify `jal x0, 0` parks cleanly at halt_pc forever without mutating regs or memory.
    for _ in 0..3 {
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step().expect("halt jal x0, 0 must never trap");
        assert_eq!(hart.pc, halt_pc, "halt instruction must park at halt_pc");
        assert_eq!(hart.registers, parked_regs, "halt must not modify registers");
        assert_eq!(ram.writes.len(), writes_at_halt, "halt must not write memory");
    }

    assert_eq!(hart.registers[0], 0);
    assert_eq!(hart.registers[1], halt_pc, "rrs-lib boot: ra != halt_pc");
    assert_eq!(
        hart.registers[2], cfg.stack_top,
        "rrs-lib boot: sp != stack_top"
    );

    let stack_low = cfg.stack_top - cfg.stack_budget;
    let mem_end = cfg.mem_base + m.mem_size;
    for &(addr, width) in &ram.writes {
        for b in 0..width as u32 {
            let ba = addr + b;
            let in_stack = ba >= stack_low && ba < cfg.stack_top;
            let in_mem = m.mem_size > 0 && ba >= cfg.mem_base && ba < mem_end;
            assert!(
                in_stack || in_mem,
                "rrs-lib boot: illegal write at 0x{ba:08X} outside stack/linear-mem"
            );
        }
    }

    assert_eq!(
        ram.slice(cfg.image_base, image_bytes.len()),
        image_bytes,
        "rrs-lib boot: flat image modified in RAM"
    );
    if !args_bytes.is_empty() {
        assert_eq!(
            ram.slice(cfg.args_base, args_bytes.len()),
            args_bytes.as_slice(),
            "rrs-lib boot: args block modified in RAM"
        );
    }

    let f = &m.functions[m.entry_func as usize];
    let ret_val = if f.ret_ty.is_64() {
        (hart.registers[10] as u64) | ((hart.registers[11] as u64) << 32)
    } else {
        magnetite_ir_v2::mask_val(f.ret_ty, hart.registers[10] as u64)
    };
    let final_mem = if m.mem_size > 0 {
        ram.slice(cfg.mem_base, m.mem_size as usize).to_vec()
    } else {
        Vec::new()
    };
    (ret_val, final_mem, steps)
}

/// Boot a standalone flat image on pinned official Sail RISC-V v0.17 (`sail_riscv_sim --rv32`)
/// directly from `e_entry = cfg.image_base` with ZERO test-harness instructions in RAM.
fn boot_image_on_sail(
    m: &ModuleV2,
    cfg: magnetite_v2_validator::BootImageConfig,
    image_bytes: &[u8],
    halt_offset: u32,
    args: &[u64],
    init_mem: &[u8],
) -> (u64, Vec<u8>) {
    const RAM_SIZE: usize = 0xC000;
    let halt_pc = cfg.image_base.wrapping_add(halt_offset);
    let args_bytes = flatten_entry_args_le(m, args);

    let mut ram = vec![0u8; RAM_SIZE];
    ram[0..image_bytes.len()].copy_from_slice(image_bytes);
    let args_off = (cfg.args_base - cfg.image_base) as usize;
    if !args_bytes.is_empty() {
        ram[args_off..args_off + args_bytes.len()].copy_from_slice(&args_bytes);
    }
    let mem_off = (cfg.mem_base - cfg.image_base) as usize;
    if m.mem_size > 0 {
        ram[mem_off..mem_off + init_mem.len()].copy_from_slice(init_mem);
    }

    let mem_aligned = ((m.mem_size + 3) / 4) * 4;
    let sig_start = cfg.image_base;
    let sig_end = cfg.mem_base + mem_aligned.max(4);
    let elf_bytes = build_sail_exec_elf32(
        cfg.image_base,
        cfg.image_base, // e_entry = image_base (zero harness instructions!)
        &ram,
        sig_start,
        sig_end,
    );

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-v2-boot-sail-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let elf_path = tmp_dir.join("boot.elf");
    let sig_path = tmp_dir.join("sig.txt");
    let trace_path = tmp_dir.join("trace.txt");
    std::fs::write(&elf_path, &elf_bytes).unwrap();

    let out = Command::new(sail_sim_path())
        .args([
            "--rv32",
            "--stop-at-pc",
            &format!("0x{halt_pc:08x}"),
            "--inst-limit",
            "500000",
            "--test-signature",
            sig_path.to_str().unwrap(),
            "--signature-granularity",
            "4",
            "--trace-gpr",
            "--trace-exception",
            "--trace-output",
            trace_path.to_str().unwrap(),
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke sail_riscv_sim");

    let trace = std::fs::read_to_string(&trace_path).unwrap_or_default();
    let sig_txt = std::fs::read_to_string(&sig_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        out.status.success(),
        "Sail boot failed: status={:?}\nstdout={}\nstderr={}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Every trace line must be a GPR write `x<N> <- 0xHHHHHHHH`; any exception line fails.
    let mut regs = [0u32; 32];
    let mut gpr_writes = 0usize;
    for raw_line in trace.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once(" <- ") else {
            panic!("Sail boot raised unexpected exception / non-GPR trace line:\n{line}\nFull trace:\n{trace}");
        };
        let Some(reg_str) = lhs.strip_prefix('x') else {
            panic!("Sail boot unexpected trace LHS:\n{line}");
        };
        let reg_idx: usize = reg_str
            .parse()
            .unwrap_or_else(|_| panic!("invalid reg index in Sail trace: {line}"));
        let hex_str = rhs
            .strip_prefix("0x")
            .unwrap_or_else(|| panic!("invalid hex value in Sail trace: {line}"));
        let val = u32::from_str_radix(hex_str, 16)
            .unwrap_or_else(|_| panic!("invalid hex digits in Sail trace: {line}"));
        if reg_idx != 0 {
            regs[reg_idx] = val;
        }
        gpr_writes += 1;
    }
    assert!(gpr_writes > 0, "Sail boot executed zero GPR writes");
    assert_eq!(regs[2], cfg.stack_top, "Sail boot: sp != stack_top");
    assert_eq!(regs[1], halt_pc, "Sail boot: ra != halt_pc");

    // Reconstruct RAM bytes from `--test-signature` to verify image, args, and linear memory.
    let mut sig_bytes = Vec::new();
    for line in sig_txt.lines() {
        let t = line.trim();
        if !t.is_empty() {
            let w = u32::from_str_radix(t, 16).unwrap();
            sig_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    assert!(sig_bytes.len() >= mem_off + m.mem_size as usize);
    assert_eq!(
        &sig_bytes[0..image_bytes.len()],
        image_bytes,
        "Sail boot: flat image bytes modified in RAM"
    );
    if !args_bytes.is_empty() {
        assert_eq!(
            &sig_bytes[args_off..args_off + args_bytes.len()],
            args_bytes.as_slice(),
            "Sail boot: args block modified in RAM"
        );
    }

    let f = &m.functions[m.entry_func as usize];
    let ret_val = if f.ret_ty.is_64() {
        (regs[10] as u64) | ((regs[11] as u64) << 32)
    } else {
        magnetite_ir_v2::mask_val(f.ret_ty, regs[10] as u64)
    };
    let final_mem = if m.mem_size > 0 {
        sig_bytes[mem_off..mem_off + m.mem_size as usize].to_vec()
    } else {
        Vec::new()
    };
    (ret_val, final_mem)
}

fn parse_cert_hex_byte_list(cert: &str, def_name: &str) -> Vec<u8> {
    let prefix = format!("def {def_name} : List UInt8 := [");
    let start = cert
        .find(&prefix)
        .unwrap_or_else(|| panic!("missing `{prefix}` in certificate"))
        + prefix.len();
    let end = cert[start..]
        .find(']')
        .unwrap_or_else(|| panic!("unterminated byte list for `{def_name}`"));
    cert[start..start + end]
        .split(',')
        .filter_map(|tok| {
            let t = tok.trim();
            if t.is_empty() {
                None
            } else {
                let hex = t
                    .strip_prefix("0x")
                    .unwrap_or_else(|| panic!("expected 0x byte literal, got `{t}`"));
                Some(u8::from_str_radix(hex, 16).unwrap())
            }
        })
        .collect()
}

#[test]
fn committed_bootable_flat_image_boots_from_reset_on_sail_and_rrs() {
    use magnetite_cli::cert_v2::DEFAULT_BOOT_IMAGE_CONFIG;
    use magnetite_cli::examples_v2::gcd_plus_one;
    use magnetite_v2_validator::build_rv32i_v2_boot_image;

    let root = repo_root();
    let committed_img =
        std::fs::read(root.join("artifacts/gcd_plus_one.rv32i.v2.boot.bin"))
            .expect("committed gcd_plus_one boot image");
    let committed_manifest =
        std::fs::read_to_string(root.join("artifacts/gcd_plus_one.rv32i.v2.boot.manifest.json"))
            .expect("committed gcd_plus_one boot manifest");
    let committed_cert =
        std::fs::read_to_string(root.join("lean/Magnetite/Certificates/SampleRv32iV2BootCert.lean"))
            .expect("committed SampleRv32iV2BootCert.lean");

    assert!(committed_manifest.contains("\"schema\": \"magnetite-rv32i-v2-boot-image-manifest-v1\""));
    assert!(committed_manifest.contains("\"halt_offset\": 28"));

    let cert_img_bytes = parse_cert_hex_byte_list(&committed_cert, "certImageBytes");
    let cert_halt_offset = parse_cert_nat_def(&committed_cert, "certHaltOffset");
    assert_eq!(
        cert_img_bytes, committed_img,
        "committed boot .bin must match certImageBytes in SampleRv32iV2BootCert.lean byte-for-byte"
    );

    let m = gcd_plus_one();
    let art = compile_v2_verified(&m).expect("gcd_plus_one compiles");
    let cfg = DEFAULT_BOOT_IMAGE_CONFIG;
    let built = build_rv32i_v2_boot_image(&m, &art.opt_module, &art.opt_cert, &art.plan, &art.code_bytes, cfg)
        .expect("verified boot builder must accept gcd_plus_one");
    assert_eq!(built.image_bytes, committed_img);
    assert_eq!(built.halt_offset, cert_halt_offset);
    assert_eq!(
        &committed_img[built.halt_offset as usize..built.halt_offset as usize + 4],
        &0x0000_006Fu32.to_le_bytes(),
        "halt instruction must be jal x0, 0 (0x0000006F)"
    );
    assert_eq!(
        &committed_img[built.stub_bytes_len as usize..],
        art.code_bytes.as_slice(),
        "flat image must carry verified .text verbatim after startup stub"
    );
    validate_disassembly_v2(&committed_img);

    for &(a, b, expected) in &[
        (1071u64, 462u64, 22u64),
        (48, 18, 7),
        (17, 13, 2),
        (9, 0, 10),
        (270, 192, 7),
    ] {
        let ev = eval_v2_module(&m, m.entry_func, &[a, b], &[], 200).unwrap();
        assert_eq!(ev.value, expected);

        let (rrs_val, rrs_mem, rrs_steps) =
            boot_image_on_rrs(&m, cfg, &committed_img, built.halt_offset, &[a, b], &[]);
        assert_eq!(rrs_val, expected, "rrs-lib boot mismatch for ({a}, {b})");
        assert!(rrs_mem.is_empty());
        assert!(rrs_steps >= 7);

        let (sail_val, sail_mem) =
            boot_image_on_sail(&m, cfg, &committed_img, built.halt_offset, &[a, b], &[]);
        assert_eq!(sail_val, expected, "Sail boot mismatch for ({a}, {b})");
        assert!(sail_mem.is_empty());
    }
}

#[test]
fn bootable_flat_image_u64_linear_memory_boots_from_reset_on_sail_and_rrs() {
    use magnetite_cli::cert_v2::DEFAULT_BOOT_IMAGE_CONFIG;
    use magnetite_cli::examples_v2::u64_mem_mix;
    use magnetite_v2_validator::build_rv32i_v2_boot_image;

    let m = u64_mem_mix();
    let art = compile_v2_verified(&m).expect("u64_mem_mix compiles");
    let cfg = DEFAULT_BOOT_IMAGE_CONFIG;
    let built = build_rv32i_v2_boot_image(&m, &art.opt_module, &art.opt_cert, &art.plan, &art.code_bytes, cfg)
        .expect("verified boot builder must accept u64_mem_mix");
    validate_disassembly_v2(&built.image_bytes);

    let init_mem: Vec<u8> = vec![
        0x78, 0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB, 0x90,
        0xFE,
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
    ];
    for &(a, sh) in &[
        (0x0000_0001_0000_0005u64, 3u64),
        (0xFFFF_FFFF_FFFF_FFFFu64, 17u64),
        (0x1234_5678_9ABC_DEF0u64, 63u64),
    ] {
        let expected = eval_v2_module(&m, m.entry_func, &[a, sh], &init_mem, 200).unwrap();

        let (rrs_val, rrs_mem, _) = boot_image_on_rrs(
            &m,
            cfg,
            &built.image_bytes,
            built.halt_offset,
            &[a, sh],
            &init_mem,
        );
        assert_eq!(rrs_val, expected.value, "rrs-lib boot 64-bit return mismatch");
        assert_eq!(rrs_mem, expected.mem, "rrs-lib boot linear memory mismatch");

        let (sail_val, sail_mem) = boot_image_on_sail(
            &m,
            cfg,
            &built.image_bytes,
            built.halt_offset,
            &[a, sh],
            &init_mem,
        );
        assert_eq!(sail_val, expected.value, "Sail boot 64-bit return mismatch");
        assert_eq!(sail_mem, expected.mem, "Sail boot linear memory mismatch");
    }
}

#[test]
fn boot_image_builder_rejects_invalid_configs_and_recursive_modules() {
    use magnetite_cli::cert_v2::DEFAULT_BOOT_IMAGE_CONFIG;
    use magnetite_cli::examples_v2::{fib_rec, gcd_plus_one, u64_mem_mix};
    use magnetite_v2_validator::{build_rv32i_v2_boot_image, BootImageConfig};

    let m_gcd = gcd_plus_one();
    let art_gcd = compile_v2_verified(&m_gcd).unwrap();
    let ok_cfg = DEFAULT_BOOT_IMAGE_CONFIG;
    assert!(build_rv32i_v2_boot_image(&m_gcd, &art_gcd.opt_module, &art_gcd.opt_cert, &art_gcd.plan, &art_gcd.code_bytes, ok_cfg).is_some());

    // 1. Misaligned regions
    for bad in [
        BootImageConfig { image_base: ok_cfg.image_base + 2, ..ok_cfg },
        BootImageConfig { stack_top: ok_cfg.stack_top + 8, ..ok_cfg },
        BootImageConfig { mem_base: ok_cfg.mem_base + 2, ..ok_cfg },
        BootImageConfig { args_base: ok_cfg.args_base + 2, ..ok_cfg },
    ] {
        assert!(build_rv32i_v2_boot_image(&m_gcd, &art_gcd.opt_module, &art_gcd.opt_cert, &art_gcd.plan, &art_gcd.code_bytes, bad).is_none());
    }

    // 2. Insufficient stack budget (< static_peak_stack = 32) or budget > stack_top
    assert!(build_rv32i_v2_boot_image(
        &m_gcd, &art_gcd.opt_module, &art_gcd.opt_cert, &art_gcd.plan, &art_gcd.code_bytes,
        BootImageConfig { stack_budget: 16, ..ok_cfg }
    ).is_none());
    assert!(build_rv32i_v2_boot_image(
        &m_gcd, &art_gcd.opt_module, &art_gcd.opt_cert, &art_gcd.plan, &art_gcd.code_bytes,
        BootImageConfig { stack_top: 0x100, stack_budget: 0x200, ..ok_cfg }
    ).is_none());

    // 3. Pairwise region overlaps (test with u64_mem_mix so mem_size = 16 > 0)
    let m_mem = u64_mem_mix();
    let art_mem = compile_v2_verified(&m_mem).unwrap();
    for bad in [
        // image overlaps stack
        BootImageConfig { stack_top: ok_cfg.image_base + 0x1000, stack_budget: 0x1000, ..ok_cfg },
        // image overlaps linear memory
        BootImageConfig { mem_base: ok_cfg.image_base + 16, ..ok_cfg },
        // stack overlaps linear memory
        BootImageConfig { mem_base: ok_cfg.stack_top - 16, ..ok_cfg },
        // args overlaps image
        BootImageConfig { args_base: ok_cfg.image_base + 16, ..ok_cfg },
        // args overlaps stack
        BootImageConfig { args_base: ok_cfg.stack_top - 16, ..ok_cfg },
        // args overlaps linear memory
        BootImageConfig { args_base: ok_cfg.mem_base, ..ok_cfg },
        // 32-bit wraparound
        BootImageConfig { image_base: 0xFFFF_FFF0, ..ok_cfg },
        BootImageConfig { mem_base: 0xFFFF_FFF8, ..ok_cfg },
        BootImageConfig { args_base: 0xFFFF_FFFC, ..ok_cfg },
    ] {
        assert!(
            build_rv32i_v2_boot_image(&m_mem, &art_mem.opt_module, &art_mem.opt_cert, &art_mem.plan, &art_mem.code_bytes, bad).is_none(),
            "expected rejection for overlapping/wraparound config {bad:?}"
        );
    }

    // 4. Recursive module rejected fail-closed (no static peak stack bound)
    let m_fib = fib_rec();
    let art_fib = compile_v2_verified(&m_fib).unwrap();
    assert!(build_rv32i_v2_boot_image(&m_fib, &art_fib.opt_module, &art_fib.opt_cert, &art_fib.plan, &art_fib.code_bytes, ok_cfg).is_none());

    // 5. Corrupted .text byte rejected fail-closed
    let mut bad_code = art_gcd.code_bytes.clone();
    bad_code[0] ^= 0x01;
    assert!(build_rv32i_v2_boot_image(&m_gcd, &art_gcd.opt_module, &art_gcd.opt_cert, &art_gcd.plan, &bad_code, ok_cfg).is_none());
}

// ============================================================================
// External Frontend Binary Interchange (--dump-ir / --in-ir),
// Gate 1 Witness-Driven CFG & CSE Negative Tests,
// and Branch Traceability Verification on Sail v0.17 & rrs-lib
// ============================================================================

/// Multi-branch CFG fixture exercising EVERY Gate 1 CFG + CSE optimization and
/// branch-provenance outcome in a single acyclic module:
/// - Block 0 (live entry -> opt 0): intra-block CSE (`(a + b) ^ (b + a)` = 0 via swapped-comm CSE),
///   associative constant reassociation (`(a + 3) + 5`), variable cancellation (`(a + b) - b`),
///   then jumps to Block 1 (constant-folded `BrIf` with `cond = 1`).
/// - Block 1 (folded trampoline / constant-folded `BrIf` -> `ConstantFolded { taken: true }`):
///   `cond = 1`, `BrIf` to Block 2 (then) vs Block 7 (dead unreachable block).
/// - Block 2 (live loop header): `BrIf` (`n == 0` -> Block 5, else Block 3) => `Emitted`.
/// - Block 3 (empty trampoline block jumping to Block 4): folded away via jump threading!
/// - Block 4 (live loop body): `BrIf` (`n > acc` -> Block 6, else Block 6 with same args? No,
///   distinct branches to test both `Emitted` and `SameTargetFolded`!):
///   Block 4 has a `BrIf` (`n & 1` -> Block 6 vs Block 8) => `Emitted`.
/// - Block 5 (live return block): same-target `BrIf` (`a` -> Block 9 [acc] vs Block 9 [acc])
///   => `SameTargetFolded`, jumping to Block 9 (return).
/// - Block 6 (live then-arm): updates `acc = acc + n`, jumps back to Block 2.
/// - Block 7 (unreachable dead block containing a `BrIf`): eliminated => `DeadBlock`.
/// - Block 8 (live else-arm): updates `acc = acc ^ n`, jumps back to Block 2.
/// - Block 9 (live exit block): returns `acc`.
fn build_cfg_opt_and_branch_trace_fixture() -> ModuleV2 {
    let f = FunctionV2 {
        name: b"cfg_trace_mix".to_vec(),
        value_types: vec![
            IntTy::U32, // 0: entry a
            IntTy::U32, // 1: entry n
            IntTy::U32, // 2: a + n
            IntTy::U32, // 3: n + a  (CSE with 2!)
            IntTy::U32, // 4: (a + n) ^ (n + a) = 0
            IntTy::U32, // 5: 3
            IntTy::U32, // 6: a + 3
            IntTy::U32, // 7: 5
            IntTy::U32, // 8: (a + 3) + 5  (reassoc -> a + 8)
            IntTy::U32, // 9: (a + n) - n  (var cancel -> a)
            IntTy::U32, // 10: ((a + 8) + 0) ^ a  (= (a + 8) ^ a)
            IntTy::U32, // 11: 1 (const cond for folded BrIf)
            // Block 1 params (const-folded BrIf)
            IntTy::U32, // 12: b1 acc
            IntTy::U32, // 13: b1 n
            IntTy::U32, // 14: b1 const 1
            // Block 2 params (loop header)
            IntTy::U32, // 15: b2 acc
            IntTy::U32, // 16: b2 n
            IntTy::U32, // 17: 0
            IntTy::U32, // 18: n == 0
            // Block 3 params (empty trampoline -> Block 4)
            IntTy::U32, // 19: b3 acc
            IntTy::U32, // 20: b3 n
            // Block 4 params (loop body)
            IntTy::U32, // 21: b4 acc
            IntTy::U32, // 22: b4 n
            IntTy::U32, // 23: 1
            IntTy::U32, // 24: n & 1
            // Block 5 params (same-target BrIf -> Block 9)
            IntTy::U32, // 25: b5 acc
            // Block 6 params (odd branch)
            IntTy::U32, // 26: b6 acc
            IntTy::U32, // 27: b6 n
            IntTy::U32, // 28: acc + n
            IntTy::U32, // 29: 1
            IntTy::U32, // 30: n - 1
            // Block 7 params (dead unreachable block with BrIf)
            IntTy::U32, // 31: b7 x
            // Block 8 params (even branch)
            IntTy::U32, // 32: b8 acc
            IntTy::U32, // 33: b8 n
            IntTy::U32, // 34: acc ^ n
            IntTy::U32, // 35: 1
            IntTy::U32, // 36: n - 1
            // Block 9 params (return)
            IntTy::U32, // 37: b9 ret
            // Extra helper value for entry
            IntTy::U32, // 38: v8 + v4
        ],
        param_count: 2,
        ret_ty: IntTy::U32,
        blocks: vec![
            // Block 0: entry with CSE + reassoc + var-cancel -> jump to Block 1
            BlockV2 {
                params: vec![0, 1],
                instrs: vec![
                    InstrV2::Binary { dst: 2, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 0, rhs: 1 },
                    InstrV2::Binary { dst: 3, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 1, rhs: 0 },
                    InstrV2::Binary { dst: 4, op: BinOpV2::Xor, op_ty: IntTy::U32, lhs: 2, rhs: 3 },
                    InstrV2::Const { dst: 5, ty: IntTy::U32, val: 3 },
                    InstrV2::Binary { dst: 6, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 0, rhs: 5 },
                    InstrV2::Const { dst: 7, ty: IntTy::U32, val: 5 },
                    InstrV2::Binary { dst: 8, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 6, rhs: 7 },
                    InstrV2::Binary { dst: 9, op: BinOpV2::Sub, op_ty: IntTy::U32, lhs: 2, rhs: 1 },
                    InstrV2::Binary { dst: 38, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 8, rhs: 4 },
                    InstrV2::Binary { dst: 10, op: BinOpV2::Xor, op_ty: IntTy::U32, lhs: 38, rhs: 9 },
                    InstrV2::Const { dst: 11, ty: IntTy::U32, val: 1 },
                ],
                term: TermV2::Jump { target: 1, args: vec![10, 1] },
            },
            // Block 1: constant-folded BrIf (cond = 1 -> always Block 2, never dead Block 7)
            BlockV2 {
                params: vec![12, 13],
                instrs: vec![
                    InstrV2::Const { dst: 14, ty: IntTy::U32, val: 1 },
                ],
                term: TermV2::BrIf {
                    cond: 14,
                    then_target: 2,
                    then_args: vec![12, 13],
                    else_target: 7,
                    else_args: vec![12],
                },
            },
            // Block 2: loop header (Emitted BrIf)
            BlockV2 {
                params: vec![15, 16],
                instrs: vec![
                    InstrV2::Const { dst: 17, ty: IntTy::U32, val: 0 },
                    InstrV2::Binary { dst: 18, op: BinOpV2::Eq, op_ty: IntTy::U32, lhs: 16, rhs: 17 },
                ],
                term: TermV2::BrIf {
                    cond: 18,
                    then_target: 5,
                    then_args: vec![15],
                    else_target: 3,
                    else_args: vec![15, 16],
                },
            },
            // Block 3: empty trampoline forwarding directly to Block 4 (folded away by jump threading!)
            BlockV2 {
                params: vec![19, 20],
                instrs: vec![],
                term: TermV2::Jump { target: 4, args: vec![19, 20] },
            },
            // Block 4: loop body (Emitted BrIf on n & 1)
            BlockV2 {
                params: vec![21, 22],
                instrs: vec![
                    InstrV2::Const { dst: 23, ty: IntTy::U32, val: 1 },
                    InstrV2::Binary { dst: 24, op: BinOpV2::And, op_ty: IntTy::U32, lhs: 22, rhs: 23 },
                ],
                term: TermV2::BrIf {
                    cond: 24,
                    then_target: 6,
                    then_args: vec![21, 22],
                    else_target: 8,
                    else_args: vec![21, 22],
                },
            },
            // Block 5: same-target BrIf -> Block 9 (SameTargetFolded!)
            BlockV2 {
                params: vec![25],
                instrs: vec![],
                term: TermV2::BrIf {
                    cond: 25,
                    then_target: 9,
                    then_args: vec![25],
                    else_target: 9,
                    else_args: vec![25],
                },
            },
            // Block 6: odd step
            BlockV2 {
                params: vec![26, 27],
                instrs: vec![
                    InstrV2::Binary { dst: 28, op: BinOpV2::Add, op_ty: IntTy::U32, lhs: 26, rhs: 27 },
                    InstrV2::Const { dst: 29, ty: IntTy::U32, val: 1 },
                    InstrV2::Binary { dst: 30, op: BinOpV2::Sub, op_ty: IntTy::U32, lhs: 27, rhs: 29 },
                ],
                term: TermV2::Jump { target: 2, args: vec![28, 30] },
            },
            // Block 7: unreachable dead block containing a BrIf (DeadBlock!)
            BlockV2 {
                params: vec![31],
                instrs: vec![],
                term: TermV2::BrIf {
                    cond: 31,
                    then_target: 9,
                    then_args: vec![31],
                    else_target: 9,
                    else_args: vec![31],
                },
            },
            // Block 8: even step
            BlockV2 {
                params: vec![32, 33],
                instrs: vec![
                    InstrV2::Binary { dst: 34, op: BinOpV2::Xor, op_ty: IntTy::U32, lhs: 32, rhs: 33 },
                    InstrV2::Const { dst: 35, ty: IntTy::U32, val: 1 },
                    InstrV2::Binary { dst: 36, op: BinOpV2::Sub, op_ty: IntTy::U32, lhs: 33, rhs: 35 },
                ],
                term: TermV2::Jump { target: 2, args: vec![34, 36] },
            },
            // Block 9: return
            BlockV2 {
                params: vec![37],
                instrs: vec![],
                term: TermV2::Return { val: 37 },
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

/// Boot a flat image on `rrs-lib`, returning `(ret_val, final_mem, executed_branches)`
/// where each executed branch is `(branch_pc, is_bne, cond_reg, next_pc)`.
fn boot_image_on_rrs_with_branch_trace(
    m: &ModuleV2,
    cfg: magnetite_v2_validator::BootImageConfig,
    image_bytes: &[u8],
    halt_offset: u32,
    args: &[u64],
    init_mem: &[u8],
) -> (u64, Vec<u8>, Vec<(u32, bool, u8, u32)>) {
    const RAM_SIZE: usize = 0xC000;
    let halt_pc = cfg.image_base.wrapping_add(halt_offset);
    let args_bytes = flatten_entry_args_le(m, args);

    let mut ram = BasedRecordingRam::new_with_canaries(cfg.image_base, RAM_SIZE);
    ram.load_bytes_untracked(cfg.image_base, image_bytes);
    if !args_bytes.is_empty() {
        ram.load_bytes_untracked(cfg.args_base, &args_bytes);
    }
    if m.mem_size > 0 {
        ram.load_bytes_untracked(cfg.mem_base, init_mem);
    }

    let mut hart = HartState::new();
    hart.pc = cfg.image_base;
    for r in 1..32 {
        hart.registers[r] = 0xDEAD_0000 ^ ((r as u32) * 0x0101_0101);
    }

    let mut branches = Vec::new();
    let mut steps = 0usize;
    let max_steps = 200_000usize;
    while hart.pc != halt_pc {
        assert!(steps < max_steps, "rrs-lib exceeded step limit");
        let pc_before = hart.pc;
        let word = ram.read_mem(pc_before, MemAccessSize::Word).unwrap();
        let decoded = riscv_decode::decode(word).unwrap();
        let br_info = match decoded {
            DecodedInstr::Beq(b) => Some((false, b.rs1() as u8)),
            DecodedInstr::Bne(b) => Some((true, b.rs1() as u8)),
            _ => None,
        };
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step()
            .unwrap_or_else(|e| panic!("rrs-lib trapped at pc=0x{pc_before:08X}: {e:?}"));
        if let Some((is_bne, rs1)) = br_info {
            branches.push((pc_before, is_bne, rs1, hart.pc));
        }
        steps += 1;
    }

    let f = &m.functions[m.entry_func as usize];
    let ret_val = if f.ret_ty.is_64() {
        (hart.registers[10] as u64) | ((hart.registers[11] as u64) << 32)
    } else {
        magnetite_ir_v2::mask_val(f.ret_ty, hart.registers[10] as u64)
    };
    let final_mem = if m.mem_size > 0 {
        ram.slice(cfg.mem_base, m.mem_size as usize).to_vec()
    } else {
        Vec::new()
    };
    (ret_val, final_mem, branches)
}

/// Boot a flat image on pinned Sail RISC-V v0.17 with `--trace-instr` and extract every
/// dynamically executed conditional branch `(branch_pc, is_bne, cond_reg, next_pc)`.
fn boot_image_on_sail_branch_trace(
    m: &ModuleV2,
    cfg: magnetite_v2_validator::BootImageConfig,
    image_bytes: &[u8],
    halt_offset: u32,
    args: &[u64],
    init_mem: &[u8],
) -> Vec<(u32, bool, u8, u32)> {
    const RAM_SIZE: usize = 0xC000;
    let halt_pc = cfg.image_base.wrapping_add(halt_offset);
    let args_bytes = flatten_entry_args_le(m, args);

    let mut ram = vec![0u8; RAM_SIZE];
    ram[0..image_bytes.len()].copy_from_slice(image_bytes);
    let args_off = (cfg.args_base - cfg.image_base) as usize;
    if !args_bytes.is_empty() {
        ram[args_off..args_off + args_bytes.len()].copy_from_slice(&args_bytes);
    }
    let mem_off = (cfg.mem_base - cfg.image_base) as usize;
    if m.mem_size > 0 {
        ram[mem_off..mem_off + init_mem.len()].copy_from_slice(init_mem);
    }

    let mem_aligned = ((m.mem_size + 3) / 4) * 4;
    let elf_bytes = build_sail_exec_elf32(
        cfg.image_base,
        cfg.image_base,
        &ram,
        cfg.image_base,
        cfg.mem_base + mem_aligned.max(4),
    );

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-v2-sail-brtrace-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let elf_path = tmp_dir.join("boot.elf");
    let trace_path = tmp_dir.join("trace.txt");
    std::fs::write(&elf_path, &elf_bytes).unwrap();

    let out = Command::new(sail_sim_path())
        .args([
            "--rv32",
            "--stop-at-pc",
            &format!("0x{halt_pc:08x}"),
            "--inst-limit",
            "500000",
            "--trace-instr",
            "--trace-exception",
            "--trace-output",
            trace_path.to_str().unwrap(),
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke sail_riscv_sim");

    let trace = std::fs::read_to_string(&trace_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert!(
        out.status.success(),
        "Sail branch trace failed: status={:?}\nstderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );

    // Parse `[<n>] [M]: 0x<PC> (0x<WORD>) ...` lines.
    let mut executed: Vec<(u32, u32)> = Vec::new();
    for raw in trace.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Some((_, rest)) = line.split_once("]: ") else {
            panic!("Sail branch trace saw unexpected/exception line: {line}");
        };
        let mut toks = rest.split_whitespace();
        let pc_tok = toks.next().expect("pc token");
        let word_tok = toks.next().expect("word token");
        let pc = u32::from_str_radix(pc_tok.trim_start_matches("0x"), 16).unwrap();
        let word_hex = word_tok
            .trim_start_matches('(')
            .trim_end_matches(')')
            .trim_start_matches("0x");
        let word = u32::from_str_radix(word_hex, 16).unwrap();
        executed.push((pc, word));
    }
    assert!(!executed.is_empty(), "Sail executed zero instructions");

    let mut branches = Vec::new();
    for idx in 0..executed.len() {
        let (pc, word) = executed[idx];
        let decoded = riscv_decode::decode(word).unwrap();
        let br_info = match decoded {
            DecodedInstr::Beq(b) => Some((false, b.rs1() as u8)),
            DecodedInstr::Bne(b) => Some((true, b.rs1() as u8)),
            _ => None,
        };
        if let Some((is_bne, rs1)) = br_info {
            let next_pc = executed
                .get(idx + 1)
                .map(|&(npc, _)| npc)
                .unwrap_or(halt_pc);
            branches.push((pc, is_bne, rs1, next_pc));
        }
    }
    branches
}

#[test]
fn cli_dump_ir_and_in_ir_interchange_round_trip_and_fail_closed() {
    use magnetite_cli::examples_v2::gcd_plus_one;
    use magnetite_cli::sha256::sha256_hex;
    use magnetite_ir_v2::{decode_module_v2, encode_module_v2};

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-cli-ir-rt-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let ir_path = tmp_dir.join("gcd_plus_one.mni2");
    let a_bin = tmp_dir.join("a.bin");
    let a_boot = tmp_dir.join("a.boot.bin");
    let a_manifest = tmp_dir.join("a.manifest.json");
    let b_bin = tmp_dir.join("b.bin");
    let b_boot = tmp_dir.join("b.boot.bin");
    let b_manifest = tmp_dir.join("b.manifest.json");

    // 1. Dump wire IR + compile from built-in example
    let out1 = Command::new("cargo")
        .current_dir(repo_root())
        .args([
            "run",
            "--quiet",
            "-p",
            "magnetite-cli",
            "--",
            "compile-rv32i-v2",
            "gcd_plus_one",
            "--dump-ir",
            ir_path.to_str().unwrap(),
            "--out-bin",
            a_bin.to_str().unwrap(),
            "--out-boot-img",
            a_boot.to_str().unwrap(),
            "--out-manifest",
            a_manifest.to_str().unwrap(),
        ])
        .output()
        .expect("invoke magnetite-cli --dump-ir");
    assert!(
        out1.status.success(),
        "CLI --dump-ir failed:\n{}",
        String::from_utf8_lossy(&out1.stderr)
    );

    let ir_bytes = std::fs::read(&ir_path).expect("dumped .mni2 exists");
    let decoded = decode_module_v2(&ir_bytes).expect("dumped .mni2 decodes cleanly");
    assert_eq!(decoded, gcd_plus_one());
    assert_eq!(encode_module_v2(&decoded), ir_bytes);
    let ir_sha = sha256_hex(&ir_bytes);

    // 2. Compile purely from external `--in-ir` wire file
    let out2 = Command::new("cargo")
        .current_dir(repo_root())
        .args([
            "run",
            "--quiet",
            "-p",
            "magnetite-cli",
            "--",
            "compile-rv32i-v2",
            "--in-ir",
            ir_path.to_str().unwrap(),
            "--out-bin",
            b_bin.to_str().unwrap(),
            "--out-boot-img",
            b_boot.to_str().unwrap(),
            "--out-manifest",
            b_manifest.to_str().unwrap(),
        ])
        .output()
        .expect("invoke magnetite-cli --in-ir");
    assert!(
        out2.status.success(),
        "CLI --in-ir failed:\n{}",
        String::from_utf8_lossy(&out2.stderr)
    );

    assert_eq!(std::fs::read(&a_bin).unwrap(), std::fs::read(&b_bin).unwrap());
    assert_eq!(std::fs::read(&a_boot).unwrap(), std::fs::read(&b_boot).unwrap());
    let man_a = std::fs::read_to_string(&a_manifest).unwrap();
    let man_b = std::fs::read_to_string(&b_manifest).unwrap();
    assert_eq!(man_a, man_b);
    assert!(
        man_b.contains(&format!("\"input_ir_sha256\": \"{ir_sha}\"")),
        "manifest input_ir_sha256 must match SHA-256 of .mni2 wire file"
    );

    // 3. Malformed / bad-version / unknown-feature-flag wire inputs fail closed
    let mut bad_magic = ir_bytes.clone();
    bad_magic[0] ^= 0xFF;
    let mut bad_version = ir_bytes.clone();
    bad_version[4..8].copy_from_slice(&(MINI_IR_V2_VERSION + 1).to_le_bytes());
    let mut bad_flags = ir_bytes.clone();
    // Bit 1 is outside `MINI_IR_V2_KNOWN_FEATURE_FLAGS` (bit 0 = `MINI_IR_V2_FEATURE_TRAP`).
    bad_flags[8..12].copy_from_slice(&2u32.to_le_bytes());
    let truncated = ir_bytes[..ir_bytes.len() - 3].to_vec();
    let mut trailing = ir_bytes.clone();
    trailing.push(0x00);

    for (label, bytes) in [
        ("bad_magic", bad_magic),
        ("bad_version", bad_version),
        ("bad_flags", bad_flags),
        ("truncated", truncated),
        ("trailing", trailing),
    ] {
        assert!(
            decode_module_v2(&bytes).is_none(),
            "decode_module_v2 must reject {label}"
        );
        let bad_path = tmp_dir.join(format!("{label}.mni2"));
        std::fs::write(&bad_path, &bytes).unwrap();
        let bad_out = Command::new("cargo")
            .current_dir(repo_root())
            .args([
                "run",
                "--quiet",
                "-p",
                "magnetite-cli",
                "--",
                "compile-rv32i-v2",
                "--in-ir",
                bad_path.to_str().unwrap(),
            ])
            .output()
            .expect("invoke magnetite-cli on bad IR");
        assert!(
            !bad_out.status.success(),
            "CLI --in-ir must reject {label} fail-closed"
        );
    }

    // 4. Wire-decodable but structurally invalid `.mni2` with `--in-ir` + `--dump-ir`
    //    must fail closed WITHOUT creating the `--dump-ir` output file.
    let mut invalid_mod = gcd_plus_one();
    invalid_mod.entry_func = 99;
    assert!(!magnetite_ir_v2::validate_v2_module(&invalid_mod));
    let invalid_ir_bytes = encode_module_v2(&invalid_mod);
    assert_eq!(decode_module_v2(&invalid_ir_bytes), Some(invalid_mod));
    let invalid_in_path = tmp_dir.join("structurally_invalid.mni2");
    let forbidden_dump_path = tmp_dir.join("must_not_be_written.mni2");
    let forbidden_bin_path = tmp_dir.join("must_not_be_written.bin");
    std::fs::write(&invalid_in_path, &invalid_ir_bytes).unwrap();
    let invalid_out = Command::new("cargo")
        .current_dir(repo_root())
        .args([
            "run",
            "--quiet",
            "-p",
            "magnetite-cli",
            "--",
            "compile-rv32i-v2",
            "--in-ir",
            invalid_in_path.to_str().unwrap(),
            "--dump-ir",
            forbidden_dump_path.to_str().unwrap(),
            "--out-bin",
            forbidden_bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("invoke magnetite-cli on structurally invalid IR");
    assert!(
        !invalid_out.status.success(),
        "CLI --in-ir must reject structurally invalid module"
    );
    assert!(
        !forbidden_dump_path.exists(),
        "CLI --dump-ir must not write output file when --in-ir module is structurally invalid"
    );
    assert!(
        !forbidden_bin_path.exists(),
        "CLI --out-bin must not write output file when --in-ir module is structurally invalid"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn gate1_rejects_corrupted_opt_cert_witnesses_and_invalid_cfg_rewrites() {
    use magnetite_v2_validator::{validate_ir_opt, OptBlockRule};

    let orig = build_cfg_opt_and_branch_trace_fixture();
    let art = compile_v2_verified(&orig).expect("CFG fixture must pass Gate 1 + Gate 2");
    assert!(validate_ir_opt(&orig, &art.opt_module, &art.opt_cert));
    assert!(
        art.opt_module.functions[0].blocks.len() < orig.functions[0].blocks.len(),
        "expected Gate 1 CFG passes to reduce blocks ({} -> {})",
        orig.functions[0].blocks.len(),
        art.opt_module.functions[0].blocks.len()
    );

    // 1. Entry block marked Dead
    let mut c1 = art.opt_cert.clone();
    c1.funcs[0].blocks[0] = OptBlockRule::Dead;
    assert!(!validate_ir_opt(&orig, &art.opt_module, &c1));

    // 2. Entry block marked FoldedTrampoline
    let mut c2 = art.opt_cert.clone();
    c2.funcs[0].blocks[0] = OptBlockRule::FoldedTrampoline;
    assert!(!validate_ir_opt(&orig, &art.opt_module, &c2));

    // 3. Entry block mapped to non-zero opt_block
    let mut c3 = art.opt_cert.clone();
    c3.funcs[0].blocks[0] = OptBlockRule::Live {
        opt_block: 1,
        edge1_hops: vec![],
        edge2_hops: vec![],
    };
    assert!(!validate_ir_opt(&orig, &art.opt_module, &c3));

    // 4. Truncated jump-threading hops on loop header (Block 2 threads through Block 3)
    let mut c4 = art.opt_cert.clone();
    if let OptBlockRule::Live { edge2_hops, .. } = &mut c4.funcs[0].blocks[2] {
        assert!(!edge2_hops.is_empty(), "Block 2 should thread through trampoline Block 3");
        edge2_hops.clear();
    } else {
        panic!("Block 2 must be Live");
    }
    assert!(!validate_ir_opt(&orig, &art.opt_module, &c4));

    // 5. Hop pointing to Dead block (Block 7)
    let mut c5 = art.opt_cert.clone();
    if let OptBlockRule::Live { edge1_hops, .. } = &mut c5.funcs[0].blocks[0] {
        edge1_hops.push(7);
    }
    assert!(!validate_ir_opt(&orig, &art.opt_module, &c5));

    // 6. Marking a reachable live block (Block 2) as Dead
    let mut c6 = art.opt_cert.clone();
    c6.funcs[0].blocks[2] = OptBlockRule::Dead;
    assert!(!validate_ir_opt(&orig, &art.opt_module, &c6));

    // 7. Invalid CFG rewrite in opt (swapping then/else targets on surviving loop-body BrIf)
    let mut bad_opt = art.opt_module.clone();
    let mut swapped = false;
    for blk in &mut bad_opt.functions[0].blocks {
        if let TermV2::BrIf {
            then_target,
            else_target,
            ..
        } = &mut blk.term
        {
            core::mem::swap(then_target, else_target);
            swapped = true;
            break;
        }
    }
    assert!(swapped);
    assert!(!validate_ir_opt(&orig, &bad_opt, &art.opt_cert));

    // 8. Wrong opt_block mapping in Live rule
    let mut c8 = art.opt_cert.clone();
    if let OptBlockRule::Live { opt_block, .. } = &mut c8.funcs[0].blocks[2] {
        *opt_block = (*opt_block + 1) % (art.opt_module.functions[0].blocks.len() as u32);
    }
    assert!(!validate_ir_opt(&orig, &art.opt_module, &c8));

    // 9. Unreferenced dead BrIf block (Block 7) disguised as FoldedTrampoline -> must reject!
    let mut c9 = art.opt_cert.clone();
    assert_eq!(c9.funcs[0].blocks[7], OptBlockRule::Dead);
    c9.funcs[0].blocks[7] = OptBlockRule::FoldedTrampoline;
    assert!(!validate_ir_opt(&orig, &art.opt_module, &c9));
    assert!(
        magnetite_v2_validator::extract_rv32i_v2_branch_trace(
            &orig,
            &art.opt_module,
            &c9,
            &art.plan,
            &art.code_bytes,
        )
        .is_none(),
        "branch trace extraction must fail closed when dead block is disguised as FoldedTrampoline"
    );
}

#[test]
fn boot_image_builder_handles_multi_kilobyte_code_in_constant_stack() {
    use magnetite_cli::cert_v2::DEFAULT_BOOT_IMAGE_CONFIG;
    use magnetite_v2_validator::build_rv32i_v2_boot_image;

    // Build an acyclic multi-block function whose verified RV32I `.text` exceeds 16 KiB
    // (> 4,000 instructions, > 16,000 copied bytes) so `append_bytes_at` exercises > 16,000
    // iterations in debug mode without growing host stack depth.
    let n_blocks: usize = 80;
    let ops_per_block: usize = 50;
    let mut value_types = vec![IntTy::U32, IntTy::U32];
    let mut blocks = Vec::with_capacity(n_blocks);
    let mut next_val: u32 = 2;

    for bi in 0..n_blocks {
        let (p0, p1) = if bi == 0 {
            (0u32, 1u32)
        } else {
            let a = next_val;
            let b = next_val + 1;
            value_types.push(IntTy::U32);
            value_types.push(IntTy::U32);
            next_val += 2;
            (a, b)
        };
        let mut cur = p0;
        let mut instrs = Vec::with_capacity(ops_per_block);
        for k in 0..ops_per_block {
            let dst = next_val;
            value_types.push(IntTy::U32);
            next_val += 1;
            let op = if k % 2 == 0 {
                BinOpV2::Xor
            } else {
                BinOpV2::Add
            };
            instrs.push(InstrV2::Binary {
                dst,
                op,
                op_ty: IntTy::U32,
                lhs: cur,
                rhs: p1,
            });
            cur = dst;
        }
        let term = if bi + 1 < n_blocks {
            TermV2::Jump {
                target: (bi + 1) as u32,
                args: vec![cur, p1],
            }
        } else {
            TermV2::Return { val: cur }
        };
        blocks.push(BlockV2 {
            params: vec![p0, p1],
            instrs,
            term,
        });
    }

    let m = ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags: 0,
        mem_size: 0,
        entry_func: 0,
        functions: vec![FunctionV2 {
            name: b"large_chain".to_vec(),
            value_types,
            param_count: 2,
            ret_ty: IntTy::U32,
            blocks,
        }],
    };
    assert!(magnetite_ir_v2::validate_v2_module(&m));

    let art = compile_v2_verified(&m).expect("large chain must pass Gate 1 + Gate 2");
    assert!(
        art.code_bytes.len() >= 12_000,
        "expected >= 12 KiB of verified .text bytes, got {}",
        art.code_bytes.len()
    );

    let mut cfg = DEFAULT_BOOT_IMAGE_CONFIG;
    cfg.stack_top = 0x8001_0000;
    cfg.stack_budget = 0x1000;
    cfg.args_base = 0x8000_E000;
    cfg.mem_base = 0x8000_D000;

    let boot = build_rv32i_v2_boot_image(
        &m,
        &art.opt_module,
        &art.opt_cert,
        &art.plan,
        &art.code_bytes,
        cfg,
    )
    .expect("large verified boot image must build cleanly");
    assert_eq!(
        boot.image_bytes.len(),
        boot.stub_bytes_len as usize + art.code_bytes.len()
    );
    assert_eq!(
        &boot.image_bytes[boot.stub_bytes_len as usize..],
        art.code_bytes.as_slice()
    );

    // Quick codec round-trip on the large module as well.
    let encoded = magnetite_ir_v2::encode_module_v2(&m);
    assert_eq!(magnetite_ir_v2::decode_module_v2(&encoded), Some(m));
}

#[test]
fn branch_traceability_verified_on_sail_and_rrs_for_gcd_and_cfg_opt_fixture() {
    use std::collections::BTreeMap;
    use magnetite_cli::cert_v2::DEFAULT_BOOT_IMAGE_CONFIG;
    use magnetite_cli::examples_v2::gcd_plus_one;
    use magnetite_v2_validator::{
        build_rv32i_v2_boot_image, extract_rv32i_v2_boot_branch_trace,
        extract_rv32i_v2_branch_trace, Rv32iBootBranchTraceKind, Rv32iBranchTraceKind,
    };

    let cfg = DEFAULT_BOOT_IMAGE_CONFIG;

    // --- Part A: Committed multi-branch loop fixture `gcd_plus_one` ---
    {
        let m = gcd_plus_one();
        let art = compile_v2_verified(&m).unwrap();
        let boot = build_rv32i_v2_boot_image(
            &m,
            &art.opt_module,
            &art.opt_cert,
            &art.plan,
            &art.code_bytes,
            cfg,
        )
        .unwrap();
        let text_trace = extract_rv32i_v2_branch_trace(
            &m,
            &art.opt_module,
            &art.opt_cert,
            &art.plan,
            &art.code_bytes,
        )
        .expect("gcd_plus_one text branch trace");
        let boot_trace = extract_rv32i_v2_boot_branch_trace(
            &m,
            &art.opt_module,
            &art.opt_cert,
            &art.plan,
            &art.code_bytes,
            cfg,
        )
        .expect("gcd_plus_one boot branch trace");
        assert_eq!(text_trace.len(), 2);
        assert_eq!(boot_trace.len(), 2);

        let mut emitted_by_pc: BTreeMap<u32, (bool, u8, u32, u32)> = BTreeMap::new();
        for e in &boot_trace {
            match e.kind {
                Rv32iBootBranchTraceKind::Emitted {
                    branch_pc,
                    is_bne,
                    cond_reg,
                    then_edge_pc,
                    else_edge_pc,
                    ..
                } => {
                    emitted_by_pc.insert(branch_pc, (is_bne, cond_reg, then_edge_pc, else_edge_pc));
                }
                other => panic!("expected Emitted in gcd_plus_one, got {other:?}"),
            }
        }

        let mut observed_rrs: BTreeMap<u32, (bool, bool)> = BTreeMap::new();
        let mut observed_sail: BTreeMap<u32, (bool, bool)> = BTreeMap::new();
        for &(a, b) in &[(1071u64, 462u64), (18, 48), (9, 0)] {
            let expected = eval_v2_module(&m, m.entry_func, &[a, b], &[], 300).unwrap();
            let (rrs_val, _, rrs_brs) = boot_image_on_rrs_with_branch_trace(
                &m,
                cfg,
                &boot.image_bytes,
                boot.halt_offset,
                &[a, b],
                &[],
            );
            assert_eq!(rrs_val, expected.value);

            let sail_brs = boot_image_on_sail_branch_trace(
                &m,
                cfg,
                &boot.image_bytes,
                boot.halt_offset,
                &[a, b],
                &[],
            );
            assert_eq!(
                rrs_brs, sail_brs,
                "Sail and rrs-lib must execute identical dynamic conditional branch sequences"
            );
            assert!(!sail_brs.is_empty());

            for &(pc, is_bne, rs1, next_pc) in &rrs_brs {
                let &(exp_bne, exp_reg, then_pc, else_pc) = emitted_by_pc
                    .get(&pc)
                    .unwrap_or_else(|| panic!("untracked branch PC 0x{pc:08x}"));
                assert_eq!(is_bne, exp_bne);
                assert_eq!(rs1, exp_reg);
                assert!(
                    next_pc == then_pc || next_pc == else_pc,
                    "branch at 0x{pc:08x} jumped to 0x{next_pc:08x}, expected 0x{then_pc:08x} or 0x{else_pc:08x}"
                );
                let ent = observed_rrs.entry(pc).or_insert((false, false));
                if next_pc == then_pc {
                    ent.0 = true;
                } else {
                    ent.1 = true;
                }
            }
            for &(pc, _, _, next_pc) in &sail_brs {
                let &(_, _, then_pc, _else_pc) = emitted_by_pc.get(&pc).unwrap();
                let ent = observed_sail.entry(pc).or_insert((false, false));
                if next_pc == then_pc {
                    ent.0 = true;
                } else {
                    ent.1 = true;
                }
            }
        }
        // Confirm 100% branch-edge coverage (both then & else observed on both engines!)
        for (&pc, _) in &emitted_by_pc {
            assert_eq!(
                observed_rrs.get(&pc),
                Some(&(true, true)),
                "rrs-lib did not cover both edges of branch at 0x{pc:08x}"
            );
            assert_eq!(
                observed_sail.get(&pc),
                Some(&(true, true)),
                "Sail did not cover both edges of branch at 0x{pc:08x}"
            );
        }
    }

    // --- Part B: CFG-optimized multi-branch fixture with eliminated & surviving branches ---
    {
        let m = build_cfg_opt_and_branch_trace_fixture();
        let art = compile_v2_verified(&m).expect("CFG fixture compiles through Gate 1 + Gate 2");
        assert!(
            art.stats.opt_ir_instrs < art.stats.orig_ir_instrs,
            "expected CSE/reassoc/var-cancel to reduce IR instrs ({} -> {})",
            art.stats.orig_ir_instrs,
            art.stats.opt_ir_instrs
        );
        let boot = build_rv32i_v2_boot_image(
            &m,
            &art.opt_module,
            &art.opt_cert,
            &art.plan,
            &art.code_bytes,
            cfg,
        )
        .expect("CFG fixture builds verified boot image");
        validate_disassembly_v2(&boot.image_bytes);

        let text_trace = extract_rv32i_v2_branch_trace(
            &m,
            &art.opt_module,
            &art.opt_cert,
            &art.plan,
            &art.code_bytes,
        )
        .expect("CFG fixture text branch trace");
        let boot_trace = extract_rv32i_v2_boot_branch_trace(
            &m,
            &art.opt_module,
            &art.opt_cert,
            &art.plan,
            &art.code_bytes,
            cfg,
        )
        .expect("CFG fixture boot branch trace");

        // All 5 BrIfs in `orig` (blocks 1, 2, 4, 5, 7) must appear in strict order!
        assert_eq!(text_trace.len(), 5);
        assert_eq!(boot_trace.len(), 5);
        assert_eq!(
            text_trace.iter().map(|e| e.orig_block).collect::<Vec<_>>(),
            vec![1, 2, 4, 5, 7]
        );
        // Verify Gate 1 provenance classification of eliminated branches:
        assert!(
            matches!(
                text_trace[0].kind,
                Rv32iBranchTraceKind::ConstantFolded { taken: true }
                    | Rv32iBranchTraceKind::JumpThreaded
            ),
            "Block 1 should be ConstantFolded(true) or JumpThreaded, got {:?}",
            text_trace[0].kind
        );
        assert!(matches!(text_trace[1].kind, Rv32iBranchTraceKind::Emitted { .. }));
        assert!(matches!(text_trace[2].kind, Rv32iBranchTraceKind::Emitted { .. }));
        assert!(
            matches!(
                text_trace[3].kind,
                Rv32iBranchTraceKind::SameTargetFolded | Rv32iBranchTraceKind::JumpThreaded
            ),
            "Block 5 should be SameTargetFolded or JumpThreaded, got {:?}",
            text_trace[3].kind
        );
        assert_eq!(text_trace[4].kind, Rv32iBranchTraceKind::DeadBlock);

        let mut emitted_by_pc: BTreeMap<u32, (bool, u8, u32, u32)> = BTreeMap::new();
        for e in &boot_trace {
            if let Rv32iBootBranchTraceKind::Emitted {
                branch_pc,
                is_bne,
                cond_reg,
                then_edge_pc,
                else_edge_pc,
                ..
            } = e.kind
            {
                emitted_by_pc.insert(branch_pc, (is_bne, cond_reg, then_edge_pc, else_edge_pc));
            }
        }
        assert_eq!(emitted_by_pc.len(), 2);

        for &(a, n) in &[(7u64, 0u64), (13, 5), (0x1234, 8)] {
            let expected = eval_v2_module(&m, 0, &[a, n], &[], 300).unwrap();
            let (rrs_val, _, rrs_brs) = boot_image_on_rrs_with_branch_trace(
                &m,
                cfg,
                &boot.image_bytes,
                boot.halt_offset,
                &[a, n],
                &[],
            );
            let (sail_val, _) =
                boot_image_on_sail(&m, cfg, &boot.image_bytes, boot.halt_offset, &[a, n], &[]);
            let sail_brs = boot_image_on_sail_branch_trace(
                &m,
                cfg,
                &boot.image_bytes,
                boot.halt_offset,
                &[a, n],
                &[],
            );
            assert_eq!(rrs_val, expected.value);
            assert_eq!(sail_val, expected.value);
            assert_eq!(rrs_brs, sail_brs);
            for &(pc, is_bne, rs1, next_pc) in &sail_brs {
                let &(exp_bne, exp_reg, then_pc, else_pc) = emitted_by_pc
                    .get(&pc)
                    .unwrap_or_else(|| panic!("untracked CFG-opt branch PC 0x{pc:08x}"));
                assert_eq!(is_bne, exp_bne);
                assert_eq!(rs1, exp_reg);
                assert!(next_pc == then_pc || next_pc == else_pc);
            }
        }
    }
}

// ============================================================================
// TermV2::Trap dual-engine verification (inline `jal x0, 0` = 0x0000_006F)
// ============================================================================

const JAL_ZERO_SELF_WORD: u32 = 0x0000_006F;

fn parse_sail_instr_trace(trace: &str, context: &str) -> Vec<(u32, u32)> {
    let mut executed: Vec<(u32, u32)> = Vec::new();
    for raw in trace.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Some((_, rest)) = line.split_once("]: ") else {
            panic!("{context}: unexpected/exception line in Sail trace: {line}");
        };
        let mut toks = rest.split_whitespace();
        let pc_tok = toks.next().expect("pc token");
        let word_tok = toks.next().expect("word token");
        let pc = u32::from_str_radix(pc_tok.trim_start_matches("0x"), 16)
            .unwrap_or_else(|_| panic!("{context}: invalid pc token in Sail trace: {line}"));
        let word_hex = word_tok
            .trim_start_matches('(')
            .trim_end_matches(')')
            .trim_start_matches("0x");
        let word = u32::from_str_radix(word_hex, 16)
            .unwrap_or_else(|_| panic!("{context}: invalid word token in Sail trace: {line}"));
        executed.push((pc, word));
    }
    executed
}

fn read_word_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Run a verified MiniIR v2 artifact on `rrs-lib`, asserting execution reaches an inline
/// `jal x0, 0` (`0x0000_006F`) inside `.text` distinct from `RETURN_PC`, spins cleanly without
/// mutating registers or memory, respects stack/linear-memory write isolation, and leaves `.text`
/// unchanged. Returns `(trap_code_offset, final_mem, steps)`.
fn run_v2_trap_on_rrs(
    m: &ModuleV2,
    art: &VerifiedRv32iV2Artifact,
    func_idx: usize,
    args: &[u64],
    init_mem: &[u8],
) -> (u32, Vec<u8>, usize) {
    const RAM_SIZE: usize = 64 * 1024;
    const BASE_PC: u32 = 0x1000;
    const RETURN_PC: u32 = 0x0200;
    const INIT_SP: u32 = 0x8000;
    const STACK_BUDGET: u32 = 0x2000;
    const MEM_BASE: u32 = 0xA000;

    let code_end = BASE_PC + art.code_bytes.len() as u32;
    let mut ram = RecordingRam::new_with_canaries(RAM_SIZE);
    ram.load_bytes_untracked(BASE_PC, &art.code_bytes);
    if m.mem_size > 0 {
        ram.load_bytes_untracked(MEM_BASE, init_mem);
    }

    let entry_pc = BASE_PC + art.plan.funcs[func_idx].entry_idx * 4;
    let abi_args = pack_abi_args(m, func_idx, args, MEM_BASE);

    let mut hart = HartState::new();
    hart.pc = entry_pc;
    hart.registers[1] = RETURN_PC;
    hart.registers[2] = INIT_SP;
    for (i, &w) in abi_args.iter().enumerate() {
        hart.registers[10 + i] = w;
    }
    for &r in &CALLEE_SAVED_REGS {
        hart.registers[r] = sentinel_for_reg(r);
    }

    let mut steps = 0usize;
    let max_steps = 200_000usize;
    let trap_pc = loop {
        assert!(
            steps < max_steps,
            "rrs-lib trap run exceeded step limit at pc=0x{:08X}",
            hart.pc
        );
        assert_ne!(
            hart.pc, RETURN_PC,
            "rrs-lib unexpectedly returned to RETURN_PC instead of trapping"
        );
        let cur_pc = hart.pc;
        if cur_pc >= BASE_PC && cur_pc + 4 <= code_end {
            let word = read_word_le(&ram.data, cur_pc as usize);
            if word == JAL_ZERO_SELF_WORD {
                break cur_pc;
            }
        }
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step()
            .unwrap_or_else(|e| panic!("rrs-lib faulted at pc=0x{cur_pc:08X}: {e:?}"));
        steps += 1;
    };

    assert_ne!(trap_pc, RETURN_PC);
    assert!(trap_pc >= BASE_PC && trap_pc + 4 <= code_end);
    assert_eq!(hart.registers[0], 0);
    assert_eq!(hart.registers[1], RETURN_PC);

    // Verify `jal x0, 0` spins cleanly forever without changing regs or memory.
    let parked_regs = hart.registers;
    let writes_at_trap = ram.writes.len();
    for _ in 0..3 {
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step().expect("trap jal x0, 0 must never fault");
        assert_eq!(hart.pc, trap_pc, "trap jal x0, 0 must park at trap_pc");
        assert_eq!(hart.registers, parked_regs, "trap spin must not mutate regs");
        assert_eq!(
            ram.writes.len(),
            writes_at_trap,
            "trap spin must not write memory"
        );
    }

    let stack_low = INIT_SP - STACK_BUDGET;
    let mem_end = MEM_BASE + m.mem_size;
    for &(addr, width) in &ram.writes {
        for b in 0..width as u32 {
            let ba = addr + b;
            let in_stack = ba >= stack_low && ba < INIT_SP;
            let in_mem = m.mem_size > 0 && ba >= MEM_BASE && ba < mem_end;
            assert!(
                in_stack || in_mem,
                "rrs-lib trap: illegal write at 0x{ba:08X} outside stack/linear-mem"
            );
        }
    }

    assert_eq!(
        &ram.data[BASE_PC as usize..code_end as usize],
        art.code_bytes.as_slice(),
        "rrs-lib trap: .text modified in unified RAM"
    );

    let final_mem = if m.mem_size > 0 {
        ram.data[MEM_BASE as usize..mem_end as usize].to_vec()
    } else {
        Vec::new()
    };
    (trap_pc - BASE_PC, final_mem, steps)
}

/// Run a verified MiniIR v2 artifact on pinned Sail RISC-V v0.17, expecting an inline `jal x0, 0`
/// trap inside `.text` (distinct from `stop_pc` and `ra`), empty exception trace, and preserved
/// pre-trap linear memory bytes. Returns `(trap_code_offset, final_mem)`.
fn run_v2_trap_on_sail(
    m: &ModuleV2,
    art: &VerifiedRv32iV2Artifact,
    func_idx: usize,
    args: &[u64],
    init_mem: &[u8],
) -> (u32, Vec<u8>) {
    const BASE_VADDR: u32 = 0x8000_0000;
    const CODE_OFF: u32 = 0x0000;
    const HARNESS_OFF: u32 = 0x4000;
    const STACK_TOP_OFF: u32 = 0x8000;
    const SIG_OFF: u32 = 0x9000;
    const IMAGE_SIZE: usize = 0xC000;

    let code_start = BASE_VADDR + CODE_OFF;
    let code_end = code_start + art.code_bytes.len() as u32;
    let mem_aligned = ((m.mem_size + 3) / 4) * 4;
    let lin_mem_off: u32 = SIG_OFF + 64;
    let lin_mem_vaddr = BASE_VADDR + lin_mem_off;
    let sig_start = lin_mem_vaddr;
    let sig_end = lin_mem_vaddr + mem_aligned.max(4);

    let mut image = vec![0u8; IMAGE_SIZE];
    image[CODE_OFF as usize..CODE_OFF as usize + art.code_bytes.len()]
        .copy_from_slice(&art.code_bytes);
    if m.mem_size > 0 {
        image[lin_mem_off as usize..lin_mem_off as usize + init_mem.len()]
            .copy_from_slice(init_mem);
    }

    let abi_args = pack_abi_args(m, func_idx, args, lin_mem_vaddr);
    let mut words: Vec<u32> = Vec::new();
    emit_li(&mut words, 2, BASE_VADDR + STACK_TOP_OFF);
    for &r in &CALLEE_SAVED_REGS {
        emit_li(&mut words, r as u32, sentinel_for_reg(r));
    }
    for (i, &w) in abi_args.iter().enumerate() {
        emit_li(&mut words, 10 + i as u32, w);
    }
    let call_pc = BASE_VADDR + HARNESS_OFF + (words.len() as u32) * 4;
    let target_pc = code_start + art.plan.funcs[func_idx].entry_idx * 4;
    let rel = (target_pc as i64 - call_pc as i64) as i32;
    words.push(enc_jal(1, rel));
    let expected_ra = call_pc + 4;

    emit_li(&mut words, 5, BASE_VADDR + SIG_OFF);
    words.push(enc_sw(5, 10, 0));
    let stop_pc = BASE_VADDR + HARNESS_OFF + (words.len() as u32) * 4;
    words.push(enc_jal(0, 0));

    for (i, &w) in words.iter().enumerate() {
        let p = HARNESS_OFF as usize + i * 4;
        image[p..p + 4].copy_from_slice(&w.to_le_bytes());
    }

    let elf_bytes = build_sail_exec_elf32(
        BASE_VADDR,
        BASE_VADDR + HARNESS_OFF,
        &image,
        sig_start,
        sig_end,
    );

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-v2-trap-sail-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let elf_path = tmp_dir.join("test.elf");
    let sig_path = tmp_dir.join("sig.txt");
    let trace_path = tmp_dir.join("trace.txt");
    std::fs::write(&elf_path, &elf_bytes).unwrap();

    let out = Command::new(sail_sim_path())
        .args([
            "--rv32",
            "--stop-at-pc",
            &format!("0x{stop_pc:08x}"),
            "--inst-limit",
            "20000",
            "--test-signature",
            sig_path.to_str().unwrap(),
            "--signature-granularity",
            "4",
            "--trace-instr",
            "--trace-exception",
            "--trace-output",
            trace_path.to_str().unwrap(),
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke sail_riscv_sim for trap run");

    let trace = std::fs::read_to_string(&trace_path).unwrap_or_default();
    let sig_txt = std::fs::read_to_string(&sig_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        out.status.success(),
        "Sail RISC-V trap run failed: status={:?}\nstdout={}\nstderr={}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let executed = parse_sail_instr_trace(&trace, "Sail v2 trap");
    assert!(
        executed.len() >= 2,
        "Sail v2 trap trace too short ({} lines)",
        executed.len()
    );
    let (trap_pc, trap_word) = executed[executed.len() - 1];
    assert_eq!(
        trap_word, JAL_ZERO_SELF_WORD,
        "Sail v2 trap must park on `jal x0, 0` (0x0000_006F), got 0x{trap_word:08X} at 0x{trap_pc:08X}"
    );
    assert_eq!(
        executed[executed.len() - 2],
        (trap_pc, JAL_ZERO_SELF_WORD),
        "Sail v2 trap must repeatedly spin at trap_pc=0x{trap_pc:08X}"
    );
    assert_ne!(trap_pc, stop_pc, "Sail v2 trap must not reach stop_pc");
    assert_ne!(trap_pc, expected_ra, "Sail v2 trap must not return to ra");
    assert!(
        trap_pc >= code_start && trap_pc + 4 <= code_end,
        "Sail v2 trap_pc=0x{trap_pc:08X} outside .text [0x{code_start:08X}, 0x{code_end:08X})"
    );
    assert!(
        !executed.iter().any(|&(pc, _)| pc == stop_pc || pc == expected_ra),
        "Sail v2 trap unexpectedly reached return/stop PC"
    );

    let mut final_mem = Vec::new();
    if m.mem_size > 0 {
        for line in sig_txt.lines() {
            let t = line.trim();
            if !t.is_empty() {
                let w = u32::from_str_radix(t, 16).unwrap();
                final_mem.extend_from_slice(&w.to_le_bytes());
            }
        }
        final_mem.truncate(m.mem_size as usize);
    }
    (trap_pc - code_start, final_mem)
}

fn boot_image_trap_on_rrs(
    m: &ModuleV2,
    cfg: magnetite_v2_validator::BootImageConfig,
    image_bytes: &[u8],
    halt_offset: u32,
    stub_bytes_len: u32,
    args: &[u64],
    init_mem: &[u8],
) -> (u32, Vec<u8>) {
    const RAM_SIZE: usize = 0xC000;
    let halt_pc = cfg.image_base.wrapping_add(halt_offset);
    let code_start = cfg.image_base.wrapping_add(stub_bytes_len);
    let image_end = cfg.image_base.wrapping_add(image_bytes.len() as u32);
    let args_bytes = flatten_entry_args_le(m, args);

    let mut ram = BasedRecordingRam::new_with_canaries(cfg.image_base, RAM_SIZE);
    ram.load_bytes_untracked(cfg.image_base, image_bytes);
    if !args_bytes.is_empty() {
        ram.load_bytes_untracked(cfg.args_base, &args_bytes);
    }
    if m.mem_size > 0 {
        ram.load_bytes_untracked(cfg.mem_base, init_mem);
    }

    let mut hart = HartState::new();
    hart.pc = cfg.image_base;
    for r in 1..32 {
        hart.registers[r] = 0xDEAD_0000u32 | (r as u32);
    }

    let mut steps = 0usize;
    let trap_pc = loop {
        assert!(
            steps < 200_000,
            "rrs-lib boot trap exceeded step limit at pc=0x{:08X}",
            hart.pc
        );
        assert_ne!(
            hart.pc, halt_pc,
            "rrs-lib boot trap unexpectedly reached halt_pc=0x{halt_pc:08X}"
        );
        let cur_pc = hart.pc;
        if cur_pc >= code_start && cur_pc + 4 <= image_end {
            let off = (cur_pc - cfg.image_base) as usize;
            if read_word_le(ram.slice(cfg.image_base, image_bytes.len()), off) == JAL_ZERO_SELF_WORD
            {
                break cur_pc;
            }
        }
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step()
            .unwrap_or_else(|e| panic!("rrs-lib boot faulted at pc=0x{cur_pc:08X}: {e:?}"));
        steps += 1;
    };

    assert_ne!(trap_pc, halt_pc);
    assert_ne!(trap_pc, hart.registers[1], "trap_pc must differ from ra");
    assert!(trap_pc >= code_start && trap_pc + 4 <= image_end);

    let parked_regs = hart.registers;
    let writes_at_trap = ram.writes.len();
    for _ in 0..3 {
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step().expect("boot trap jal x0, 0 must never fault");
        assert_eq!(hart.pc, trap_pc);
        assert_eq!(hart.registers, parked_regs);
        assert_eq!(ram.writes.len(), writes_at_trap);
    }

    let stack_low = cfg.stack_top - cfg.stack_budget;
    let mem_end = cfg.mem_base + m.mem_size;
    for &(addr, width) in &ram.writes {
        for b in 0..width as u32 {
            let ba = addr + b;
            let in_stack = ba >= stack_low && ba < cfg.stack_top;
            let in_mem = m.mem_size > 0 && ba >= cfg.mem_base && ba < mem_end;
            assert!(
                in_stack || in_mem,
                "rrs-lib boot trap: illegal write at 0x{ba:08X} outside stack/linear-mem"
            );
        }
    }
    assert_eq!(
        ram.slice(cfg.image_base, image_bytes.len()),
        image_bytes,
        "rrs-lib boot trap: flat image modified in RAM"
    );
    if !args_bytes.is_empty() {
        assert_eq!(
            ram.slice(cfg.args_base, args_bytes.len()),
            args_bytes.as_slice(),
            "rrs-lib boot trap: args block modified in RAM"
        );
    }
    let final_mem = if m.mem_size > 0 {
        ram.slice(cfg.mem_base, m.mem_size as usize).to_vec()
    } else {
        Vec::new()
    };
    (trap_pc, final_mem)
}

fn boot_image_trap_on_sail(
    m: &ModuleV2,
    cfg: magnetite_v2_validator::BootImageConfig,
    image_bytes: &[u8],
    halt_offset: u32,
    stub_bytes_len: u32,
    args: &[u64],
    init_mem: &[u8],
) -> (u32, Vec<u8>) {
    const RAM_SIZE: usize = 0xC000;
    let halt_pc = cfg.image_base.wrapping_add(halt_offset);
    let code_start = cfg.image_base.wrapping_add(stub_bytes_len);
    let image_end = cfg.image_base.wrapping_add(image_bytes.len() as u32);
    let args_bytes = flatten_entry_args_le(m, args);

    let mut ram = vec![0u8; RAM_SIZE];
    ram[0..image_bytes.len()].copy_from_slice(image_bytes);
    let args_off = (cfg.args_base - cfg.image_base) as usize;
    if !args_bytes.is_empty() {
        ram[args_off..args_off + args_bytes.len()].copy_from_slice(&args_bytes);
    }
    let mem_off = (cfg.mem_base - cfg.image_base) as usize;
    if m.mem_size > 0 {
        ram[mem_off..mem_off + init_mem.len()].copy_from_slice(init_mem);
    }

    let mem_aligned = ((m.mem_size + 3) / 4) * 4;
    let sig_start = cfg.image_base;
    let sig_end = cfg.mem_base + mem_aligned.max(4);
    let elf_bytes = build_sail_exec_elf32(
        cfg.image_base,
        cfg.image_base,
        &ram,
        sig_start,
        sig_end,
    );

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-v2-boot-trap-sail-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let elf_path = tmp_dir.join("boot.elf");
    let sig_path = tmp_dir.join("sig.txt");
    let trace_path = tmp_dir.join("trace.txt");
    std::fs::write(&elf_path, &elf_bytes).unwrap();

    let out = Command::new(sail_sim_path())
        .args([
            "--rv32",
            "--stop-at-pc",
            &format!("0x{halt_pc:08x}"),
            "--inst-limit",
            "20000",
            "--test-signature",
            sig_path.to_str().unwrap(),
            "--signature-granularity",
            "4",
            "--trace-instr",
            "--trace-exception",
            "--trace-output",
            trace_path.to_str().unwrap(),
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke sail_riscv_sim for boot trap run");

    let trace = std::fs::read_to_string(&trace_path).unwrap_or_default();
    let sig_txt = std::fs::read_to_string(&sig_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        out.status.success(),
        "Sail boot trap failed: status={:?}\nstdout={}\nstderr={}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let executed = parse_sail_instr_trace(&trace, "Sail boot trap");
    assert!(executed.len() >= 2);
    let (trap_pc, trap_word) = executed[executed.len() - 1];
    assert_eq!(trap_word, JAL_ZERO_SELF_WORD);
    assert_eq!(executed[executed.len() - 2], (trap_pc, JAL_ZERO_SELF_WORD));
    assert_ne!(trap_pc, halt_pc);
    assert!(
        trap_pc >= code_start && trap_pc + 4 <= image_end,
        "Sail boot trap_pc=0x{trap_pc:08X} outside .text [0x{code_start:08X}, 0x{image_end:08X})"
    );
    assert!(!executed.iter().any(|&(pc, _)| pc == halt_pc));

    let mut sig_bytes = Vec::new();
    for line in sig_txt.lines() {
        let t = line.trim();
        if !t.is_empty() {
            let w = u32::from_str_radix(t, 16).unwrap();
            sig_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    assert_eq!(
        &sig_bytes[0..image_bytes.len()],
        image_bytes,
        "Sail boot trap: flat image modified in RAM"
    );
    if !args_bytes.is_empty() {
        assert_eq!(
            &sig_bytes[args_off..args_off + args_bytes.len()],
            args_bytes.as_slice(),
            "Sail boot trap: args block modified in RAM"
        );
    }
    let final_mem = if m.mem_size > 0 {
        sig_bytes[mem_off..mem_off + m.mem_size as usize].to_vec()
    } else {
        Vec::new()
    };
    (trap_pc, final_mem)
}

fn build_trap_with_store_fixture(feature_flags: u32) -> ModuleV2 {
    use magnetite_ir_v2::validate_v2_module;
    let m = ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags,
        mem_size: 16,
        entry_func: 0,
        functions: vec![FunctionV2 {
            name: b"guard_store_or_trap".to_vec(),
            value_types: vec![
                IntTy::U32, // 0: cond
                IntTy::U32, // 1: val
                IntTy::U32, // 2: addr0 = 0
                IntTy::U32, // 3: marker0 = 0x11223344
                IntTy::U32, // 4: addr4 = 4
                IntTy::U32, // 5: ok_marker = 0xCAFEBABE
                IntTy::U32, // 6: one = 1
                IntTy::U32, // 7: ret_val = val + 1
                IntTy::U32, // 8: addr8 = 8
                IntTy::U32, // 9: trap_marker = 0xDEADBEEF
                IntTy::U32, // 10: block1 param (val)
            ],
            param_count: 2,
            ret_ty: IntTy::U32,
            blocks: vec![
                BlockV2 {
                    params: vec![0, 1],
                    instrs: vec![
                        InstrV2::Const { dst: 2, ty: IntTy::U32, val: 0 },
                        InstrV2::Const { dst: 3, ty: IntTy::U32, val: 0x1122_3344 },
                        InstrV2::Store { width: MemWidth::Word, addr: 2, val: 3 },
                    ],
                    term: TermV2::BrIf {
                        cond: 0,
                        then_target: 1,
                        then_args: vec![1],
                        else_target: 2,
                        else_args: vec![],
                    },
                },
                BlockV2 {
                    params: vec![10],
                    instrs: vec![
                        InstrV2::Const { dst: 4, ty: IntTy::U32, val: 4 },
                        InstrV2::Const { dst: 5, ty: IntTy::U32, val: 0xCAFE_BABE },
                        InstrV2::Store { width: MemWidth::Word, addr: 4, val: 5 },
                        InstrV2::Const { dst: 6, ty: IntTy::U32, val: 1 },
                        InstrV2::Binary {
                            dst: 7,
                            op: BinOpV2::Add,
                            op_ty: IntTy::U32,
                            lhs: 10,
                            rhs: 6,
                        },
                    ],
                    term: TermV2::Return { val: 7 },
                },
                BlockV2 {
                    params: vec![],
                    instrs: vec![
                        InstrV2::Const { dst: 8, ty: IntTy::U32, val: 8 },
                        InstrV2::Const { dst: 9, ty: IntTy::U32, val: 0xDEAD_BEEF },
                        InstrV2::Store { width: MemWidth::Word, addr: 8, val: 9 },
                    ],
                    term: TermV2::Trap,
                },
            ],
        }],
    };
    if feature_flags == magnetite_ir_v2::MINI_IR_V2_FEATURE_TRAP {
        assert!(validate_v2_module(&m));
    }
    m
}

#[test]
fn v2_trap_direct_and_boot_image_on_sail_and_rrs() {
    use magnetite_cli::cert_v2::DEFAULT_BOOT_IMAGE_CONFIG;
    use magnetite_ir_v2::{EvalErrorV2, MINI_IR_V2_FEATURE_TRAP};
    use magnetite_v2_validator::{
        build_rv32i_v2_boot_image, extract_rv32i_v2_boot_branch_trace,
        extract_rv32i_v2_branch_trace, validate_rv32i_v2, Rv32iBootBranchTraceKind,
        Rv32iBranchTraceKind,
    };

    let m = build_trap_with_store_fixture(MINI_IR_V2_FEATURE_TRAP);
    let art = compile_v2_verified(&m).expect("trap fixture passes Gate 1 + Gate 2");
    validate_disassembly_v2(&art.code_bytes);

    let cfg = DEFAULT_BOOT_IMAGE_CONFIG;
    let boot = build_rv32i_v2_boot_image(
        &m,
        &art.opt_module,
        &art.opt_cert,
        &art.plan,
        &art.code_bytes,
        cfg,
    )
    .expect("trap fixture builds verified boot image");
    validate_disassembly_v2(&boot.image_bytes);

    // 1. Non-trapping path: direct .text + boot image match eval_v2_module on both engines.
    let init_mem = [0u8; 16];
    let (ok_art, _) = cross_check_v2(&m, 0, &[1, 41], &init_mem, 100);
    assert_eq!(ok_art.code_bytes, art.code_bytes);
    let expected_ok = eval_v2_module(&m, 0, &[1, 41], &init_mem, 100).unwrap();
    let (rrs_ok, rrs_ok_mem, _) =
        boot_image_on_rrs(&m, cfg, &boot.image_bytes, boot.halt_offset, &[1, 41], &init_mem);
    let (sail_ok, sail_ok_mem) =
        boot_image_on_sail(&m, cfg, &boot.image_bytes, boot.halt_offset, &[1, 41], &init_mem);
    assert_eq!(rrs_ok, expected_ok.value);
    assert_eq!(sail_ok, expected_ok.value);
    assert_eq!(rrs_ok_mem, expected_ok.mem);
    assert_eq!(sail_ok_mem, expected_ok.mem);

    // 2. Trapping path: direct .text + boot image trap cleanly at inline `jal x0, 0` inside .text
    //    and preserve pre-trap linear memory stores (addr 0 and addr 8), leaving addr 4 untouched.
    assert_eq!(
        eval_v2_module(&m, 0, &[0, 41], &init_mem, 100),
        Err(EvalErrorV2::Trapped)
    );
    let mut expected_trap_mem = [0u8; 16];
    expected_trap_mem[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    expected_trap_mem[8..12].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());

    let (rrs_trap_off, rrs_trap_mem, _) = run_v2_trap_on_rrs(&m, &art, 0, &[0, 41], &init_mem);
    let (sail_trap_off, sail_trap_mem) = run_v2_trap_on_sail(&m, &art, 0, &[0, 41], &init_mem);
    assert_eq!(rrs_trap_off, sail_trap_off, "Sail and rrs-lib trap offsets must match");
    assert_eq!(rrs_trap_mem, expected_trap_mem);
    assert_eq!(sail_trap_mem, expected_trap_mem);

    let (rrs_boot_trap_pc, rrs_boot_trap_mem) = boot_image_trap_on_rrs(
        &m,
        cfg,
        &boot.image_bytes,
        boot.halt_offset,
        boot.stub_bytes_len,
        &[0, 41],
        &init_mem,
    );
    let (sail_boot_trap_pc, sail_boot_trap_mem) = boot_image_trap_on_sail(
        &m,
        cfg,
        &boot.image_bytes,
        boot.halt_offset,
        boot.stub_bytes_len,
        &[0, 41],
        &init_mem,
    );
    assert_eq!(rrs_boot_trap_pc, sail_boot_trap_pc);
    assert_eq!(
        rrs_boot_trap_pc,
        cfg.image_base + boot.stub_bytes_len + rrs_trap_off
    );
    assert_eq!(rrs_boot_trap_mem, expected_trap_mem);
    assert_eq!(sail_boot_trap_mem, expected_trap_mem);

    // 3. Branch traceability: BrIf targeting a Trap block maps `else_edge_pc` directly to the trap
    //    block's `start_idx`, and the trap block's ending `jal x0, 0` matches `rrs_trap_off`.
    let text_trace = extract_rv32i_v2_branch_trace(
        &m,
        &art.opt_module,
        &art.opt_cert,
        &art.plan,
        &art.code_bytes,
    )
    .expect("trap fixture text branch trace");
    assert_eq!(text_trace.len(), 1);
    match text_trace[0].kind {
        Rv32iBranchTraceKind::Emitted { else_edge_pc_offset, .. } => {
            assert!(
                else_edge_pc_offset <= rrs_trap_off,
                "else_edge_pc_offset={else_edge_pc_offset} must precede/equal trap jal x0, 0 offset={rrs_trap_off}"
            );
            assert_eq!(read_word_le(&art.code_bytes, rrs_trap_off as usize), JAL_ZERO_SELF_WORD);
        }
        other => panic!("expected Emitted BrIf targeting Trap block, got {other:?}"),
    }
    let boot_trace = extract_rv32i_v2_boot_branch_trace(
        &m,
        &art.opt_module,
        &art.opt_cert,
        &art.plan,
        &art.code_bytes,
        cfg,
    )
    .expect("trap fixture boot branch trace");
    assert_eq!(boot_trace.len(), 1);
    match boot_trace[0].kind {
        Rv32iBootBranchTraceKind::Emitted { else_edge_pc, .. } => {
            let expected_else_pc =
                cfg.image_base + boot.stub_bytes_len + match text_trace[0].kind {
                    Rv32iBranchTraceKind::Emitted { else_edge_pc_offset, .. } => else_edge_pc_offset,
                    _ => unreachable!(),
                };
            assert_eq!(else_edge_pc, expected_else_pc);
            assert!(else_edge_pc <= rrs_boot_trap_pc);
        }
        other => panic!("expected Emitted boot BrIf targeting Trap block, got {other:?}"),
    }

    // 4. Focused Gate 2 negative check: mutating the emitted `jal x0, 0` word must fail closed.
    let mut tampered = art.code_bytes.clone();
    let off = rrs_trap_off as usize;
    tampered[off..off + 4].copy_from_slice(&enc_jal(0, 4).to_le_bytes());
    assert!(
        !validate_rv32i_v2(&art.opt_module, &art.plan, &tampered),
        "Gate 2 must reject mutated trap instruction"
    );

    // 5. Baseline pipeline also compiles cleanly and matches.
    let base_art = compile_v2_baseline(&m).expect("trap fixture passes baseline pipeline");
    let (base_trap_off, base_trap_mem, _) =
        run_v2_trap_on_rrs(&m, &base_art, 0, &[0, 41], &init_mem);
    assert_eq!(
        read_word_le(&base_art.code_bytes, base_trap_off as usize),
        JAL_ZERO_SELF_WORD
    );
    assert_eq!(base_trap_mem, expected_trap_mem);
}

#[test]
fn v2_trap_mni2_cli_roundtrip_and_missing_flag_rejected() {
    use magnetite_cli::cert_v2::DEFAULT_BOOT_IMAGE_CONFIG;
    use magnetite_ir_v2::{
        decode_module_v2, encode_module_v2, validate_v2_module, MINI_IR_V2_FEATURE_TRAP,
    };
    use magnetite_v2_validator::build_rv32i_v2_boot_image;

    let m = build_trap_with_store_fixture(MINI_IR_V2_FEATURE_TRAP);
    let art = compile_v2_verified(&m).unwrap();
    let boot = build_rv32i_v2_boot_image(
        &m,
        &art.opt_module,
        &art.opt_cert,
        &art.plan,
        &art.code_bytes,
        DEFAULT_BOOT_IMAGE_CONFIG,
    )
    .unwrap();

    let ir_bytes = encode_module_v2(&m);
    assert_eq!(decode_module_v2(&ir_bytes), Some(m.clone()));

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-v2-trap-cli-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let in_ir = tmp_dir.join("trap.mni2");
    let out_dump = tmp_dir.join("trap_out.mni2");
    let out_bin = tmp_dir.join("trap.bin");
    let out_boot = tmp_dir.join("trap.boot.bin");
    std::fs::write(&in_ir, &ir_bytes).unwrap();

    let out = Command::new("cargo")
        .current_dir(repo_root())
        .args([
            "run",
            "--quiet",
            "-p",
            "magnetite-cli",
            "--",
            "compile-rv32i-v2",
            "--in-ir",
            in_ir.to_str().unwrap(),
            "--dump-ir",
            out_dump.to_str().unwrap(),
            "--out-bin",
            out_bin.to_str().unwrap(),
            "--out-boot-img",
            out_boot.to_str().unwrap(),
        ])
        .output()
        .expect("invoke magnetite-cli on trap .mni2");
    assert!(
        out.status.success(),
        "CLI --in-ir failed on valid trap .mni2:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(std::fs::read(&out_dump).unwrap(), ir_bytes);
    assert_eq!(std::fs::read(&out_bin).unwrap(), art.code_bytes);
    assert_eq!(std::fs::read(&out_boot).unwrap(), boot.image_bytes);

    // Same trap-bearing module with `feature_flags = 0` must decode structurally but fail
    // `validate_v2_module` and fail closed in CLI `--in-ir` without writing outputs.
    let unflagged = build_trap_with_store_fixture(0);
    let unflagged_bytes = encode_module_v2(&unflagged);
    assert_eq!(decode_module_v2(&unflagged_bytes), Some(unflagged.clone()));
    assert!(!validate_v2_module(&unflagged));

    let bad_ir = tmp_dir.join("trap_no_flag.mni2");
    let forbidden_bin = tmp_dir.join("forbidden.bin");
    let forbidden_dump = tmp_dir.join("forbidden.mni2");
    std::fs::write(&bad_ir, &unflagged_bytes).unwrap();
    let bad_out = Command::new("cargo")
        .current_dir(repo_root())
        .args([
            "run",
            "--quiet",
            "-p",
            "magnetite-cli",
            "--",
            "compile-rv32i-v2",
            "--in-ir",
            bad_ir.to_str().unwrap(),
            "--dump-ir",
            forbidden_dump.to_str().unwrap(),
            "--out-bin",
            forbidden_bin.to_str().unwrap(),
        ])
        .output()
        .expect("invoke magnetite-cli on unflagged trap .mni2");
    assert!(
        !bad_out.status.success(),
        "CLI --in-ir must reject trap-bearing module with feature_flags = 0"
    );
    assert!(!forbidden_bin.exists());
    assert!(!forbidden_dump.exists());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
