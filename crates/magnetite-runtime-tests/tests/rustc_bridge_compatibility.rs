//! End-to-end dual-engine compatibility tests for `rustc_codegen_magnetite`.
//!
//! Builds the real `rustc -Z codegen-backend=librustc_codegen_magnetite.{dylib,so}` dylib on
//! pinned `nightly-2026-11-25`, compiles real `#![no_std]` Rust `.rs` fixture crates at BOTH
//! `-C opt-level=0` and `-C opt-level=2` through:
//!   `rustc` MIR -> `MiniIR v2` -> untrusted `magnetite-v2-opt`
//!   -> **Lean-verified Gate 1 (`validate_ir_opt`) & Gate 2 (`validate_rv32i_v2`)**
//!   -> direct RV32I `.text` bytes & `ET_REL` ELF32 `.o`,
//! checks `riscv-decode` disassembly and `ET_REL` ELF32 integrity, confirms unsupported Rust
//! (`f32`) is cleanly rejected, and executes EVERY compiled Rust function on TWO independent
//! RV32I engines:
//!   1. Pinned official RISC-V International Sail golden reference simulator (`sail-riscv` v0.17);
//!   2. Pure-Rust `rrs-lib = 0.1.0` with unified RAM, write-journal stack+linear-memory isolation,
//!      callee-saved register verification, and `.text` immutability checks;
//! asserting exact bit-for-bit agreement with native Rust!

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use magnetite_ir_v2::IntTy;
use riscv_decode::Instruction as DecodedInstr;
use rrs_lib::instruction_executor::InstructionExecutor;
use rrs_lib::{HartState, MemAccessSize, Memory};

const NIGHTLY_TOOLCHAIN: &str = "nightly-2026-11-25";
const RV32I_TARGET: &str = "riscv32i-unknown-none-elf";
const CALLEE_SAVED_REGS: [usize; 12] = [8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27];
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static BUILT_BACKEND: OnceLock<PathBuf> = OnceLock::new();
static CLI_RUN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
                .expect("failed to invoke cargo for rustc_codegen_magnetite");
            assert!(
                out.status.success(),
                "failed to build rustc_codegen_magnetite:\nstdout={}\nstderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let ext = if cfg!(target_os = "macos") {
                "dylib"
            } else {
                "so"
            };
            let dylib = crate_dir.join(format!("target/release/librustc_codegen_magnetite.{ext}"));
            assert!(
                dylib.is_file(),
                "expected built backend dylib at {}",
                dylib.display()
            );
            dylib
        })
        .as_path()
}

#[derive(Clone, Debug)]
struct CompiledFuncMeta {
    entry_idx: u32,
    entry_byte_offset: u32,
    param_types: Vec<IntTy>,
    ret_ty: IntTy,
}

#[derive(Clone, Debug)]
struct CompiledRustFixture {
    code_bytes: Vec<u8>,
    mem_size: u32,
    feature_flags: u32,
    funcs: BTreeMap<String, CompiledFuncMeta>,
}

fn parse_int_ty(s: &str) -> IntTy {
    match s {
        "u8" => IntTy::U8,
        "i8" => IntTy::I8,
        "u16" => IntTy::U16,
        "i16" => IntTy::I16,
        "u32" => IntTy::U32,
        "i32" => IntTy::I32,
        "u64" => IntTy::U64,
        "i64" => IntTy::I64,
        other => panic!("unexpected IntTy in manifest: {other}"),
    }
}

/// Minimal zero-dependency parser for the deterministic pretty-printed manifest emitted by
/// `rustc_codegen_magnetite`.
fn parse_manifest(json: &str) -> (u32, bool, bool, BTreeMap<String, CompiledFuncMeta>) {
    let mut mem_size = 0u32;
    let mut gate1 = false;
    let mut gate2 = false;
    let mut funcs = BTreeMap::new();

    let lines: Vec<&str> = json.lines().map(str::trim).collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("\"mem_size\":") {
            mem_size = rest.trim().trim_end_matches(',').parse().unwrap();
        } else if let Some(rest) = line.strip_prefix("\"gate1_ir_opt_verified\":") {
            gate1 = rest.trim().trim_end_matches(',') == "true";
        } else if let Some(rest) = line.strip_prefix("\"gate2_rv32i_binary_verified\":") {
            gate2 = rest.trim().trim_end_matches(',') == "true";
        } else if line.starts_with("\"name\":") {
            let name = line
                .strip_prefix("\"name\":")
                .unwrap()
                .trim()
                .trim_end_matches(',')
                .trim_matches('"')
                .to_string();
            let mut entry_idx = 0u32;
            let mut entry_byte_offset = 0u32;
            let mut param_types = Vec::new();
            let mut ret_ty = IntTy::U32;
            i += 1;
            while i < lines.len() && !lines[i].starts_with('}') {
                let l = lines[i];
                if let Some(rest) = l.strip_prefix("\"entry_idx\":") {
                    entry_idx = rest.trim().trim_end_matches(',').parse().unwrap();
                } else if let Some(rest) = l.strip_prefix("\"entry_byte_offset\":") {
                    entry_byte_offset = rest.trim().trim_end_matches(',').parse().unwrap();
                } else if let Some(rest) = l.strip_prefix("\"ret_ty\":") {
                    let s = rest.trim().trim_end_matches(',').trim_matches('"');
                    ret_ty = parse_int_ty(s);
                } else if l.starts_with("\"param_types\":") {
                    if !l.contains("[]") {
                        i += 1;
                        while i < lines.len() && !lines[i].starts_with(']') {
                            let s = lines[i].trim_end_matches(',').trim_matches('"');
                            if !s.is_empty() {
                                param_types.push(parse_int_ty(s));
                            }
                            i += 1;
                        }
                    }
                }
                i += 1;
            }
            funcs.insert(
                name,
                CompiledFuncMeta {
                    entry_idx,
                    entry_byte_offset,
                    param_types,
                    ret_ty,
                },
            );
        }
        i += 1;
    }

    (mem_size, gate1, gate2, funcs)
}

fn compile_rust_fixture(fixture_file: &str, opt_level: &str) -> CompiledRustFixture {
    compile_rust_fixture_with_flags(fixture_file, opt_level, false)
}

fn compile_rust_fixture_with_flags(
    fixture_file: &str,
    opt_level: &str,
    overflow_checks: bool,
) -> CompiledRustFixture {
    let dylib = backend_dylib_path();
    let src = repo_root()
        .join("crates/rustc_codegen_magnetite/fixtures")
        .join(fixture_file);
    assert!(src.is_file(), "fixture missing: {}", src.display());

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-bridge-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let out_obj = tmp_dir.join("out.o");
    let ir_path = tmp_dir.join("out.mni2");
    let ovf_arg = if overflow_checks {
        "overflow-checks=on"
    } else {
        "overflow-checks=off"
    };

    let out = Command::new("rustc")
        .env("MAGNETITE_DUMP_IR", ir_path.to_str().unwrap())
        .args([
            &format!("+{NIGHTLY_TOOLCHAIN}"),
            &format!("--target={RV32I_TARGET}"),
            "-Z",
            &format!("codegen-backend={}", dylib.display()),
            "--crate-type=lib",
            "--edition=2021",
            "-C",
            &format!("opt-level={opt_level}"),
            "-C",
            ovf_arg,
            "-C",
            "panic=abort",
            "-o",
            out_obj.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke rustc");

    assert!(
        out.status.success(),
        "rustc_codegen_magnetite failed on {fixture_file} (-C opt-level={opt_level} -C {ovf_arg}):\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let bin_path = out_obj.with_extension("rv32i.bin");
    let elf_path = out_obj.with_extension("rv32i.o");
    let manifest_path = out_obj.with_extension("manifest.json");

    let code_bytes = std::fs::read(&bin_path).expect("missing .rv32i.bin");
    let elf_bytes = std::fs::read(&elf_path).expect("missing .rv32i.o");
    let primary_bytes = std::fs::read(&out_obj).expect("missing primary -o file");
    assert_eq!(
        elf_bytes, primary_bytes,
        "primary -o output must match .rv32i.o byte-for-byte"
    );
    let ir_bytes = std::fs::read(&ir_path).expect("missing MAGNETITE_DUMP_IR output");
    let decoded_ir = magnetite_ir_v2::decode_module_v2(&ir_bytes)
        .expect("dumped .mni2 must decode cleanly");
    assert_eq!(
        magnetite_ir_v2::encode_module_v2(&decoded_ir),
        ir_bytes,
        "dumped .mni2 must round-trip canonically"
    );
    let feature_flags = decoded_ir.feature_flags;
    let manifest_json = std::fs::read_to_string(&manifest_path).expect("missing .manifest.json");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let (mem_size, gate1, gate2, funcs) = parse_manifest(&manifest_json);
    assert!(gate1, "Gate 1 (validate_ir_opt) must be verified");
    assert!(gate2, "Gate 2 (validate_rv32i_v2) must be verified");

    // Independently parse emitted ET_REL ELF32 via `object`, checking header, `.text`, and every
    // global `STT_FUNC` symbol's exact name, `.text` binding, and `st_value == entry_byte_offset`.
    {
        use object::elf;
        use object::read::elf::{ElfFile32, FileHeader};
        use object::{LittleEndian, Object, ObjectSection, ObjectSymbol, SymbolKind, SymbolSection};

        let elf_file = ElfFile32::<LittleEndian>::parse(elf_bytes.as_slice())
            .unwrap_or_else(|e| panic!("independent ELF32 parse failed on {fixture_file}: {e}"));
        let hdr = elf_file.elf_header();
        assert_eq!(hdr.e_type(LittleEndian), elf::ET_REL);
        assert_eq!(hdr.e_machine(LittleEndian), elf::EM_RISCV);
        assert_eq!(hdr.e_entry(LittleEndian), 0);

        let text_sec = elf_file.section_by_name(".text").expect("missing .text section");
        assert_eq!(
            text_sec.data().expect("read .text"),
            code_bytes.as_slice(),
            "ELF .text must be byte-for-byte identical to verified .rv32i.bin"
        );
        assert_eq!(
            &elf_bytes[52..52 + code_bytes.len()],
            code_bytes.as_slice(),
            "ELF .text file offset 52 must carry verbatim .rv32i.bin"
        );

        let mut sym_map: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        for sym in elf_file.symbols() {
            let raw = sym.elf_symbol();
            if raw.st_bind() == elf::STB_GLOBAL && raw.st_type() == elf::STT_FUNC {
                assert_eq!(sym.kind(), SymbolKind::Text);
                assert_eq!(sym.section(), SymbolSection::Section(text_sec.index()));
                let sname = sym.name().expect("valid UTF-8 symbol").to_string();
                let prev = sym_map.insert(sname.clone(), (sym.address(), sym.size()));
                assert!(prev.is_none(), "duplicate global ELF symbol `{sname}`");
            }
        }
        assert_eq!(
            sym_map.len(),
            funcs.len(),
            "ELF global STT_FUNC count must match manifest functions"
        );
        for (name, meta) in &funcs {
            let &(addr, size) = sym_map
                .get(name)
                .unwrap_or_else(|| panic!("ELF .symtab missing global STT_FUNC `{name}`"));
            assert_eq!(
                addr, meta.entry_byte_offset as u64,
                "ELF symbol `{name}` st_value ({addr}) != entry_byte_offset ({})",
                meta.entry_byte_offset
            );
            assert!(size > 0 && (addr as usize) + (size as usize) <= code_bytes.len());
        }
    }

    validate_disassembly(&code_bytes);

    CompiledRustFixture {
        code_bytes,
        mem_size,
        feature_flags,
        funcs,
    }
}

fn validate_disassembly(code_bytes: &[u8]) {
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
            other => panic!("non-RV32I instruction at offset {}: {other:?}", idx * 4),
        }
    }
}

// ============================================================================
// Dual-engine execution helpers (rrs-lib + Official Sail RISC-V v0.17)
// ============================================================================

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

fn pack_abi_args(
    mem_size: u32,
    param_types: &[IntTy],
    args: &[u64],
    mem_base: u32,
) -> Vec<u32> {
    assert_eq!(param_types.len(), args.len());
    let mut regs = Vec::new();
    if mem_size > 0 {
        regs.push(mem_base);
    }
    for (&ty, &val) in param_types.iter().zip(args.iter()) {
        let masked = magnetite_ir_v2::mask_val(ty, val);
        regs.push(masked as u32);
        if ty.is_64() {
            regs.push((masked >> 32) as u32);
        }
    }
    assert!(regs.len() <= 8);
    regs
}

fn run_on_rrs(
    fixture: &CompiledRustFixture,
    func_name: &str,
    args: &[u64],
    init_mem: &[u8],
) -> (u64, Vec<u8>) {
    const BASE_PC: u32 = 0x1000;
    const RETURN_PC: u32 = 0x0200;
    const STACK_BUDGET: u32 = 0x2000;

    let code_span = ((fixture.code_bytes.len() as u32 + 0xFFF) & !0xFFF).max(0x4000);
    let init_sp = BASE_PC + code_span + 0x3000;
    let mem_base = init_sp + 0x2000;
    let mem_span = ((fixture.mem_size + 0xFFF) & !0xFFF).max(0x2000);
    let ram_size = (mem_base + mem_span) as usize;

    let meta = fixture
        .funcs
        .get(func_name)
        .unwrap_or_else(|| panic!("function `{func_name}` missing from manifest"));
    assert_eq!(meta.entry_byte_offset, meta.entry_idx * 4);

    let mut ram = RecordingRam::new_with_canaries(ram_size);
    ram.load_bytes_untracked(BASE_PC, &fixture.code_bytes);
    if fixture.mem_size > 0 {
        assert_eq!(init_mem.len(), fixture.mem_size as usize);
        ram.load_bytes_untracked(mem_base, init_mem);
    }

    let abi_args = pack_abi_args(fixture.mem_size, &meta.param_types, args, mem_base);
    let mut hart = HartState::new();
    hart.pc = BASE_PC + meta.entry_byte_offset;
    hart.registers[1] = RETURN_PC;
    hart.registers[2] = init_sp;
    for (i, &w) in abi_args.iter().enumerate() {
        hart.registers[10 + i] = w;
    }
    for &r in &CALLEE_SAVED_REGS {
        hart.registers[r] = sentinel_for_reg(r);
    }

    let mut steps = 0usize;
    while hart.pc != RETURN_PC {
        assert!(
            steps < 200_000,
            "rrs-lib exceeded step limit in `{func_name}` at pc=0x{:08X}",
            hart.pc
        );
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step()
            .unwrap_or_else(|e| panic!("rrs-lib trapped in `{func_name}` at pc=0x{:08X}: {e:?}", hart.pc));
        steps += 1;
    }

    assert_eq!(hart.registers[0], 0);
    assert_eq!(hart.registers[1], RETURN_PC);
    assert_eq!(hart.registers[2], init_sp);
    for &r in &CALLEE_SAVED_REGS {
        assert_eq!(
            hart.registers[r],
            sentinel_for_reg(r),
            "callee-saved x{r} clobbered in `{func_name}`"
        );
    }

    let stack_low = init_sp - STACK_BUDGET;
    let mem_end = mem_base + fixture.mem_size;
    for &(addr, width) in &ram.writes {
        for b in 0..width as u32 {
            let ba = addr + b;
            let in_stack = ba >= stack_low && ba < init_sp;
            let in_mem = fixture.mem_size > 0 && ba >= mem_base && ba < mem_end;
            assert!(
                in_stack || in_mem,
                "rrs-lib: illegal write at 0x{ba:08X} in `{func_name}`"
            );
        }
    }
    assert_eq!(
        &ram.data[BASE_PC as usize..BASE_PC as usize + fixture.code_bytes.len()],
        fixture.code_bytes.as_slice(),
        "rrs-lib: .text modified in unified RAM"
    );

    let ret_val = if meta.ret_ty.is_64() {
        (hart.registers[10] as u64) | ((hart.registers[11] as u64) << 32)
    } else {
        magnetite_ir_v2::mask_val(meta.ret_ty, hart.registers[10] as u64)
    };
    let final_mem = if fixture.mem_size > 0 {
        ram.data[mem_base as usize..mem_end as usize].to_vec()
    } else {
        Vec::new()
    };
    (ret_val, final_mem)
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
    symtab.extend_from_slice(&[0u8; 16]);
    for (name_off, val) in [(1u32, sig_start), (17u32, sig_end)] {
        symtab.extend_from_slice(&name_off.to_le_bytes());
        symtab.extend_from_slice(&val.to_le_bytes());
        symtab.extend_from_slice(&0u32.to_le_bytes());
        symtab.push(1 << 4);
        symtab.push(0);
        symtab.extend_from_slice(&0xFFF1u16.to_le_bytes());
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
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&243u16.to_le_bytes());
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

    let ph = ehdr_size as usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 4..ph + 8].copy_from_slice(&seg_file_off.to_le_bytes());
    elf[ph + 8..ph + 12].copy_from_slice(&base_vaddr.to_le_bytes());
    elf[ph + 12..ph + 16].copy_from_slice(&base_vaddr.to_le_bytes());
    elf[ph + 16..ph + 20].copy_from_slice(&(image.len() as u32).to_le_bytes());
    elf[ph + 20..ph + 24].copy_from_slice(&(image.len() as u32).to_le_bytes());
    elf[ph + 24..ph + 28].copy_from_slice(&7u32.to_le_bytes());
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

fn run_on_sail(
    fixture: &CompiledRustFixture,
    func_name: &str,
    args: &[u64],
    init_mem: &[u8],
) -> (u64, Vec<u8>) {
    const BASE_VADDR: u32 = 0x8000_0000;
    const CODE_OFF: u32 = 0x0000;
    let harness_off: u32 = ((fixture.code_bytes.len() as u32 + 0xFFF) & !0xFFF).max(0x4000);
    let stack_top_off: u32 = harness_off + 0x4000;
    let sig_off: u32 = harness_off + 0x5000;
    let mem_aligned = ((fixture.mem_size + 3) / 4) * 4;
    let image_size: usize = (sig_off + 0x1000 + mem_aligned) as usize;

    let meta = fixture.funcs.get(func_name).unwrap();
    let lin_mem_off: u32 = sig_off + 64;
    let lin_mem_vaddr = BASE_VADDR + lin_mem_off;
    let sig_start = BASE_VADDR + sig_off;
    let sig_end = BASE_VADDR + lin_mem_off + mem_aligned;

    let mut image = vec![0u8; image_size];
    image[CODE_OFF as usize..CODE_OFF as usize + fixture.code_bytes.len()]
        .copy_from_slice(&fixture.code_bytes);
    if fixture.mem_size > 0 {
        image[lin_mem_off as usize..lin_mem_off as usize + init_mem.len()]
            .copy_from_slice(init_mem);
    }

    let abi_args = pack_abi_args(fixture.mem_size, &meta.param_types, args, lin_mem_vaddr);
    let mut words: Vec<u32> = Vec::new();
    emit_li(&mut words, 2, BASE_VADDR + stack_top_off);
    for &r in &CALLEE_SAVED_REGS {
        emit_li(&mut words, r as u32, sentinel_for_reg(r));
    }
    for (i, &w) in abi_args.iter().enumerate() {
        emit_li(&mut words, 10 + i as u32, w);
    }
    let call_pc = BASE_VADDR + harness_off + (words.len() as u32) * 4;
    let target_pc = BASE_VADDR + CODE_OFF + meta.entry_byte_offset;
    words.push(enc_jal(1, (target_pc as i64 - call_pc as i64) as i32));
    let expected_ra = call_pc + 4;

    emit_li(&mut words, 5, sig_start);
    words.push(enc_sw(5, 10, 0));
    words.push(enc_sw(5, 11, 4));
    words.push(enc_sw(5, 2, 8));
    words.push(enc_sw(5, 1, 12));
    for (i, &r) in CALLEE_SAVED_REGS.iter().enumerate() {
        words.push(enc_sw(5, r as u32, 16 + (i as i32) * 4));
    }
    let stop_pc = BASE_VADDR + harness_off + (words.len() as u32) * 4;
    words.push(enc_jal(0, 0));

    for (i, &w) in words.iter().enumerate() {
        let p = harness_off as usize + i * 4;
        image[p..p + 4].copy_from_slice(&w.to_le_bytes());
    }

    let elf_bytes = build_sail_exec_elf32(
        BASE_VADDR,
        BASE_VADDR + harness_off,
        &image,
        sig_start,
        sig_end,
    );

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-sail-{pid}-{uid}"));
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
        "Sail RISC-V failed in `{func_name}`: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        trace.trim().is_empty(),
        "Sail RISC-V raised unexpected trap in `{func_name}`:\n{trace}"
    );

    let sig_words: Vec<u32> = sig_txt
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| u32::from_str_radix(l, 16).unwrap())
        .collect();
    assert!(sig_words.len() >= 16);

    let a0 = sig_words[0];
    let a1 = sig_words[1];
    let sp = sig_words[2];
    let ra = sig_words[3];
    assert_eq!(sp, BASE_VADDR + stack_top_off, "Sail: sp not restored");
    assert_eq!(ra, expected_ra, "Sail: ra mismatch");
    for (i, &r) in CALLEE_SAVED_REGS.iter().enumerate() {
        assert_eq!(
            sig_words[4 + i],
            sentinel_for_reg(r),
            "Sail: callee-saved x{r} clobbered in `{func_name}`"
        );
    }

    let ret_val = if meta.ret_ty.is_64() {
        (a0 as u64) | ((a1 as u64) << 32)
    } else {
        magnetite_ir_v2::mask_val(meta.ret_ty, a0 as u64)
    };
    let mut final_mem = Vec::new();
    if fixture.mem_size > 0 {
        for &w in &sig_words[16..] {
            final_mem.extend_from_slice(&w.to_le_bytes());
        }
        final_mem.truncate(fixture.mem_size as usize);
    }
    (ret_val, final_mem)
}

const JAL_ZERO_SELF_WORD: u32 = 0x0000_006F;

fn run_trap_on_rrs(
    fixture: &CompiledRustFixture,
    func_name: &str,
    args: &[u64],
    init_mem: &[u8],
) -> u32 {
    const BASE_PC: u32 = 0x1000;
    const RETURN_PC: u32 = 0x0200;
    const STACK_BUDGET: u32 = 0x2000;

    let code_end = BASE_PC + fixture.code_bytes.len() as u32;
    let code_span = ((fixture.code_bytes.len() as u32 + 0xFFF) & !0xFFF).max(0x4000);
    let init_sp = BASE_PC + code_span + 0x3000;
    let mem_base = init_sp + 0x2000;
    let mem_span = ((fixture.mem_size + 0xFFF) & !0xFFF).max(0x2000);
    let ram_size = (mem_base + mem_span) as usize;

    let meta = fixture
        .funcs
        .get(func_name)
        .unwrap_or_else(|| panic!("function `{func_name}` missing from manifest"));

    let mut ram = RecordingRam::new_with_canaries(ram_size);
    ram.load_bytes_untracked(BASE_PC, &fixture.code_bytes);
    if fixture.mem_size > 0 {
        ram.load_bytes_untracked(mem_base, init_mem);
    }

    let abi_args = pack_abi_args(fixture.mem_size, &meta.param_types, args, mem_base);
    let mut hart = HartState::new();
    hart.pc = BASE_PC + meta.entry_byte_offset;
    hart.registers[1] = RETURN_PC;
    hart.registers[2] = init_sp;
    for (i, &w) in abi_args.iter().enumerate() {
        hart.registers[10 + i] = w;
    }
    for &r in &CALLEE_SAVED_REGS {
        hart.registers[r] = sentinel_for_reg(r);
    }

    let mut steps = 0usize;
    let trap_pc = loop {
        assert!(
            steps < 200_000,
            "rrs-lib trap exceeded step limit in `{func_name}` at pc=0x{:08X}",
            hart.pc
        );
        assert_ne!(
            hart.pc, RETURN_PC,
            "rrs-lib: `{func_name}`({args:?}) returned instead of trapping"
        );
        let cur_pc = hart.pc;
        if cur_pc >= BASE_PC && cur_pc + 4 <= code_end {
            let p = cur_pc as usize;
            let word = u32::from_le_bytes([
                ram.data[p],
                ram.data[p + 1],
                ram.data[p + 2],
                ram.data[p + 3],
            ]);
            if word == JAL_ZERO_SELF_WORD {
                break cur_pc;
            }
        }
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step()
            .unwrap_or_else(|e| panic!("rrs-lib faulted in `{func_name}` at pc=0x{cur_pc:08X}: {e:?}"));
        steps += 1;
    };

    assert_ne!(trap_pc, RETURN_PC);
    assert!(trap_pc >= BASE_PC && trap_pc + 4 <= code_end);
    let parked_regs = hart.registers;
    let writes_at_trap = ram.writes.len();
    for _ in 0..3 {
        let mut exec = InstructionExecutor {
            hart_state: &mut hart,
            mem: &mut ram,
        };
        exec.step().expect("trap jal x0, 0 must never fault");
        assert_eq!(hart.pc, trap_pc);
        assert_eq!(hart.registers, parked_regs);
        assert_eq!(ram.writes.len(), writes_at_trap);
    }

    let stack_low = init_sp - STACK_BUDGET;
    let mem_end = mem_base + fixture.mem_size;
    for &(addr, width) in &ram.writes {
        for b in 0..width as u32 {
            let ba = addr + b;
            let in_stack = ba >= stack_low && ba < init_sp;
            let in_mem = fixture.mem_size > 0 && ba >= mem_base && ba < mem_end;
            assert!(
                in_stack || in_mem,
                "rrs-lib trap: illegal write at 0x{ba:08X} in `{func_name}`"
            );
        }
    }
    assert_eq!(
        &ram.data[BASE_PC as usize..code_end as usize],
        fixture.code_bytes.as_slice(),
        "rrs-lib trap: .text modified in unified RAM"
    );
    trap_pc - BASE_PC
}

fn run_trap_on_sail(
    fixture: &CompiledRustFixture,
    func_name: &str,
    args: &[u64],
    init_mem: &[u8],
) -> u32 {
    const BASE_VADDR: u32 = 0x8000_0000;
    const CODE_OFF: u32 = 0x0000;
    let code_start = BASE_VADDR + CODE_OFF;
    let code_end = code_start + fixture.code_bytes.len() as u32;
    let harness_off: u32 = ((fixture.code_bytes.len() as u32 + 0xFFF) & !0xFFF).max(0x4000);
    let stack_top_off: u32 = harness_off + 0x4000;
    let sig_off: u32 = harness_off + 0x5000;
    let mem_aligned = ((fixture.mem_size + 3) / 4) * 4;
    let image_size: usize = (sig_off + 0x1000 + mem_aligned) as usize;

    let meta = fixture.funcs.get(func_name).unwrap();
    let lin_mem_off: u32 = sig_off + 64;
    let lin_mem_vaddr = BASE_VADDR + lin_mem_off;
    let sig_start = lin_mem_vaddr;
    let sig_end = lin_mem_vaddr + mem_aligned.max(4);

    let mut image = vec![0u8; image_size];
    image[CODE_OFF as usize..CODE_OFF as usize + fixture.code_bytes.len()]
        .copy_from_slice(&fixture.code_bytes);
    if fixture.mem_size > 0 {
        image[lin_mem_off as usize..lin_mem_off as usize + init_mem.len()]
            .copy_from_slice(init_mem);
    }

    let abi_args = pack_abi_args(fixture.mem_size, &meta.param_types, args, lin_mem_vaddr);
    let mut words: Vec<u32> = Vec::new();
    emit_li(&mut words, 2, BASE_VADDR + stack_top_off);
    for &r in &CALLEE_SAVED_REGS {
        emit_li(&mut words, r as u32, sentinel_for_reg(r));
    }
    for (i, &w) in abi_args.iter().enumerate() {
        emit_li(&mut words, 10 + i as u32, w);
    }
    let call_pc = BASE_VADDR + harness_off + (words.len() as u32) * 4;
    let target_pc = code_start + meta.entry_byte_offset;
    words.push(enc_jal(1, (target_pc as i64 - call_pc as i64) as i32));
    let expected_ra = call_pc + 4;
    let stop_pc = BASE_VADDR + harness_off + (words.len() as u32) * 4;
    words.push(enc_jal(0, 0));

    for (i, &w) in words.iter().enumerate() {
        let p = harness_off as usize + i * 4;
        image[p..p + 4].copy_from_slice(&w.to_le_bytes());
    }

    let elf_bytes = build_sail_exec_elf32(
        BASE_VADDR,
        BASE_VADDR + harness_off,
        &image,
        sig_start,
        sig_end,
    );

    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-trap-sail-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let elf_path = tmp_dir.join("test.elf");
    let trace_path = tmp_dir.join("trace.txt");
    std::fs::write(&elf_path, &elf_bytes).unwrap();

    let out = Command::new(sail_sim_path())
        .args([
            "--rv32",
            "--stop-at-pc",
            &format!("0x{stop_pc:08x}"),
            "--inst-limit",
            "20000",
            "--trace-instr",
            "--trace-exception",
            "--trace-output",
            trace_path.to_str().unwrap(),
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke sail_riscv_sim for trap run");

    let trace = std::fs::read_to_string(&trace_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        out.status.success(),
        "Sail RISC-V trap failed in `{func_name}`: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let mut executed: Vec<(u32, u32)> = Vec::new();
    for raw in trace.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Some((_, rest)) = line.split_once("]: ") else {
            panic!("Sail trap in `{func_name}` saw unexpected/exception line: {line}");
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
    assert!(
        executed.len() >= 2,
        "Sail trap trace too short in `{func_name}` ({} lines)",
        executed.len()
    );
    let (trap_pc, trap_word) = executed[executed.len() - 1];
    assert_eq!(
        trap_word, JAL_ZERO_SELF_WORD,
        "Sail trap in `{func_name}`({args:?}) must park on `jal x0, 0`, got 0x{trap_word:08X} at 0x{trap_pc:08X}"
    );
    assert_eq!(executed[executed.len() - 2], (trap_pc, JAL_ZERO_SELF_WORD));
    assert_ne!(trap_pc, stop_pc);
    assert_ne!(trap_pc, expected_ra);
    assert!(
        trap_pc >= code_start && trap_pc + 4 <= code_end,
        "Sail trap_pc=0x{trap_pc:08X} outside .text [0x{code_start:08X}, 0x{code_end:08X}) in `{func_name}`"
    );
    assert!(
        !executed.iter().any(|&(pc, _)| pc == stop_pc || pc == expected_ra),
        "Sail trap in `{func_name}`({args:?}) unexpectedly returned"
    );
    trap_pc - code_start
}

fn assert_dual_engine_trap(
    fixture: &CompiledRustFixture,
    func_name: &str,
    args: &[u64],
    init_mem: &[u8],
) {
    let rrs_off = run_trap_on_rrs(fixture, func_name, args, init_mem);
    let sail_off = run_trap_on_sail(fixture, func_name, args, init_mem);
    assert_eq!(
        rrs_off, sail_off,
        "Sail and rrs-lib trap offset mismatch in `{func_name}` on args={args:?}"
    );
}

fn assert_dual_engine_eq(
    fixture: &CompiledRustFixture,
    func_name: &str,
    args: &[u64],
    init_mem: &[u8],
    expected_ret: u64,
    expected_mem: &[u8],
) {
    let (rrs_ret, rrs_mem) = run_on_rrs(fixture, func_name, args, init_mem);
    let (sail_ret, sail_mem) = run_on_sail(fixture, func_name, args, init_mem);
    assert_eq!(
        rrs_ret, expected_ret,
        "rrs-lib return mismatch in `{func_name}` on args={args:?}"
    );
    assert_eq!(
        sail_ret, expected_ret,
        "Sail v0.17 return mismatch in `{func_name}` on args={args:?}"
    );
    assert_eq!(
        rrs_mem, expected_mem,
        "rrs-lib final linear memory mismatch in `{func_name}`"
    );
    assert_eq!(
        sail_mem, expected_mem,
        "Sail v0.17 final linear memory mismatch in `{func_name}`"
    );
}

// Native Rust reference copies of fixture functions for differential oracle checks
mod ref_rust {
    pub fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
        if a == 0 {
            return b;
        }
        while b != 0 {
            if a > b {
                a = a.wrapping_sub(b);
            } else {
                b = b.wrapping_sub(a);
            }
        }
        a
    }
    pub fn fib_iter_u32(n: u32) -> u32 {
        let (mut a, mut b, mut i) = (0u32, 1u32, 0u32);
        while i < n {
            let next = a.wrapping_add(b);
            a = b;
            b = next;
            i = i.wrapping_add(1);
        }
        a
    }
    pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {
        if x < lo {
            lo
        } else if x > hi {
            hi
        } else {
            x
        }
    }
    pub fn mix_step_u64(a: u64, b: u64) -> u64 {
        let t = a.wrapping_add(b) ^ (b >> 7u32);
        t.wrapping_sub(a & 0x00FF_00FF_00FF_00FFu64)
    }
    pub fn rotl_mix_u64(x: u64, y: u64, sh: u32) -> u64 {
        let s = sh & 63;
        let r = (x << s) | (x >> (64u32.wrapping_sub(s) & 63));
        mix_step_u64(r, y)
    }
    pub fn sum_to_n_rec(n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            n.wrapping_add(sum_to_n_rec(n.wrapping_sub(1)))
        }
    }
    pub fn classify_u8(x: u8) -> u32 {
        let base: u32 = match x {
            0 => 100,
            1 => 200,
            2 => 300,
            _ => ((x as i8) as i32).wrapping_add(1000) as u32,
        };
        base ^ (x as u32)
    }
    pub fn ptr_width_mix_usize_rv32(a: u32, b: i32) -> u32 {
        let width: u32 = 4;
        let bits: u32 = 32;
        let sum = a.wrapping_add(b as u32);
        sum.wrapping_add(bits) ^ width
    }
    pub fn fold_word_u32(acc: u32, word: u32) -> u32 {
        let rot = (acc << 5) | (acc >> 27);
        rot.wrapping_add(word) ^ 0x9E37_79B9u32
    }
    pub fn write_and_checksum_u32(mem: &mut [u8], base_off: u32, count: u32, seed: u32) -> u32 {
        let mut acc = seed;
        for i in 0..count {
            let val = seed.wrapping_add(i << 3) ^ i.wrapping_add(0x1234);
            let off = (base_off + i * 4) as usize;
            mem[off..off + 4].copy_from_slice(&val.to_le_bytes());
            acc = fold_word_u32(acc, val);
        }
        for j in 0..count {
            let off = (base_off + j * 4) as usize;
            let loaded = u32::from_le_bytes(mem[off..off + 4].try_into().unwrap());
            acc ^= loaded;
        }
        acc
    }
    pub fn sum_signed_bytes(mem: &[u8], base_off: u32, count: u32) -> i32 {
        let mut sum = 0i32;
        for i in 0..count {
            let b = mem[(base_off + i) as usize] as i8;
            sum = sum.wrapping_add(b as i32);
        }
        sum
    }
    pub fn swap_u64_pair(mem: &mut [u8], p0: u32, p1: u32) -> u64 {
        let o0 = p0 as usize;
        let o1 = p1 as usize;
        let a = u64::from_le_bytes(mem[o0..o0 + 8].try_into().unwrap());
        let b = u64::from_le_bytes(mem[o1..o1 + 8].try_into().unwrap());
        mem[o0..o0 + 8].copy_from_slice(&b.to_le_bytes());
        mem[o1..o1 + 8].copy_from_slice(&a.to_le_bytes());
        a ^ b
    }
    // Multiplication oracles use `wrapping_mul` because the fixtures are compiled with
    // `-C overflow-checks=off`, where `*` wraps, while this test crate panics on overflow.
    pub fn mul_u32(a: u32, b: u32) -> u32 {
        a.wrapping_mul(b)
    }
    pub fn mul_i32(a: i32, b: i32) -> i32 {
        a.wrapping_mul(b)
    }
    pub fn mul_usize(a: u32, b: u32) -> u32 {
        a.wrapping_mul(b)
    }
    pub fn mul_add_mix_u32(a: u32, b: u32, c: u32) -> u32 {
        a.wrapping_mul(b).wrapping_add(c) ^ b.wrapping_mul(3)
    }
    pub fn div_u8_by_5(a: u8) -> u8 {
        a / 5
    }
    pub fn rem_u8_by_5(a: u8) -> u8 {
        a % 5
    }
    pub fn div_u32_by_3(a: u32) -> u32 {
        a / 3
    }
    pub fn rem_u32_by_7(a: u32) -> u32 {
        a % 7
    }
    pub fn rem_u64_by_big(a: u64) -> u64 {
        a % 1_000_000_007
    }
    pub fn div_i32_by_neg3(a: i32) -> i32 {
        a / -3
    }
    pub fn rem_i32_by_neg3(a: i32) -> i32 {
        a % -3
    }
    pub fn div_i64_by_7(a: i64) -> i64 {
        a / 7
    }
    pub fn rem_i64_by_7(a: i64) -> i64 {
        a % 7
    }
    pub fn div_rem_chain_i32(a: i32) -> i32 {
        (a / 3) % 11
    }
}

#[test]
fn rustc_bridge_pure_arith_loops_verified_on_sail_and_rrs() {
    for opt_level in ["0", "2"] {
        let fixture = compile_rust_fixture("pure_arith_loops.rs", opt_level);
        assert_eq!(fixture.mem_size, 0);

        // gcd_u32
        for (a, b) in [(1071u32, 462u32), (0, 99), (48, 0), (17, 13), (252, 105)] {
            assert_dual_engine_eq(
                &fixture,
                "gcd_u32",
                &[a as u64, b as u64],
                &[],
                ref_rust::gcd_u32(a, b) as u64,
                &[],
            );
        }

        // fib_iter_u32
        for n in [0u32, 1, 2, 10, 20] {
            assert_dual_engine_eq(
                &fixture,
                "fib_iter_u32",
                &[n as u64],
                &[],
                ref_rust::fib_iter_u32(n) as u64,
                &[],
            );
        }

        // clamp_i32 (signed comparisons including negative numbers & INT_MIN/INT_MAX)
        for (x, lo, hi) in [
            (-50i32, -10i32, 10i32),
            (50, -10, 10),
            (3, -10, 10),
            (i32::MIN, -100, 100),
            (i32::MAX, -100, 100),
        ] {
            assert_dual_engine_eq(
                &fixture,
                "clamp_i32",
                &[x as u32 as u64, lo as u32 as u64, hi as u32 as u64],
                &[],
                ref_rust::clamp_i32(x, lo, hi) as u32 as u64,
                &[],
            );
        }

        // rotl_mix_u64 (64-bit arithmetic, heterogeneous shifts, helper function call)
        for (x, y, sh) in [
            (0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210u64, 13u32),
            (0xFFFF_FFFF_FFFF_FFFFu64, 1u64, 0u32),
            (0x8000_0000_0000_0001u64, 0x0000_FFFF_0000_FFFFu64, 37u32),
        ] {
            assert_dual_engine_eq(
                &fixture,
                "rotl_mix_u64",
                &[x, y, sh as u64],
                &[],
                ref_rust::rotl_mix_u64(x, y, sh),
                &[],
            );
        }

        // sum_to_n_rec (recursive call)
        for n in [0u32, 1, 5, 12] {
            assert_dual_engine_eq(
                &fixture,
                "sum_to_n_rec",
                &[n as u64],
                &[],
                ref_rust::sum_to_n_rec(n) as u64,
                &[],
            );
        }

        // classify_u8 (multi-arm match / SwitchInt + u8 -> i8 -> i32 -> u32 casts)
        for x in [0u8, 1, 2, 3, 127, 128, 255] {
            assert_dual_engine_eq(
                &fixture,
                "classify_u8",
                &[x as u64],
                &[],
                ref_rust::classify_u8(x) as u64,
                &[],
            );
        }

        // ptr_width_mix_usize (verifies authentic 32-bit RV32I usize/isize width & BITS)
        for (a, b) in [
            (0u32, 0i32),
            (0xFFFF_FFFE, 5),
            (100, -150),
            (0x8000_0000, i32::MIN),
        ] {
            assert_dual_engine_eq(
                &fixture,
                "ptr_width_mix_usize",
                &[a as u64, b as u32 as u64],
                &[],
                ref_rust::ptr_width_mix_usize_rv32(a, b) as u64,
                &[],
            );
        }
    }
}

#[test]
fn rustc_bridge_linear_mem_verified_on_sail_and_rrs() {
    for opt_level in ["0", "2"] {
        let fixture = compile_rust_fixture("linear_mem_checksum.rs", opt_level);
        assert_eq!(fixture.mem_size, 4096);

        // write_and_checksum_u32
        let init_mem = vec![0x33u8; fixture.mem_size as usize];
        let mut expected_mem = init_mem.clone();
        let expected_ret =
            ref_rust::write_and_checksum_u32(&mut expected_mem, 64, 12, 0xCAFE_BABEu32);
        assert_dual_engine_eq(
            &fixture,
            "write_and_checksum_u32",
            &[64, 12, 0xCAFE_BABEu64],
            &init_mem,
            expected_ret as u64,
            &expected_mem,
        );

        // sum_signed_bytes (negative & positive i8 loads with sign extension)
        let mut mem2 = vec![0u8; fixture.mem_size as usize];
        let sample_bytes: [i8; 8] = [-128, -1, 0, 1, 42, -55, 127, -10];
        for (i, &b) in sample_bytes.iter().enumerate() {
            mem2[128 + i] = b as u8;
        }
        let expected_sum = ref_rust::sum_signed_bytes(&mem2, 128, sample_bytes.len() as u32);
        assert_dual_engine_eq(
            &fixture,
            "sum_signed_bytes",
            &[128, sample_bytes.len() as u64],
            &mem2,
            expected_sum as u32 as u64,
            &mem2,
        );

        // swap_u64_pair (64-bit linear memory load + store + XOR)
        let mut mem3 = vec![0u8; fixture.mem_size as usize];
        mem3[256..264].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        mem3[264..272].copy_from_slice(&0x99AA_BBCC_DDEE_FF00u64.to_le_bytes());
        let mut expected_mem3 = mem3.clone();
        let expected_xor = ref_rust::swap_u64_pair(&mut expected_mem3, 256, 264);
        assert_dual_engine_eq(
            &fixture,
            "swap_u64_pair",
            &[256, 264],
            &mem3,
            expected_xor,
            &expected_mem3,
        );
    }
}

#[test]
fn rustc_bridge_arith_mul_verified_on_sail_and_rrs() {
    for opt_level in ["0", "2"] {
        let fixture = compile_rust_fixture("arith_mul.rs", opt_level);
        assert_eq!(fixture.mem_size, 0);

        // wrapping_mul_u8 (8-bit modular product)
        for (a, b) in [(0u8, 0u8), (2, 3), (200, 100), (255, 255), (127, 129)] {
            assert_dual_engine_eq(
                &fixture,
                "wrapping_mul_u8",
                &[a as u64, b as u64],
                &[],
                a.wrapping_mul(b) as u64,
                &[],
            );
        }

        // wrapping_mul_u16 (16-bit modular product)
        for (a, b) in [(0u16, 0u16), (300, 400), (65535, 65535), (513, 1027)] {
            assert_dual_engine_eq(
                &fixture,
                "wrapping_mul_u16",
                &[a as u64, b as u64],
                &[],
                a.wrapping_mul(b) as u64,
                &[],
            );
        }

        // wrapping_mul_u32 / mul_u32 (MulUnchecked and `Mul` with overflow checks off)
        for (a, b) in [
            (0u32, 0u32),
            (1, 0xDEAD_BEEF),
            (0x1_0000, 0x1_0000),
            (u32::MAX, u32::MAX),
            (123_456_789, 987_654_321),
            (7, 0),
        ] {
            assert_dual_engine_eq(
                &fixture,
                "wrapping_mul_u32",
                &[a as u64, b as u64],
                &[],
                a.wrapping_mul(b) as u64,
                &[],
            );
            assert_dual_engine_eq(
                &fixture,
                "mul_u32",
                &[a as u64, b as u64],
                &[],
                ref_rust::mul_u32(a, b) as u64,
                &[],
            );
        }

        // wrapping_mul_i32 / mul_i32 (signed operands share the unsigned helper)
        for (a, b) in [
            (0i32, i32::MIN),
            (-7, 9),
            (2, -3),
            (i32::MIN, -1),
            (i32::MAX, i32::MAX),
            (-1, -1),
        ] {
            assert_dual_engine_eq(
                &fixture,
                "wrapping_mul_i32",
                &[a as u32 as u64, b as u32 as u64],
                &[],
                a.wrapping_mul(b) as u32 as u64,
                &[],
            );
            assert_dual_engine_eq(
                &fixture,
                "mul_i32",
                &[a as u32 as u64, b as u32 as u64],
                &[],
                ref_rust::mul_i32(a, b) as u32 as u64,
                &[],
            );
        }

        // wrapping_mul_i64 (64-bit modular product)
        for (a, b) in [
            (0i64, 0i64),
            (1i64 << 40, -(1i64 << 20)),
            (i64::MIN, -1),
            (i64::MAX, i64::MAX),
            (-3, 0x7FFF_FFFF_FFFF_FFFF),
        ] {
            assert_dual_engine_eq(
                &fixture,
                "wrapping_mul_i64",
                &[a as u64, b as u64],
                &[],
                a.wrapping_mul(b) as u64,
                &[],
            );
        }

        // mul_usize (32-bit RV32I usize width)
        for (a, b) in [(0u32, 5u32), (4096, 4096), (0xFFFF_FFFF, 0xFFFF_FFFF)] {
            assert_dual_engine_eq(
                &fixture,
                "mul_usize",
                &[a as u64, b as u64],
                &[],
                ref_rust::mul_usize(a, b) as u64,
                &[],
            );
        }

        // mul_add_mix_u32 (two helper calls feeding a wrapping add and an xor)
        for (a, b, c) in [
            (0u32, 0u32, 0u32),
            (7, 11, 13),
            (u32::MAX, 3, 1),
            (0x1234_5678, 0x9ABC_DEF0, 0x0F0F_0F0F),
        ] {
            assert_dual_engine_eq(
                &fixture,
                "mul_add_mix_u32",
                &[a as u64, b as u64, c as u64],
                &[],
                ref_rust::mul_add_mix_u32(a, b, c) as u64,
                &[],
            );
        }
    }
}

#[test]
fn rustc_bridge_arith_div_rem_verified_on_sail_and_rrs() {
    // Division only lowers once MIR optimization has elided Rust's division-by-zero
    // `Assert`, i.e. for a provably nonzero constant divisor at `-C opt-level=2`.
    let fixture = compile_rust_fixture("arith_div_rem.rs", "2");
    assert_eq!(fixture.mem_size, 0);

    for a in [0u8, 1, 4, 5, 6, 31, 200, 254, 255] {
        assert_dual_engine_eq(
            &fixture,
            "div_u8_by_5",
            &[a as u64],
            &[],
            ref_rust::div_u8_by_5(a) as u64,
            &[],
        );
        assert_dual_engine_eq(
            &fixture,
            "rem_u8_by_5",
            &[a as u64],
            &[],
            ref_rust::rem_u8_by_5(a) as u64,
            &[],
        );
    }

    for a in [
        0u32,
        1,
        2,
        3,
        4,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
    ] {
        assert_dual_engine_eq(
            &fixture,
            "div_u32_by_3",
            &[a as u64],
            &[],
            ref_rust::div_u32_by_3(a) as u64,
            &[],
        );
        assert_dual_engine_eq(
            &fixture,
            "rem_u32_by_7",
            &[a as u64],
            &[],
            ref_rust::rem_u32_by_7(a) as u64,
            &[],
        );
    }

    for a in [0u64, 1, 1_000_000_006, 1_000_000_007, u64::MAX - 1, u64::MAX] {
        assert_dual_engine_eq(
            &fixture,
            "rem_u64_by_big",
            &[a],
            &[],
            ref_rust::rem_u64_by_big(a),
            &[],
        );
    }

    // Signed truncating division/remainder, including negative dividends and INT_MIN.
    for a in [
        0i32,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        7,
        -7,
        i32::MIN,
        i32::MIN + 1,
        i32::MAX,
    ] {
        assert_dual_engine_eq(
            &fixture,
            "div_i32_by_neg3",
            &[a as u32 as u64],
            &[],
            ref_rust::div_i32_by_neg3(a) as u32 as u64,
            &[],
        );
        assert_dual_engine_eq(
            &fixture,
            "rem_i32_by_neg3",
            &[a as u32 as u64],
            &[],
            ref_rust::rem_i32_by_neg3(a) as u32 as u64,
            &[],
        );
        assert_dual_engine_eq(
            &fixture,
            "div_rem_chain_i32",
            &[a as u32 as u64],
            &[],
            ref_rust::div_rem_chain_i32(a) as u32 as u64,
            &[],
        );
    }

    for a in [0i64, 1, -1, 7, -7, -8, i64::MIN, i64::MIN + 1, i64::MAX] {
        assert_dual_engine_eq(
            &fixture,
            "div_i64_by_7",
            &[a as u64],
            &[],
            ref_rust::div_i64_by_7(a) as u64,
            &[],
        );
        assert_dual_engine_eq(
            &fixture,
            "rem_i64_by_7",
            &[a as u64],
            &[],
            ref_rust::rem_i64_by_7(a) as u64,
            &[],
        );
    }
}

#[test]
fn rustc_bridge_rejects_unsupported_float_cleanly() {
    let dylib = backend_dylib_path();
    let src = repo_root().join("crates/rustc_codegen_magnetite/fixtures/unsupported_float.rs");
    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-neg-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let out_obj = tmp_dir.join("bad.o");

    let out = Command::new("rustc")
        .args([
            &format!("+{NIGHTLY_TOOLCHAIN}"),
            &format!("--target={RV32I_TARGET}"),
            "-Z",
            &format!("codegen-backend={}", dylib.display()),
            "--crate-type=lib",
            "--edition=2021",
            "-C",
            "opt-level=0",
            "-C",
            "overflow-checks=off",
            "-C",
            "panic=abort",
            "-o",
            out_obj.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke rustc");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        !out.status.success(),
        "rustc_codegen_magnetite must reject unsupported f32 function"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("rustc_codegen_magnetite") && stderr.contains("unsupported"),
        "expected clear diagnostic for unsupported float, got:\n{stderr}"
    );
}

#[test]
fn rustc_bridge_lowers_mir_assert_to_verified_trap_on_sail_and_rrs() {
    use magnetite_ir_v2::MINI_IR_V2_FEATURE_TRAP;

    // 1. `unsupported_assert.rs` at opt-level 0 and 2: valid shift returns exact result;
    //    shift >= 32 traps cleanly at inline `jal x0, 0` inside `.text` on both engines.
    for opt_level in ["0", "2"] {
        let fx = compile_rust_fixture_with_flags("unsupported_assert.rs", opt_level, true);
        assert_eq!(fx.feature_flags, MINI_IR_V2_FEATURE_TRAP);
        assert_dual_engine_eq(&fx, "shift_with_assert_u32", &[0x1234, 4], &[], 0x12340, &[]);
        assert_dual_engine_eq(&fx, "shift_with_assert_u32", &[0xDEAD_BEEF, 0], &[], 0xDEAD_BEEF, &[]);
        assert_dual_engine_trap(&fx, "shift_with_assert_u32", &[0x1234, 32], &[]);
        assert_dual_engine_trap(&fx, "shift_with_assert_u32", &[1, 33], &[]);
    }

    // 2. `pure_arith_loops.rs` at opt-level 0 with `-C overflow-checks=on`: compiles cleanly.
    //    Its only `Assert`s guard shifts by a constant or by an amount masked below the width,
    //    which the bridge settles, so no trap is left. Note: `rotl_mix_u64(1, 2, 0)` does NOT
    //    trap because `(64 - 0) & 63 == 0`.
    {
        let fx = compile_rust_fixture_with_flags("pure_arith_loops.rs", "0", true);
        assert_eq!(fx.feature_flags, 0);
        assert_dual_engine_eq(
            &fx,
            "rotl_mix_u64",
            &[1, 2, 0],
            &[],
            ref_rust::rotl_mix_u64(1, 2, 0),
            &[],
        );
        assert_dual_engine_eq(
            &fx,
            "rotl_mix_u64",
            &[0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210, 13],
            &[],
            ref_rust::rotl_mix_u64(0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210, 13),
            &[],
        );
        assert_dual_engine_eq(
            &fx,
            "mix_step_u64",
            &[0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
            &[],
            ref_rust::mix_step_u64(0x1111_2222_3333_4444, 0x5555_6666_7777_8888),
            &[],
        );
        assert_dual_engine_eq(&fx, "gcd_u32", &[1071, 462], &[], ref_rust::gcd_u32(1071, 462) as u64, &[]);
    }

    // 3. `arith_div_rem.rs` at opt-level 0 with `-C overflow-checks=on`: MIR keeps constant-divisor
    //    `Assert`s (hence `feature_flags = MINI_IR_V2_FEATURE_TRAP`); valid inputs match native Rust.
    {
        let fx = compile_rust_fixture_with_flags("arith_div_rem.rs", "0", true);
        assert_eq!(fx.feature_flags, MINI_IR_V2_FEATURE_TRAP);
        assert_dual_engine_eq(&fx, "div_u8_by_5", &[254], &[], ref_rust::div_u8_by_5(254) as u64, &[]);
        assert_dual_engine_eq(&fx, "rem_u8_by_5", &[254], &[], ref_rust::rem_u8_by_5(254) as u64, &[]);
        assert_dual_engine_eq(
            &fx,
            "div_i32_by_neg3",
            &[i32::MIN as u32 as u64],
            &[],
            ref_rust::div_i32_by_neg3(i32::MIN) as u32 as u64,
            &[],
        );
        assert_dual_engine_eq(
            &fx,
            "rem_i32_by_neg3",
            &[(-7i32) as u32 as u64],
            &[],
            ref_rust::rem_i32_by_neg3(-7) as u32 as u64,
            &[],
        );
        assert_dual_engine_eq(
            &fx,
            "rem_u64_by_big",
            &[u64::MAX],
            &[],
            ref_rust::rem_u64_by_big(u64::MAX),
            &[],
        );
        assert_dual_engine_eq(
            &fx,
            "div_i64_by_7",
            &[i64::MIN as u64],
            &[],
            ref_rust::div_i64_by_7(i64::MIN) as u64,
            &[],
        );
    }
}

#[test]
fn rustc_bridge_arith_div_rem_checked_on_sail_and_rrs() {
    use magnetite_ir_v2::MINI_IR_V2_FEATURE_TRAP;

    for opt_level in ["0", "2"] {
        let fx = compile_rust_fixture_with_flags("arith_div_rem_checked.rs", opt_level, true);
        assert_eq!(fx.feature_flags, MINI_IR_V2_FEATURE_TRAP);

        // u8 / u16 / u32 / u64 normal + div/rem-by-zero traps
        assert_dual_engine_eq(&fx, "div_u8_checked", &[255, 7], &[], (255u8 / 7) as u64, &[]);
        assert_dual_engine_trap(&fx, "div_u8_checked", &[42, 0], &[]);
        assert_dual_engine_eq(&fx, "rem_u8_checked", &[255, 7], &[], (255u8 % 7) as u64, &[]);
        assert_dual_engine_trap(&fx, "rem_u8_checked", &[42, 0], &[]);

        assert_dual_engine_eq(&fx, "div_u16_checked", &[65_535, 13], &[], (65_535u16 / 13) as u64, &[]);
        assert_dual_engine_trap(&fx, "div_u16_checked", &[1234, 0], &[]);

        assert_dual_engine_eq(
            &fx,
            "div_u32_checked",
            &[u32::MAX as u64, 17],
            &[],
            (u32::MAX / 17) as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "div_u32_checked", &[99, 0], &[]);
        assert_dual_engine_eq(
            &fx,
            "rem_u32_checked",
            &[u32::MAX as u64, 17],
            &[],
            (u32::MAX % 17) as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "rem_u32_checked", &[99, 0], &[]);

        assert_dual_engine_eq(&fx, "div_u64_checked", &[u64::MAX, 1_000_000_007], &[], u64::MAX / 1_000_000_007, &[]);
        assert_dual_engine_trap(&fx, "div_u64_checked", &[1, 0], &[]);

        // Signed i8 / i16 / i32 / i64 normal + div/rem-by-zero + INT_MIN / -1 & INT_MIN % -1 traps
        assert_dual_engine_eq(
            &fx,
            "div_i8_checked",
            &[(-127i8) as u8 as u64, (-3i8) as u8 as u64],
            &[],
            ((-127i8) / -3) as u8 as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "div_i8_checked", &[i8::MIN as u8 as u64, (-1i8) as u8 as u64], &[]);
        assert_dual_engine_trap(&fx, "div_i8_checked", &[5, 0], &[]);

        assert_dual_engine_eq(
            &fx,
            "rem_i8_checked",
            &[(-127i8) as u8 as u64, 5],
            &[],
            ((-127i8) % 5) as u8 as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "rem_i8_checked", &[i8::MIN as u8 as u64, (-1i8) as u8 as u64], &[]);
        assert_dual_engine_trap(&fx, "rem_i8_checked", &[5, 0], &[]);

        assert_dual_engine_eq(
            &fx,
            "rem_i16_checked",
            &[(-32_000i16) as u16 as u64, 97],
            &[],
            ((-32_000i16) % 97) as u16 as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "rem_i16_checked", &[i16::MIN as u16 as u64, (-1i16) as u16 as u64], &[]);
        assert_dual_engine_trap(&fx, "rem_i16_checked", &[1, 0], &[]);

        assert_dual_engine_eq(
            &fx,
            "div_i32_checked",
            &[i32::MIN as u32 as u64, (-3i32) as u32 as u64],
            &[],
            (i32::MIN / -3) as u32 as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "div_i32_checked", &[i32::MIN as u32 as u64, (-1i32) as u32 as u64], &[]);
        assert_dual_engine_trap(&fx, "div_i32_checked", &[7, 0], &[]);

        assert_dual_engine_eq(
            &fx,
            "rem_i32_checked",
            &[i32::MIN as u32 as u64, (-3i32) as u32 as u64],
            &[],
            (i32::MIN % -3) as u32 as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "rem_i32_checked", &[i32::MIN as u32 as u64, (-1i32) as u32 as u64], &[]);
        assert_dual_engine_trap(&fx, "rem_i32_checked", &[7, 0], &[]);

        assert_dual_engine_eq(
            &fx,
            "rem_i64_checked",
            &[i64::MIN as u64, 999],
            &[],
            (i64::MIN % 999) as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "rem_i64_checked", &[i64::MIN as u64, (-1i64) as u64], &[]);
        assert_dual_engine_trap(&fx, "rem_i64_checked", &[7, 0], &[]);
    }
}

#[test]
fn rustc_bridge_overflow_checked_on_sail_and_rrs() {
    use magnetite_ir_v2::MINI_IR_V2_FEATURE_TRAP;

    for opt_level in ["0", "2"] {
        let fx = compile_rust_fixture_with_flags("overflow_checked.rs", opt_level, true);
        assert_eq!(fx.feature_flags, MINI_IR_V2_FEATURE_TRAP);

        // u8 / i8
        assert_dual_engine_eq(&fx, "add_u8_checked", &[200, 55], &[], 255, &[]);
        assert_dual_engine_trap(&fx, "add_u8_checked", &[200, 56], &[]);
        assert_dual_engine_eq(
            &fx,
            "sub_i8_checked",
            &[(-100i8) as u8 as u64, 28],
            &[],
            i8::MIN as u8 as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "sub_i8_checked", &[i8::MIN as u8 as u64, 1], &[]);
        assert_dual_engine_eq(&fx, "mul_u8_checked", &[15, 17], &[], 255, &[]);
        assert_dual_engine_trap(&fx, "mul_u8_checked", &[16, 16], &[]);
        assert_dual_engine_eq(&fx, "mul_i8_checked", &[0, i8::MIN as u8 as u64], &[], 0, &[]);
        assert_dual_engine_trap(&fx, "mul_i8_checked", &[(-1i8) as u8 as u64, i8::MIN as u8 as u64], &[]);
        assert_dual_engine_trap(&fx, "mul_i8_checked", &[i8::MIN as u8 as u64, (-1i8) as u8 as u64], &[]);

        // u16 / i16
        assert_dual_engine_eq(&fx, "add_i16_checked", &[30_000, 2_767], &[], i16::MAX as u16 as u64, &[]);
        assert_dual_engine_trap(&fx, "add_i16_checked", &[i16::MAX as u16 as u64, 1], &[]);
        assert_dual_engine_eq(&fx, "sub_u16_checked", &[500, 500], &[], 0, &[]);
        assert_dual_engine_trap(&fx, "sub_u16_checked", &[0, 1], &[]);
        assert_dual_engine_eq(&fx, "mul_i16_checked", &[(-181i16) as u16 as u64, 181], &[], (-32_761i16) as u16 as u64, &[]);
        assert_dual_engine_trap(&fx, "mul_i16_checked", &[(-1i16) as u16 as u64, i16::MIN as u16 as u64], &[]);
        assert_dual_engine_trap(&fx, "mul_i16_checked", &[i16::MIN as u16 as u64, (-1i16) as u16 as u64], &[]);

        // u32 / i32
        assert_dual_engine_eq(&fx, "add_u32_checked", &[u32::MAX as u64 - 5, 5], &[], u32::MAX as u64, &[]);
        assert_dual_engine_trap(&fx, "add_u32_checked", &[u32::MAX as u64, 1], &[]);
        assert_dual_engine_eq(
            &fx,
            "sub_i32_checked",
            &[i32::MAX as u32 as u64, (-0i32) as u32 as u64],
            &[],
            i32::MAX as u32 as u64,
            &[],
        );
        assert_dual_engine_trap(&fx, "sub_i32_checked", &[i32::MIN as u32 as u64, 1], &[]);
        assert_dual_engine_eq(&fx, "mul_u32_checked", &[65_535, 65_537], &[], 65_535 * 65_537, &[]);
        assert_dual_engine_trap(&fx, "mul_u32_checked", &[65_536, 65_536], &[]);
        assert_dual_engine_eq(&fx, "mul_i32_checked", &[0, i32::MIN as u32 as u64], &[], 0, &[]);
        assert_dual_engine_trap(&fx, "mul_i32_checked", &[(-1i32) as u32 as u64, i32::MIN as u32 as u64], &[]);
        assert_dual_engine_trap(&fx, "mul_i32_checked", &[i32::MIN as u32 as u64, (-1i32) as u32 as u64], &[]);

        // u64 / i64
        assert_dual_engine_eq(&fx, "add_i64_checked", &[i64::MAX as u64 - 10, 10], &[], i64::MAX as u64, &[]);
        assert_dual_engine_trap(&fx, "add_i64_checked", &[i64::MAX as u64, 1], &[]);
        assert_dual_engine_eq(&fx, "sub_u64_checked", &[123_456, 123_456], &[], 0, &[]);
        assert_dual_engine_trap(&fx, "sub_u64_checked", &[0, 1], &[]);
        assert_dual_engine_eq(&fx, "mul_u64_checked", &[0x1_0000_0000, 0xFFFF_FFFF], &[], 0xFFFF_FFFF_0000_0000, &[]);
        assert_dual_engine_trap(&fx, "mul_u64_checked", &[0x1_0000_0000, 0x1_0000_0000], &[]);
        assert_dual_engine_eq(&fx, "mul_i64_checked", &[0, i64::MIN as u64], &[], 0, &[]);
        assert_dual_engine_trap(&fx, "mul_i64_checked", &[(-1i64) as u64, i64::MIN as u64], &[]);
        assert_dual_engine_trap(&fx, "mul_i64_checked", &[i64::MIN as u64, (-1i64) as u64], &[]);
    }
}

#[test]
fn rustc_bridge_trap_dump_ir_feeds_cli_boot_image() {
    use magnetite_ir_v2::{decode_module_v2, encode_module_v2, MINI_IR_V2_FEATURE_TRAP};

    let dylib = backend_dylib_path();
    let src = repo_root().join("crates/rustc_codegen_magnetite/fixtures/unsupported_assert.rs");
    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-trap-dump-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let out_obj = tmp_dir.join("out.o");
    let ir_path = tmp_dir.join("unsupported_assert.mni2");

    let out = Command::new("rustc")
        .env("MAGNETITE_DUMP_IR", ir_path.to_str().unwrap())
        .args([
            &format!("+{NIGHTLY_TOOLCHAIN}"),
            &format!("--target={RV32I_TARGET}"),
            "-Z",
            &format!("codegen-backend={}", dylib.display()),
            "--crate-type=lib",
            "--edition=2021",
            "-C",
            "opt-level=2",
            "-C",
            "overflow-checks=on",
            "-C",
            "panic=abort",
            "-o",
            out_obj.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .expect("invoke rustc with MAGNETITE_DUMP_IR on trap fixture");
    assert!(
        out.status.success(),
        "rustc_codegen_magnetite failed:\nstderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let ir_bytes = std::fs::read(&ir_path).unwrap();
    let decoded = decode_module_v2(&ir_bytes).unwrap();
    assert_eq!(decoded.feature_flags, MINI_IR_V2_FEATURE_TRAP);
    assert_eq!(encode_module_v2(&decoded), ir_bytes);

    let cli_bin = tmp_dir.join("cli.bin");
    let cli_boot = tmp_dir.join("cli.boot.bin");
    let _cli_guard = CLI_RUN_LOCK.lock().unwrap();
    let cli_out = Command::new("cargo")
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
            cli_bin.to_str().unwrap(),
            "--out-boot-img",
            cli_boot.to_str().unwrap(),
        ])
        .output()
        .expect("invoke magnetite-cli --in-ir on trap .mni2");
    drop(_cli_guard);
    assert!(
        cli_out.status.success(),
        "magnetite-cli --in-ir failed on trap .mni2 (status={:?}):\nstdout={}\nstderr={}",
        cli_out.status,
        String::from_utf8_lossy(&cli_out.stdout),
        String::from_utf8_lossy(&cli_out.stderr)
    );

    assert_eq!(
        std::fs::read(&cli_bin).unwrap(),
        std::fs::read(out_obj.with_extension("rv32i.bin")).unwrap()
    );
    validate_disassembly(&std::fs::read(&cli_boot).unwrap());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn rustc_bridge_rejects_non_rv32i_host_target_cleanly() {
    let dylib = backend_dylib_path();
    let src = repo_root().join("crates/rustc_codegen_magnetite/fixtures/pure_arith_loops.rs");
    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-target-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let out_obj = tmp_dir.join("bad_target.o");

    // Deliberately omit `--target=riscv32i-unknown-none-elf` so rustc uses the 64-bit host target.
    let out = Command::new("rustc")
        .args([
            &format!("+{NIGHTLY_TOOLCHAIN}"),
            "-Z",
            &format!("codegen-backend={}", dylib.display()),
            "--crate-type=lib",
            "--edition=2021",
            "-C",
            "opt-level=0",
            "-C",
            "overflow-checks=off",
            "-C",
            "panic=abort",
            "-o",
            out_obj.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke rustc");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        !out.status.success(),
        "rustc_codegen_magnetite must reject non-RV32I / 64-bit host target"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("unsupported target") && stderr.contains("riscv32i-unknown-none-elf"),
        "expected clear diagnostic rejecting host target, got:\n{stderr}"
    );
}

#[test]
fn rustc_bridge_dump_ir_feeds_magnetite_cli_in_ir_to_verified_boot_image() {
    use magnetite_ir_v2::{decode_module_v2, encode_module_v2, eval_v2_module};

    let dylib = backend_dylib_path();
    let src = repo_root().join("crates/rustc_codegen_magnetite/fixtures/linear_mem_checksum.rs");
    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-dump-ir-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let out_obj = tmp_dir.join("out.o");
    let ir_path = tmp_dir.join("linear_mem_checksum.mni2");

    // 1. Lower real `#![no_std]` Rust fixture via `rustc_codegen_magnetite` and dump `.mni2` wire IR.
    let out = Command::new("rustc")
        .env("MAGNETITE_DUMP_IR", ir_path.to_str().unwrap())
        .args([
            &format!("+{NIGHTLY_TOOLCHAIN}"),
            &format!("--target={RV32I_TARGET}"),
            "-Z",
            &format!("codegen-backend={}", dylib.display()),
            "--crate-type=lib",
            "--edition=2021",
            "-C",
            "opt-level=2",
            "-C",
            "overflow-checks=off",
            "-C",
            "panic=abort",
            "-o",
            out_obj.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke rustc with MAGNETITE_DUMP_IR");
    assert!(
        out.status.success(),
        "rustc_codegen_magnetite failed:\nstderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Verify `.mni2` decodes cleanly and round-trips byte-for-byte via the verified codec.
    let ir_bytes = std::fs::read(&ir_path).expect("MAGNETITE_DUMP_IR output missing");
    let decoded = decode_module_v2(&ir_bytes).expect("dumped .mni2 must decode cleanly");
    assert_eq!(encode_module_v2(&decoded), ir_bytes);

    // 3. Feed `.mni2` into `magnetite-cli compile-rv32i-v2 --in-ir` without touching rustc internals.
    let cli_bin = tmp_dir.join("cli.bin");
    let cli_manifest = tmp_dir.join("cli.manifest.json");
    let cli_boot = tmp_dir.join("cli.boot.bin");
    let cli_boot_manifest = tmp_dir.join("cli.boot.manifest.json");

    let _cli_guard = CLI_RUN_LOCK.lock().unwrap();
    let cli_out = Command::new("cargo")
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
            cli_bin.to_str().unwrap(),
            "--out-manifest",
            cli_manifest.to_str().unwrap(),
            "--out-boot-img",
            cli_boot.to_str().unwrap(),
            "--out-boot-manifest",
            cli_boot_manifest.to_str().unwrap(),
        ])
        .output()
        .expect("invoke magnetite-cli --in-ir");
    drop(_cli_guard);
    assert!(
        cli_out.status.success(),
        "magnetite-cli --in-ir failed on rustc-dumped .mni2 (status={:?}):\nstdout={}\nstderr={}",
        cli_out.status,
        String::from_utf8_lossy(&cli_out.stdout),
        String::from_utf8_lossy(&cli_out.stderr)
    );

    let rustc_bin = std::fs::read(out_obj.with_extension("rv32i.bin")).unwrap();
    let cli_code = std::fs::read(&cli_bin).unwrap();
    assert_eq!(
        cli_code, rustc_bin,
        "magnetite-cli --in-ir must reproduce the exact verified RV32I .text bytes emitted by rustc_codegen_magnetite"
    );
    let cli_boot_bytes = std::fs::read(&cli_boot).unwrap();
    let cli_boot_man = std::fs::read_to_string(&cli_boot_manifest).unwrap();
    assert!(cli_boot_man.contains("\"branch_trace\": ["));
    validate_disassembly(&cli_boot_bytes);

    // 4. Cross-check the decoded module's entry function via eval_v2_module (confirming the
    //    dumped wire module is valid and executable through the verified stack).
    let entry_fn = &decoded.functions[decoded.entry_func as usize];
    let entry_args: Vec<u64> = vec![0x1234_5678u64; entry_fn.param_count as usize];
    let init_mem = vec![0u8; decoded.mem_size as usize];
    let ev = eval_v2_module(&decoded, decoded.entry_func, &entry_args, &init_mem, 500)
        .expect("eval_v2_module on rustc-dumped wire module must succeed");
    assert_eq!(ev.mem.len(), decoded.mem_size as usize);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn compile_inline_rust_with_env(
    code: &str,
    opt_level: &str,
    extra_env: &[(&str, &str)],
    extra_args: &[&str],
) -> Result<(magnetite_ir_v2::ModuleV2, CompiledRustFixture), String> {
    let dylib = backend_dylib_path();
    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-inline-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let src = tmp_dir.join("lib.rs");
    let out_obj = tmp_dir.join("out.o");
    let ir_path = tmp_dir.join("out.mni2");
    std::fs::write(&src, code).unwrap();

    let mut cmd = Command::new("rustc");
    cmd.env("MAGNETITE_DUMP_IR", ir_path.to_str().unwrap())
        .env_remove("MAGNETITE_MEM_SIZE")
        .env_remove("MAGNETITE_STACK_SIZE");
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.args([
        &format!("+{NIGHTLY_TOOLCHAIN}"),
        &format!("--target={RV32I_TARGET}"),
        "-Z",
        &format!("codegen-backend={}", dylib.display()),
        "--crate-type=lib",
        "--edition=2021",
        "-C",
        &format!("opt-level={opt_level}"),
        "-C",
        "overflow-checks=off",
        "-C",
        "panic=abort",
        "-o",
        out_obj.to_str().unwrap(),
    ])
    .args(extra_args)
    .arg(src.to_str().unwrap());

    let out = cmd.output().expect("failed to invoke rustc");
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(stderr);
    }

    let ir_bytes = std::fs::read(&ir_path).expect("missing dumped .mni2");
    let decoded = magnetite_ir_v2::decode_module_v2(&ir_bytes).expect("decode dumped .mni2");
    let code_bytes = std::fs::read(out_obj.with_extension("rv32i.bin")).expect("missing .bin");
    let manifest_json =
        std::fs::read_to_string(out_obj.with_extension("manifest.json")).expect("missing manifest");
    let (mem_size, gate1, gate2, funcs) = parse_manifest(&manifest_json);
    assert!(gate1, "Gate 1 must pass");
    assert!(gate2, "Gate 2 must pass");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let fx = CompiledRustFixture {
        code_bytes,
        mem_size,
        feature_flags: decoded.feature_flags,
        funcs,
    };
    Ok((decoded, fx))
}

fn eval_fn(m: &magnetite_ir_v2::ModuleV2, name: &str, args: &[u64]) -> (u64, Vec<u8>) {
    let idx = m
        .functions
        .iter()
        .position(|f| f.name == name.as_bytes())
        .unwrap_or_else(|| panic!("function `{name}` not found in module"));
    let init_mem = vec![0u8; m.mem_size as usize];
    let out = magnetite_ir_v2::eval_v2_module(m, idx as u32, args, &init_mem, 50_000)
        .unwrap_or_else(|e| panic!("eval `{name}` failed: {e:?}"));
    (out.value, out.mem)
}

#[test]
fn rustc_bridge_unroll_and_frame_source_tests() {
    // Unroll edge cases from Rust source: nested loop back to bb0, counted array fill/sum,
    // pointer walk, early break, step > 1, zero-trip loop, and wrapping counter.
    let unroll_src = r#"#![no_std]
pub fn outer_loop_inner_while(mut a: u32, mut b: u32) -> u32 {
    loop {
        while a != b {
            a = a.wrapping_add(1);
        }
        if a != 0 {
            return a;
        }
        a = 0;
        b = 1;
    }
}

pub fn unroll_shapes(x: u32) -> u32 {
    let mut arr = [0u32; 8];
    let mut i = 0usize;
    while i < 8 {
        arr[i] = x.wrapping_add(i as u32);
        i += 1;
    }
    let mut sum = 0u32;
    let mut p: *const u32 = arr.as_ptr();
    let mut k = 0usize;
    while k < 8 {
        sum = sum.wrapping_add(unsafe { *p });
        p = unsafe { p.add(1) };
        k += 1;
    }
    let mut early = 0u32;
    for j in 0..8u32 {
        if j == (x & 7) {
            early = j;
            break;
        }
    }
    let mut step2 = 0u32;
    let mut s = 0u32;
    while s < 8 {
        step2 = step2.wrapping_add(arr[s as usize]);
        s += 2;
    }
    let mut zero_trip = 7u32;
    for z in 5..5u32 {
        zero_trip = z;
    }
    let mut wrap = u32::MAX - 2;
    let mut trips = 0u32;
    for _ in 0..5u32 {
        wrap = wrap.wrapping_add(1);
        trips = trips.wrapping_add(wrap & 1);
    }
    sum ^ (early << 4) ^ step2 ^ zero_trip ^ trips
}
"#;
    for opt in ["0", "2"] {
        let (m, fx) = compile_inline_rust_with_env(unroll_src, opt, &[], &[]).unwrap();
        assert_eq!(eval_fn(&m, "outer_loop_inner_while", &[5, 5]).0, 5);
        assert_eq!(eval_fn(&m, "outer_loop_inner_while", &[0, 0]).0, 1);
        let zeros = vec![0u8; fx.mem_size as usize];
        assert_dual_engine_eq(&fx, "outer_loop_inner_while", &[5, 5], &zeros, 5, &zeros);
        for x in [0u32, 3, 7, 19, 100] {
            let mut arr = [0u32; 8];
            for i in 0..8 {
                arr[i] = x.wrapping_add(i as u32);
            }
            let sum: u32 = arr.iter().fold(0u32, |a, &b| a.wrapping_add(b));
            let early = x & 7;
            let step2 = arr[0]
                .wrapping_add(arr[2])
                .wrapping_add(arr[4])
                .wrapping_add(arr[6]);
            let mut wrap = u32::MAX - 2;
            let mut trips = 0u32;
            for _ in 0..5u32 {
                wrap = wrap.wrapping_add(1);
                trips = trips.wrapping_add(wrap & 1);
            }
            let want = (sum ^ (early << 4) ^ step2 ^ 7 ^ trips) as u64;
            assert_eq!(eval_fn(&m, "unroll_shapes", &[x as u64]).0, want);
        }
    }

    // Frame soundness from Rust source: raw-pointer indexing into sibling struct fields,
    // arrays beside scalars, nested arrays, and &mut references across recursion.
    let frame_src = r#"#![no_std]
#[repr(C)]
struct S {
    a: [u32; 4],
    b: u32,
}

#[inline(never)]
unsafe fn write_next(q: *mut u32) {
    *q.add(1) = 999;
}

pub fn raw_index_container_of(i: usize) -> u32 {
    let mut s = S { a: [1, 2, 3, 4], b: 10 };
    let p: *mut u32 = &raw mut s.a[i];
    unsafe { *p.add(4 - i) = 99; }
    s.b
}

pub fn raw_index_via_call(i: usize) -> u32 {
    let mut s = S { a: [1, 2, 3, 4], b: 10 };
    unsafe {
        let p: *mut S = &raw mut s;
        let q: *mut u32 = &raw mut (*p).a[i];
        write_next(q);
    }
    s.b
}

pub fn raw_index_direct_via_call(i: usize) -> u32 {
    let mut s = S { a: [1, 2, 3, 4], b: 10 };
    let q: *mut u32 = &raw mut s.a[i];
    unsafe { write_next(q); }
    s.b
}

pub fn nested_and_scalar_beside(i: usize) -> u32 {
    let mut rows = [[1u32, 2], [3, 4]];
    let mut acc = 10u32;
    rows[i & 1][(i >> 1) & 1] = acc;
    acc = acc.wrapping_add(rows[0][0]).wrapping_add(rows[1][1]);
    acc
}

fn rec_bump(n: u32, out: &mut u32) {
    if n == 0 {
        return;
    }
    let mut local = n;
    rec_bump(n - 1, &mut local);
    *out = out.wrapping_add(local);
}

pub fn ref_into_recursion(n: u32) -> u32 {
    let mut total = 0u32;
    rec_bump(n, &mut total);
    total
}
"#;
    for opt in ["0", "2"] {
        let (m, _) = compile_inline_rust_with_env(frame_src, opt, &[], &[]).unwrap();
        for i in 0..4u64 {
            assert_eq!(eval_fn(&m, "raw_index_container_of", &[i]).0, 99, "opt={opt} i={i}");
        }
        assert_eq!(eval_fn(&m, "raw_index_via_call", &[3]).0, 999, "opt={opt}");
        assert_eq!(eval_fn(&m, "raw_index_direct_via_call", &[3]).0, 999, "opt={opt}");
        assert_eq!(eval_fn(&m, "nested_and_scalar_beside", &[0]).0, 24, "opt={opt}");
        assert_eq!(eval_fn(&m, "nested_and_scalar_beside", &[3]).0, 21, "opt={opt}");
        assert_eq!(eval_fn(&m, "ref_into_recursion", &[4]).0, 10, "opt={opt}");
    }
}

#[test]
fn rustc_bridge_known_stack_pointer_stays_opaque() {
    let src = r#"#![no_std]
pub fn ptr_eq_bug() -> u32 {
    let mut x: u32 = 1;
    let p: *mut u32 = &mut x;
    if (p as usize) == 0x3FC || (p as usize) == 0x3F8 {
        unsafe { *p = 99; }
    }
    x
}
"#;
    let (m, _) = compile_inline_rust_with_env(
        src,
        "2",
        &[("MAGNETITE_MEM_SIZE", "0"), ("MAGNETITE_STACK_SIZE", "1024")],
        &[],
    )
    .unwrap();
    assert_eq!(eval_fn(&m, "ptr_eq_bug", &[]).0, 99);
}

#[test]
fn rustc_bridge_store_only_and_private_static_entry() {
    let set_val_src = r#"#![no_std]
pub fn set_val(out: &mut u32, val: u32) {
    *out = val;
}
"#;
    let (m, _) = compile_inline_rust_with_env(set_val_src, "2", &[], &[]).unwrap();
    assert!(m.mem_size >= 4, "store-only function must keep linear memory");
    let (_, mem) = eval_fn(&m, "set_val", &[16, 0x1234_5678]);
    assert_eq!(u32::from_le_bytes(mem[16..20].try_into().unwrap()), 0x1234_5678);

    let ret_mem_src = r#"#![no_std]
pub fn make_triple(a: u32, b: u32, c: u32) -> (u32, u32, u32) {
    (a, b, c)
}
pub fn make_arr(x: u32) -> [u32; 4] {
    [x, x, x, x]
}
"#;
    let (m, _) = compile_inline_rust_with_env(ret_mem_src, "2", &[], &[]).unwrap();
    assert!(m.mem_size >= 16, "aggregate-returning functions must keep linear memory");
    let (_, mem_t) = eval_fn(&m, "make_triple", &[32, 11, 22, 33]);
    assert_eq!(u32::from_le_bytes(mem_t[32..36].try_into().unwrap()), 11);
    assert_eq!(u32::from_le_bytes(mem_t[40..44].try_into().unwrap()), 22);
    assert_eq!(u32::from_le_bytes(mem_t[48..52].try_into().unwrap()), 33);
    let (_, mem_a) = eval_fn(&m, "make_arr", &[64, 77]);
    assert_eq!(u32::from_le_bytes(mem_a[76..80].try_into().unwrap()), 77);

    let static_ref_src = r#"#![no_std]
static S: u32 = 0x1234_5678;
pub fn get_static() -> &'static u32 {
    &S
}
"#;
    let (m, _) = compile_inline_rust_with_env(static_ref_src, "2", &[], &[]).unwrap();
    assert!(m.mem_size > 0);
    let (ptr, mem_s) = eval_fn(&m, "get_static", &[]);
    let p = ptr as usize;
    assert_eq!(u32::from_le_bytes(mem_s[p..p + 4].try_into().unwrap()), 0x1234_5678);

    let private_static_src = r#"#![no_std]
static TABLE: [u32; 2] = [10, 20];
fn entry(i: usize) -> u32 {
    TABLE[0].wrapping_add(TABLE[i])
}
"#;
    let (m, _) = compile_inline_rust_with_env(private_static_src, "2", &[], &[]).unwrap();
    assert_eq!(eval_fn(&m, "entry", &[0]).0, 20);
    assert_eq!(eval_fn(&m, "entry", &[1]).0, 30);

    let mixed_static_src = r#"#![no_std]
static TABLE: [u32; 2] = [10, 20];
pub fn uses_table(i: usize) -> u32 {
    TABLE[0].wrapping_add(TABLE[i])
}
pub fn table_addr() -> usize {
    TABLE.as_ptr() as usize
}
pub fn raw_only_at_base() -> u32 {
    unsafe { *(20480 as *const u32) }
}
"#;
    let (m, _) = compile_inline_rust_with_env(mixed_static_src, "2", &[], &[]).unwrap();
    assert_eq!(eval_fn(&m, "uses_table", &[1]).0, 30);
    let (addr_of_table, _) = eval_fn(&m, "table_addr", &[]);
    assert_eq!(addr_of_table, 20480, "expected TABLE at stack_top (20480)");
    assert_eq!(
        eval_fn(&m, "raw_only_at_base", &[]).0,
        0,
        "function that does not reach static data must not fold static data loads"
    );
}

#[test]
fn rustc_bridge_memory_ret_aliasing_and_transmute_and_locals() {
    let alias_src = r#"#![no_std]
#[inline(never)]
fn swap_halves(a: &[[u32; 2]; 2]) -> [[u32; 2]; 2] {
    [a[1], a[0]]
}

#[inline(never)]
fn swap_by_val(a: [[u32; 2]; 2]) -> [[u32; 2]; 2] {
    [a[1], a[0]]
}

pub fn alias_ref() -> u32 {
    let mut x = [[1u32, 2], [3, 4]];
    x = swap_halves(&x);
    x[0][0] * 1000 + x[0][1] * 100 + x[1][0] * 10 + x[1][1]
}

pub fn alias_raw() -> u32 {
    let mut x = [[1u32, 2], [3, 4]];
    let p: *mut [[u32; 2]; 2] = &mut x;
    unsafe { *p = swap_halves(&*p); }
    x[0][0] * 1000 + x[0][1] * 100 + x[1][0] * 10 + x[1][1]
}

pub fn alias_val() -> u32 {
    let mut x = [[1u32, 2], [3, 4]];
    x = swap_by_val(x);
    x[0][0] * 1000 + x[0][1] * 100 + x[1][0] * 10 + x[1][1]
}
"#;
    let (m, _) = compile_inline_rust_with_env(alias_src, "2", &[], &[]).unwrap();
    assert_eq!(eval_fn(&m, "alias_ref", &[]).0, 3412);
    assert_eq!(eval_fn(&m, "alias_raw", &[]).0, 3412);
    assert_eq!(eval_fn(&m, "alias_val", &[]).0, 3412);

    let transmute_src = r#"#![no_std]
use core::num::NonZeroU8;

pub fn niche_transmute_none() -> u8 {
    let x: Option<bool> = None;
    let y: Option<NonZeroU8> = unsafe { core::mem::transmute(x) };
    match y {
        Some(v) => v.get(),
        None => 0,
    }
}

pub fn niche_transmute_reversed(flag: u32) -> u32 {
    enum A { None, Some(core::num::NonZeroU32) }
    enum B { Some(core::num::NonZeroU32), None }
    let a = if flag == 0 { A::None } else { A::Some(core::num::NonZeroU32::new(7).unwrap()) };
    let b: B = unsafe { core::mem::transmute(a) };
    match b {
        B::Some(v) => v.get(),
        B::None => 99,
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Src { a: u32, b: u32, c: u64 }

#[derive(Copy, Clone)]
struct Dst { a: u32, b: u32, c: u64 }

#[inline(never)]
fn scratch_inner(s: Src) -> u64 {
    let _small: u16 = unsafe { core::mem::transmute((1u8, 2u8)) };
    let d: Dst = unsafe { core::mem::transmute(s) };
    d.c
}

pub fn scratch_overflow_caller(x: u64) -> u64 {
    let guard = [x, x];
    let _ = scratch_inner(Src { a: 0x1111_1111, b: 0x2222_2222, c: 0xDEAD_BEEF_CAFE_BABE });
    guard[0]
}

pub fn distinct_const_locals() -> u32 {
    let a = [1u32, 2, 3, 4];
    let b = [1u32, 2, 3, 4];
    core::ptr::eq(&a, &b) as u32
}
"#;
    let (m, _) = compile_inline_rust_with_env(transmute_src, "0", &[], &[]).unwrap();
    assert_eq!(eval_fn(&m, "niche_transmute_none", &[]).0, 2);
    assert_eq!(eval_fn(&m, "niche_transmute_reversed", &[0]).0, 99);
    assert_eq!(eval_fn(&m, "niche_transmute_reversed", &[1]).0, 7);
    assert_eq!(
        eval_fn(&m, "scratch_overflow_caller", &[0x1234_5678_9ABC_DEF0]).0,
        0x1234_5678_9ABC_DEF0
    );
    assert_eq!(eval_fn(&m, "distinct_const_locals", &[]).0, 0);
}

#[test]
fn rustc_bridge_unsize_array_and_reject_unsound_cases() {
    let unsize_src = r#"#![no_std]
trait Foo {
    fn val(&self) -> u32;
}
struct Other(u32);
impl Foo for Other {
    fn val(&self) -> u32 { self.0 ^ 0xDEAD }
}
impl Foo for [u32; 1] {
    fn val(&self) -> u32 { self[0].wrapping_add(1) }
}
#[inline(never)]
fn call(f: &dyn Foo) -> u32 {
    f.val()
}
pub fn unsize_array_to_dyn(flag: u32) -> u32 {
    let o = Other(10);
    let a = [10u32; 1];
    let r: &dyn Foo = if flag == 0 { &o } else { &a };
    call(r)
}
"#;
    let (m, _) = compile_inline_rust_with_env(unsize_src, "2", &[], &[]).unwrap();
    assert_eq!(eval_fn(&m, "unsize_array_to_dyn", &[0]).0, 10 ^ 0xDEAD);
    assert_eq!(eval_fn(&m, "unsize_array_to_dyn", &[1]).0, 11);

    let align_src = r#"#![no_std]
trait T { fn f(&self) -> u32; }
impl T for u32 { fn f(&self) -> u32 { *self } }
pub fn bad_align() -> usize {
    let x = 1u32;
    let d: &dyn T = &x;
    core::mem::align_of_val(d)
}
"#;
    assert!(
        compile_inline_rust_with_env(align_src, "2", &[], &[]).is_err(),
        "align_of_val on &dyn Trait must be rejected"
    );

    let drop_dyn_src = r#"#![no_std]
trait T { fn dummy(&self) -> u32; }
struct D;
impl Drop for D { fn drop(&mut self) {} }
impl T for D { fn dummy(&self) -> u32 { 0 } }
pub fn bad_drop() {
    let mut d = core::mem::ManuallyDrop::new(D);
    let p: *mut dyn T = &mut *d;
    unsafe { core::ptr::drop_in_place(p); }
}
"#;
    assert!(
        compile_inline_rust_with_env(drop_dyn_src, "2", &[], &[]).is_err(),
        "drop_in_place::<dyn Trait> must be rejected"
    );

    let packed_src = r#"#![no_std]
#[repr(packed)]
pub struct Packed {
    pub tag: u8,
    pub val: u32,
}
pub fn read_packed(p: &Packed) -> u32 {
    p.val
}
"#;
    assert!(
        compile_inline_rust_with_env(packed_src, "2", &[], &[]).is_err(),
        "#[repr(packed)] structs must be rejected"
    );
}

#[test]
fn rustc_bridge_does_not_hijack_external_crate_methods() {
    let uid = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("magnetite-rustc-dep-{pid}-{uid}"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let dep_src = tmp_dir.join("dep.rs");
    let dep_rlib = tmp_dir.join("libdep.rlib");
    std::fs::write(
        &dep_src,
        r#"#![no_std]
pub struct Foo(pub u32);
pub struct Wrap<T>(pub T);
impl Wrap<u32> {
    #[inline]
    pub fn read(&self) -> u32 {
        self.0.wrapping_add(5)
    }
}
impl Foo {
    #[inline]
    pub fn wrapping_add(a: u32, b: u32) -> u32 {
        a.wrapping_add(b).wrapping_add(10)
    }
}
"#,
    )
    .unwrap();
    let dep_out = Command::new("rustc")
        .args([
            &format!("+{NIGHTLY_TOOLCHAIN}"),
            &format!("--target={RV32I_TARGET}"),
            "--crate-name=dep",
            "--crate-type=rlib",
            "--edition=2021",
            "-o",
            dep_rlib.to_str().unwrap(),
            dep_src.to_str().unwrap(),
        ])
        .output()
        .expect("compile dep rlib");
    assert!(
        dep_out.status.success(),
        "failed to build dep rlib:\n{}",
        String::from_utf8_lossy(&dep_out.stderr)
    );

    let caller_src = r#"#![no_std]
use dep::{Foo, Wrap};
pub fn call_ext_read(x: u32) -> u32 {
    let w = Wrap(x);
    w.read()
}
pub fn call_ext_wrap(a: u32, b: u32) -> u32 {
    Foo::wrapping_add(a, b)
}
"#;
    let dep_arg = format!("dep={}", dep_rlib.display());
    let (m, _) =
        compile_inline_rust_with_env(caller_src, "0", &[], &["--extern", &dep_arg]).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert_eq!(eval_fn(&m, "call_ext_read", &[41]).0, 46);
    assert_eq!(eval_fn(&m, "call_ext_wrap", &[1, 2]).0, 13);
}

