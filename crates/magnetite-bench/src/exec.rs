//! Execute a function of a loadable image on Unicorn, counting executed instructions.

use magnetite_ir_v2::IntTy;
use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
use unicorn_engine::{RegisterARM64, RegisterRISCV, Unicorn};

use crate::link::Image;
use crate::Target;

const PAGE: u64 = 0x1000;
const RET_PC: u64 = 0x2000_0000;
const STACK_LO: u64 = 0x3000_0000;
const STACK_SIZE: u64 = 0x10_0000;
const STACK_TOP: u64 = STACK_LO + STACK_SIZE;
const MEM_BASE: u64 = 0x4000_0000;
/// Executed-instruction budget: the guard against a miscompiled image that never returns.
const MAX_INSNS: u64 = 1 << 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunResult {
    pub value: u64,
    pub mem: Vec<u8>,
    /// Instructions executed between entry and return (both targets use fixed 4-byte encodings).
    pub insns: u64,
}

fn page_up(n: u64) -> u64 {
    n.div_ceil(PAGE).max(1) * PAGE
}

const A64_ARG_REGS: [RegisterARM64; 8] = [
    RegisterARM64::X0,
    RegisterARM64::X1,
    RegisterARM64::X2,
    RegisterARM64::X3,
    RegisterARM64::X4,
    RegisterARM64::X5,
    RegisterARM64::X6,
    RegisterARM64::X7,
];

const RV_ARG_REGS: [RegisterRISCV; 8] = [
    RegisterRISCV::X10,
    RegisterRISCV::X11,
    RegisterRISCV::X12,
    RegisterRISCV::X13,
    RegisterRISCV::X14,
    RegisterRISCV::X15,
    RegisterRISCV::X16,
    RegisterRISCV::X17,
];

/// Call `image.entries[func]` under the platform C calling convention shared by all backends:
/// linear-memory base (when `init_mem` is non-empty) in the first argument register, then
/// `args` in order (`u64`/`i64` take a low/high register pair on RV32I).
pub fn run(
    image: &Image,
    func: usize,
    arg_tys: &[IntTy],
    ret_ty: IntTy,
    args: &[u64],
    init_mem: &[u8],
) -> Result<RunResult, String> {
    run_counting(
        image,
        func,
        arg_tys,
        ret_ty,
        args,
        init_mem,
        Counter::Blocks,
    )
}

/// How executed instructions are counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counter {
    /// Sum of translated-block sizes: fast, used for every measurement.
    Blocks,
    /// One callback per executed instruction: slow, the cross-check for `Blocks`.
    Instructions,
}

pub fn run_counting(
    image: &Image,
    func: usize,
    arg_tys: &[IntTy],
    ret_ty: IntTy,
    args: &[u64],
    init_mem: &[u8],
    counter: Counter,
) -> Result<RunResult, String> {
    let (arch, mode) = match image.target {
        Target::AArch64 => (Arch::ARM64, Mode::LITTLE_ENDIAN),
        Target::Rv32i => (Arch::RISCV, Mode::RISCV32),
    };
    let e = |what: &str| {
        let what = what.to_string();
        move |err| format!("unicorn {what}: {err:?}")
    };
    let mut uc = Unicorn::new_with_data(arch, mode, 0u64).map_err(e("init"))?;

    // Segments of one image may share a page: map the union of their page ranges once.
    let mut ranges: Vec<(u64, u64)> = image
        .segments
        .iter()
        .map(|s| {
            let base = s.addr & !(PAGE - 1);
            (base, base + page_up(s.addr + s.data.len() as u64 - base))
        })
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in ranges {
        match merged.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    for (lo, hi) in merged {
        uc.mem_map(lo, hi - lo, Prot::ALL).map_err(e("map image"))?;
    }
    for seg in &image.segments {
        uc.mem_write(seg.addr, &seg.data).map_err(e("load"))?;
    }
    uc.mem_map(RET_PC, PAGE, Prot::READ | Prot::EXEC)
        .map_err(e("map return pad"))?;
    uc.mem_map(STACK_LO, STACK_SIZE, Prot::READ | Prot::WRITE)
        .map_err(e("map stack"))?;
    let has_mem = !init_mem.is_empty();
    if has_mem {
        uc.mem_map(
            MEM_BASE,
            page_up(init_mem.len() as u64),
            Prot::READ | Prot::WRITE,
        )
        .map_err(e("map linear memory"))?;
        uc.mem_write(MEM_BASE, init_mem).map_err(e("init memory"))?;
    }

    match image.target {
        Target::AArch64 => {
            let mut regs = A64_ARG_REGS.iter();
            uc.reg_write(RegisterARM64::SP, STACK_TOP)
                .map_err(e("sp"))?;
            uc.reg_write(RegisterARM64::X30, RET_PC).map_err(e("lr"))?;
            if has_mem {
                uc.reg_write(*regs.next().unwrap(), MEM_BASE)
                    .map_err(e("arg"))?;
            }
            for (&a, &t) in args.iter().zip(arg_tys) {
                let r = regs.next().ok_or("too many arguments")?;
                uc.reg_write(*r, a & t.mask()).map_err(e("arg"))?;
            }
        }
        Target::Rv32i => {
            let mut regs = RV_ARG_REGS.iter();
            uc.reg_write(RegisterRISCV::X2, STACK_TOP)
                .map_err(e("sp"))?;
            uc.reg_write(RegisterRISCV::X1, RET_PC).map_err(e("ra"))?;
            if has_mem {
                uc.reg_write(*regs.next().unwrap(), MEM_BASE)
                    .map_err(e("arg"))?;
            }
            for (&a, &t) in args.iter().zip(arg_tys) {
                let a = a & t.mask();
                let r = regs.next().ok_or("too many arguments")?;
                uc.reg_write(*r, a & 0xFFFF_FFFF).map_err(e("arg"))?;
                if t.is_64() {
                    let r = regs.next().ok_or("too many arguments")?;
                    uc.reg_write(*r, a >> 32).map_err(e("arg"))?;
                }
            }
        }
    }

    fn count(uc: &mut Unicorn<'_, u64>, insns: u64) {
        *uc.get_data_mut() += insns;
        if *uc.get_data() > MAX_INSNS {
            let _ = uc.emu_stop();
        }
    }
    match counter {
        Counter::Blocks => {
            uc.add_block_hook(1, 0, |uc, _addr, size| count(uc, u64::from(size) / 4))
        }
        Counter::Instructions => uc.add_code_hook(1, 0, |uc, _addr, _size| count(uc, 1)),
    }
    .map_err(e("hook"))?;
    // No wall-clock timeout: Unicorn's timer misfires when several engines run on
    // different threads, and a time limit would make results depend on machine load.
    uc.emu_start(image.entries[func], RET_PC, 0, 0)
        .map_err(e("run"))?;
    if *uc.get_data() > MAX_INSNS {
        return Err(format!("did not return within {MAX_INSNS} instructions"));
    }

    let (pc, sp, value) = match image.target {
        Target::AArch64 => (
            uc.reg_read(RegisterARM64::PC).map_err(e("pc"))?,
            uc.reg_read(RegisterARM64::SP).map_err(e("sp"))?,
            uc.reg_read(RegisterARM64::X0).map_err(e("x0"))?,
        ),
        Target::Rv32i => {
            let lo = uc.reg_read(RegisterRISCV::X10).map_err(e("a0"))? & 0xFFFF_FFFF;
            let hi = uc.reg_read(RegisterRISCV::X11).map_err(e("a1"))? & 0xFFFF_FFFF;
            (
                uc.reg_read(RegisterRISCV::PC).map_err(e("pc"))?,
                uc.reg_read(RegisterRISCV::X2).map_err(e("sp"))?,
                lo | (hi << 32),
            )
        }
    };
    if pc != RET_PC {
        return Err(format!("did not return: stopped at pc=0x{pc:x}"));
    }
    if sp != STACK_TOP {
        return Err(format!("stack pointer not restored: sp=0x{sp:x}"));
    }
    let mem = if has_mem {
        uc.mem_read_as_vec(MEM_BASE, init_mem.len())
            .map_err(e("read memory"))?
    } else {
        Vec::new()
    };
    Ok(RunResult {
        value: value & ret_ty.mask(),
        mem,
        insns: *uc.get_data(),
    })
}
