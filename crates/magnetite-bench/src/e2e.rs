//! What a Rust source file costs end to end on RV32I: every probe `rustc_codegen_magnetite`
//! accepts, built by Magnetite and by rustc's own LLVM backend, on the same inputs.
//!
//! The kernel corpus hands every backend one `MiniIR v2` module, so it cannot see what the
//! MIR lowering costs: frames in linear memory, entry wrappers, generated helpers. Here the
//! two compilers share only the source. The results must agree as well, which checks the
//! lowering against a second, 32-bit build of each probe.

use std::path::Path;

use magnetite_ir_v2::IntTy;

use crate::exec::{self, RunError};
use crate::kernels::{func_index, lower_source};
use crate::link::Image;
use crate::measure::{magnetite, Row};
use crate::parity::{inputs, probe_names, probes_dir, rustc};
use crate::{func_symbol, Target};

/// rustc's own backend: the name of its rows, and its `opt-level`.
pub const RUSTC_LLVM: [(&str, &str); 2] = [("rustc-llvm-O0", "0"), ("rustc-llvm-O3", "3")];

/// Build `source` for RV32I with rustc's LLVM backend, `probe` exported as `func_symbol(0)`.
fn rustc_llvm_image(source: &str, stem: &str, level: &str, work: &Path) -> Result<Image, String> {
    let dir = work.join(format!("{stem}_O{level}"));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let src = dir.join("probe.rs");
    let lib = dir.join("libprobe.a");
    // A panic ends in a jump to itself, which `exec` reports as a trap.
    let entry = format!(
        r#"
#[no_mangle]
pub extern "C" fn {}(x: u32) -> u32 {{
    probe(x)
}}

#[panic_handler]
fn panic_handler(_: &core::panic::PanicInfo<'_>) -> ! {{
    loop {{}}
}}
"#,
        func_symbol(0)
    );
    std::fs::write(&src, format!("#![no_std]\n{source}{entry}")).map_err(|e| e.to_string())?;
    let out = rustc()
        .args([
            "--target=riscv32i-unknown-none-elf",
            "--crate-type=staticlib",
            "--edition=2021",
            "-A",
            "warnings",
            "-C",
            "debug-assertions=off",
            "-C",
            "overflow-checks=off",
            "-C",
            "panic=abort",
            "-C",
            "codegen-units=1",
            "-C",
        ])
        .arg(format!("opt-level={level}"))
        .arg("-o")
        .arg(&lib)
        .arg(&src)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "rustc at opt-level {level} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Image::link_staticlib(Target::Rv32i, &lib, &dir)
}

/// The rows of one probe: none when the Magnetite backend refuses it.
fn measure_probe(name: &str, work: &Path) -> Result<Vec<Row>, String> {
    let source = std::fs::read_to_string(probes_dir().join(format!("{name}.rs")))
        .map_err(|e| e.to_string())?;
    let src = work.join(format!("{name}.rs"));
    std::fs::write(&src, format!("#![no_std]\n{source}")).map_err(|e| e.to_string())?;
    let Ok(m) = lower_source(&src, 0, false, work) else {
        return Ok(Vec::new());
    };
    let mem = vec![0u8; m.mem_size as usize];
    let mut builds = vec![(
        "magnetite",
        func_index(&m, "probe"),
        &mem[..],
        magnetite(&m, Target::Rv32i)?.image,
    )];
    for (backend, level) in RUSTC_LLVM {
        let image = rustc_llvm_image(&source, name, level, work)?;
        builds.push((backend, 0, &[][..], image));
    }

    // Instructions over the inputs every build returns on.
    let mut insns = vec![0u64; builds.len()];
    for x in inputs() {
        let mut runs = Vec::with_capacity(builds.len());
        for (backend, func, mem, image) in &builds {
            let args = [u64::from(x)];
            runs.push(
                match exec::run(image, *func, &[IntTy::U32], IntTy::U32, &args, mem) {
                    Ok(r) => Some((r.value as u32, r.insns)),
                    Err(RunError::Trapped) => None,
                    Err(RunError::Failed(e)) => return Err(format!("{backend} on {x}: {e}")),
                },
            );
        }
        let value = |i: usize| runs[i].map(|(value, _)| value);
        if let Some(i) = (1..runs.len()).find(|&i| value(i) != value(0)) {
            return Err(format!(
                "probe({x}) is {:?} under Magnetite, {:?} under {}",
                value(0),
                value(i),
                builds[i].0
            ));
        }
        if runs[0].is_some() {
            for (total, run) in insns.iter_mut().zip(&runs) {
                *total += run.map_or(0, |(_, insns)| insns);
            }
        }
    }

    let mut rows = Vec::new();
    for ((backend, _, _, image), insns) in builds.iter().zip(insns) {
        let row = |metric, value| Row {
            metric,
            subject: name.to_string(),
            target: Target::Rv32i.name(),
            backend,
            value,
        };
        rows.push(row("size", image.text_bytes));
        if insns > 0 {
            rows.push(row("insns", insns));
        }
    }
    Ok(rows)
}

/// The probes whose name contains `filter`, in the row format of the gap table.
pub fn measure_e2e(work: &Path, filter: &str) -> Result<Vec<Row>, String> {
    std::fs::create_dir_all(work).map_err(|e| e.to_string())?;
    let names: Vec<String> = probe_names()
        .into_iter()
        .filter(|n| n.contains(filter))
        .collect();
    if names.is_empty() {
        return Err(format!("no probe is named like `{filter}`"));
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(names.len());
    let results: Vec<Result<Vec<Row>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let names = &names;
                s.spawn(move || {
                    names
                        .iter()
                        .skip(t)
                        .step_by(threads)
                        .map(|name| measure_probe(name, work).map_err(|e| format!("{name}: {e}")))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let rows = results.into_iter().collect::<Result<Vec<_>, _>>()?;
    Ok(rows.into_iter().flatten().collect())
}

/// Straight runs of code a `--hot` table lists for a probe.
const HOT_BLOCKS: usize = 16;

/// The straight runs of code that execute the most instructions in each probe named like
/// `filter` under Magnetite, over the inputs the probe returns on: the function, the offset
/// of the run in the function, and the share of the probe's instructions spent in it.
pub fn hot_blocks(work: &Path, filter: &str) -> Result<String, String> {
    std::fs::create_dir_all(work).map_err(|e| e.to_string())?;
    let mut out = String::from("probe\tfunction\toffset\tinsns\tshare\n");
    for name in probe_names().into_iter().filter(|n| n.contains(filter)) {
        let source = std::fs::read_to_string(probes_dir().join(format!("{name}.rs")))
            .map_err(|e| e.to_string())?;
        let src = work.join(format!("{name}.rs"));
        std::fs::write(&src, format!("#![no_std]\n{source}")).map_err(|e| e.to_string())?;
        let Ok(m) = lower_source(&src, 0, false, work) else {
            continue;
        };
        let func = func_index(&m, "probe");
        let mem = vec![0u8; m.mem_size as usize];
        let image = magnetite(&m, Target::Rv32i)?.image;
        let mut per_block: std::collections::BTreeMap<u64, u64> = Default::default();
        for x in inputs() {
            let args = [u64::from(x)];
            match exec::run_by_block(&image, func, &[IntTy::U32], IntTy::U32, &args, &mem) {
                Ok((_, blocks)) => {
                    for (pc, insns) in blocks {
                        *per_block.entry(pc).or_default() += insns;
                    }
                }
                Err(RunError::Trapped) => {}
                Err(RunError::Failed(e)) => return Err(format!("{name} on {x}: {e}")),
            }
        }
        let total: u64 = per_block.values().sum();
        let mut starts: Vec<(u64, usize)> = image.entries.iter().copied().zip(0..).collect();
        starts.sort_unstable();
        let mut hot: Vec<(u64, u64)> = per_block.into_iter().map(|(pc, n)| (n, pc)).collect();
        hot.sort_by(|a, b| b.cmp(a));
        for (insns, pc) in hot.into_iter().take(HOT_BLOCKS) {
            let after = starts.partition_point(|&(start, _)| start <= pc);
            let Some(&(start, f)) = after.checked_sub(1).and_then(|i| starts.get(i)) else {
                continue;
            };
            let function = String::from_utf8_lossy(&m.functions[f].name);
            let share = 100.0 * insns as f64 / total.max(1) as f64;
            let offset = pc - start;
            out.push_str(&format!(
                "{name}\t{function}\t0x{offset:x}\t{insns}\t{share:.1}%\n"
            ));
        }
    }
    Ok(out)
}

/// The kinds of instruction a `--mix` table counts.
const CLASSES: [&str; 11] = [
    "register move",
    "constant",
    "arithmetic",
    "memory base",
    "load",
    "store",
    "stack",
    "branch",
    "jump",
    "call",
    "return",
];

/// The class of the RV32I instruction `word`, which `before` precedes in the code.
fn class_of(word: u32, before: Option<u32>) -> usize {
    const SP: u32 = 2;
    const MEM_BASE: u32 = 27;
    let field = |shift: u32, bits: u32| (word >> shift) & ((1 << bits) - 1);
    let (opcode, rd, funct3) = (field(0, 7), field(7, 5), field(12, 3));
    let (rs1, rs2, imm) = (field(15, 5), field(20, 5), field(20, 12));
    let index = |name: &str| CLASSES.iter().position(|class| *class == name).unwrap();
    // The low half of a constant whose high half the instruction before loaded.
    let completes = before.is_some_and(|b| b & 0x7F == 0x37 && (b >> 7) & 31 == rs1 && rd == rs1);
    index(match opcode {
        0x37 | 0x17 => "constant",
        0x13 if funct3 == 0 && (rs1 == 0 || completes) => "constant",
        0x13 if funct3 == 0 && rd == SP && rs1 == SP => "stack",
        0x13 if funct3 == 0 && imm == 0 => "register move",
        0x33 if funct3 == 0 && word >> 25 == 0 && (rs1 == MEM_BASE || rs2 == MEM_BASE) => {
            "memory base"
        }
        0x03 | 0x23 if rs1 == SP => "stack",
        0x03 => "load",
        0x23 => "store",
        0x63 => "branch",
        0x6F if rd == 0 => "jump",
        0x67 if rd == 0 && rs1 == 1 => "return",
        0x67 if rd == 0 => "jump",
        0x6F | 0x67 => "call",
        _ => "arithmetic",
    })
}

/// The instructions `image` executes on `args`, by class; `None` if it traps.
fn mix_of(
    image: &Image,
    func: usize,
    args: &[u64],
    mem: &[u8],
) -> Result<Option<Vec<u64>>, String> {
    let times = match exec::run_by_instruction(image, func, &[IntTy::U32], IntTy::U32, args, mem) {
        Ok((_, times)) => times,
        Err(RunError::Trapped) => return Ok(None),
        Err(RunError::Failed(e)) => return Err(e),
    };
    let word_at = |pc: u64| {
        let at = usize::try_from(pc.checked_sub(image.text_addr)?).ok()?;
        let bytes = image.text.get(at..at.checked_add(4)?)?;
        Some(u32::from_le_bytes(bytes.try_into().unwrap()))
    };
    let mut mix = vec![0u64; CLASSES.len()];
    for (pc, times) in times {
        let Some(word) = word_at(pc) else {
            return Err(format!("the instruction at {pc:#x} is outside the code"));
        };
        mix[class_of(word, pc.checked_sub(4).and_then(word_at))] += times;
    }
    Ok(Some(mix))
}

/// What kinds of instruction each probe named like `filter` executes under Magnetite and
/// under rustc's LLVM backend at `-O3`, over the inputs the probe returns on. The lines of
/// `*` are the mean over the probes of each kind per hundred instructions of the LLVM
/// build, so that every probe weighs the same.
pub fn instruction_mix(work: &Path, filter: &str) -> Result<String, String> {
    std::fs::create_dir_all(work).map_err(|e| e.to_string())?;
    let mut per_probe = String::new();
    let mut mean = vec![(0.0f64, 0.0f64); CLASSES.len()];
    let mut probes = 0u32;
    for name in probe_names().into_iter().filter(|n| n.contains(filter)) {
        let source = std::fs::read_to_string(probes_dir().join(format!("{name}.rs")))
            .map_err(|e| e.to_string())?;
        let src = work.join(format!("{name}.rs"));
        std::fs::write(&src, format!("#![no_std]\n{source}")).map_err(|e| e.to_string())?;
        let Ok(m) = lower_source(&src, 0, false, work) else {
            continue;
        };
        let mem = vec![0u8; m.mem_size as usize];
        let ours = magnetite(&m, Target::Rv32i)?.image;
        let theirs = rustc_llvm_image(&source, &name, "3", work)?;
        let func = func_index(&m, "probe");
        let mut mixes = [vec![0u64; CLASSES.len()], vec![0u64; CLASSES.len()]];
        for x in inputs() {
            let args = [u64::from(x)];
            let on = |what: &str, e: String| format!("{name} under {what} on {x}: {e}");
            let Some(a) = mix_of(&ours, func, &args, &mem).map_err(|e| on("Magnetite", e))? else {
                continue;
            };
            let Some(b) = mix_of(&theirs, 0, &args, &[]).map_err(|e| on("LLVM", e))? else {
                continue;
            };
            for (total, run) in mixes.iter_mut().zip([a, b]) {
                total.iter_mut().zip(run).for_each(|(t, r)| *t += r);
            }
        }
        let theirs_total: u64 = mixes[1].iter().sum();
        if theirs_total == 0 {
            continue;
        }
        probes += 1;
        for (class, label) in CLASSES.iter().enumerate() {
            let (a, b) = (mixes[0][class], mixes[1][class]);
            mean[class].0 += 100.0 * a as f64 / theirs_total as f64;
            mean[class].1 += 100.0 * b as f64 / theirs_total as f64;
            per_probe.push_str(&format!("{name}\t{label}\t{a}\t{b}\n"));
        }
    }
    let mut out = String::from("probe\tclass\tmagnetite\trustc-llvm-O3\n");
    let n = f64::from(probes.max(1));
    for (label, (a, b)) in CLASSES.iter().zip(&mean) {
        out.push_str(&format!("*\t{label}\t{:.1}\t{:.1}\n", a / n, b / n));
    }
    let (a, b) = mean.iter().fold((0.0, 0.0), |t, m| (t.0 + m.0, t.1 + m.1));
    out.push_str(&format!("*\tall\t{:.1}\t{:.1}\n", a / n, b / n));
    Ok(out + &per_probe)
}

/// Where the instructions of each probe named like `filter` go under Magnetite: one line per
/// `MiniIR v2` function, over the inputs the probe returns on.
pub fn profile_probes(work: &Path, filter: &str) -> Result<String, String> {
    std::fs::create_dir_all(work).map_err(|e| e.to_string())?;
    let mut out = String::from("probe\tfunction\tinsns\n");
    for name in probe_names().into_iter().filter(|n| n.contains(filter)) {
        let source = std::fs::read_to_string(probes_dir().join(format!("{name}.rs")))
            .map_err(|e| e.to_string())?;
        let src = work.join(format!("{name}.rs"));
        std::fs::write(&src, format!("#![no_std]\n{source}")).map_err(|e| e.to_string())?;
        let Ok(m) = lower_source(&src, 0, false, work) else {
            continue;
        };
        let func = func_index(&m, "probe");
        let mem = vec![0u8; m.mem_size as usize];
        let image = magnetite(&m, Target::Rv32i)?.image;
        let mut per_func = vec![0u64; m.functions.len()];
        for x in inputs() {
            let args = [u64::from(x)];
            match exec::run_profiled(&image, func, &[IntTy::U32], IntTy::U32, &args, &mem) {
                Ok((_, insns)) => per_func.iter_mut().zip(insns).for_each(|(t, i)| *t += i),
                Err(RunError::Trapped) => {}
                Err(RunError::Failed(e)) => return Err(format!("{name} on {x}: {e}")),
            }
        }
        let mut lines: Vec<(u64, String)> = per_func
            .into_iter()
            .zip(&m.functions)
            .filter(|(insns, _)| *insns > 0)
            .map(|(insns, f)| (insns, String::from_utf8_lossy(&f.name).into_owned()))
            .collect();
        lines.sort_by(|a, b| b.cmp(a));
        for (insns, function) in lines {
            out.push_str(&format!("{name}\t{function}\t{insns}\n"));
        }
    }
    Ok(out)
}
