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
