//! `magnetite-bench`: print the code-size, executed-instruction, and compile-time gap between
//! Magnetite's `MiniIR v2` backends and Cranelift / LLVM on the kernel corpus, and the Rust
//! features `rustc_codegen_magnetite` compiles correctly out of the probe corpus.
//!
//!   magnetite-bench            print the gap summaries, compile times and parity count
//!   magnetite-bench --table    print the deterministic measurement table
//!   magnetite-bench --parity   print the Rust-feature parity table
//!   magnetite-bench --parity S the same, for the probes whose name contains S
//!   magnetite-bench --e2e      print what each probe costs under Magnetite and under rustc's LLVM
//!   magnetite-bench --e2e S    the same, for the probes whose name contains S
//!   magnetite-bench --profile S print the instructions each probe named like S executes, by function
//!   magnetite-bench --hot S     print the straight runs of code each such probe spends the most in
//!   magnetite-bench --mix S     print the kinds of instruction each such probe executes, beside rustc's LLVM at -O3
//!   magnetite-bench --bless    rewrite `artifacts/v2_bench_gap.tsv`, `v2_rust_parity.tsv` and `v2_rust_e2e.tsv`
//!   magnetite-bench --emit DIR write every backend's code as `DIR/<kernel>.<target>.<backend>.s`

use std::path::Path;
use std::process::Command;

use magnetite_bench::e2e::{hot_blocks, instruction_mix, measure_e2e, profile_probes, RUSTC_LLVM};
use magnetite_bench::kernels::{lower_kernel, CORPUS};
use magnetite_bench::measure::{
    build_all, geomean_ratio, measure_kernel, render_rows, Row, TimeRow,
};
use magnetite_bench::parity::{
    measure_parity, measure_probes, render_parity, supported, ParityRow,
};
use magnetite_bench::{llvm_tool, repo_root, Target};

/// Disassemble every backend's code for every kernel into `dir`, one function label per
/// `MiniIR v2` function, for side-by-side reading.
fn emit_listings(dir: &Path, work: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    for file in CORPUS {
        let kdir = work.join(file.name);
        std::fs::create_dir_all(&kdir).map_err(|e| e.to_string())?;
        let m = lower_kernel(file, &kdir);
        for target in [Target::AArch64, Target::Rv32i] {
            for built in build_all(&m, target, &kdir)? {
                let stem = format!("{}.{}.{}", file.name, target.name(), built.backend);
                let bin = kdir.join(format!("{stem}.bin"));
                std::fs::write(&bin, &built.image.text).map_err(|e| e.to_string())?;
                let (bfd, triple) = match target {
                    Target::AArch64 => ("elf64-littleaarch64", "aarch64"),
                    Target::Rv32i => ("elf32-littleriscv", "riscv32"),
                };
                // Wrap the raw code in an ELF, then label each function at its offset.
                let raw_elf = kdir.join(format!("{stem}.raw.elf"));
                let elf = kdir.join(format!("{stem}.elf"));
                let mut wrap = Command::new(llvm_tool("llvm-objcopy"));
                wrap.args(["-I", "binary", "-O", bfd])
                    .arg("--rename-section=.data=.text,code")
                    .arg(&bin)
                    .arg(&raw_elf);
                let mut label = Command::new(llvm_tool("llvm-objcopy"));
                for (fi, f) in m.functions.iter().enumerate() {
                    label.arg(format!(
                        "--add-symbol={}=.text:0x{:x},function",
                        String::from_utf8_lossy(&f.name),
                        built.image.entries[fi] - built.image.text_addr
                    ));
                }
                label.arg(&raw_elf).arg(&elf);
                for mut cmd in [wrap, label] {
                    let out = cmd.output().map_err(|e| e.to_string())?;
                    if !out.status.success() {
                        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
                    }
                }
                let out = Command::new(llvm_tool("llvm-objdump"))
                    .args(["-d", "--no-show-raw-insn", "--no-print-imm-hex"])
                    .arg(format!("--triple={triple}"))
                    .arg(&elf)
                    .output()
                    .map_err(|e| e.to_string())?;
                if !out.status.success() {
                    return Err(String::from_utf8_lossy(&out.stderr).into_owned());
                }
                std::fs::write(dir.join(format!("{stem}.s")), out.stdout)
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

fn parity_or_exit(work: &Path) -> Vec<ParityRow> {
    measure_parity(&work.join("parity")).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    })
}

fn main() {
    let mode = std::env::args().nth(1);
    let work = std::env::temp_dir().join(format!("magnetite-bench-{}", std::process::id()));
    if mode.as_deref() == Some("--parity") {
        let filter = std::env::args().nth(2).unwrap_or_default();
        let rows = measure_probes(&work.join("parity"), &filter).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(1);
        });
        print!("{}", render_parity(&rows));
        let _ = std::fs::remove_dir_all(&work);
        return;
    }
    if mode.as_deref() == Some("--e2e") {
        let filter = std::env::args().nth(2).unwrap_or_default();
        let rows = measure_e2e(&work.join("e2e"), &filter).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(1);
        });
        print!("{}", render_rows(&rows));
        let _ = std::fs::remove_dir_all(&work);
        return;
    }
    if let Some("--profile" | "--hot" | "--mix") = mode.as_deref() {
        let filter = std::env::args().nth(2).unwrap_or_default();
        let result = match mode.as_deref() {
            Some("--hot") => hot_blocks(&work.join("hot"), &filter),
            Some("--mix") => instruction_mix(&work.join("mix"), &filter),
            _ => profile_probes(&work.join("profile"), &filter),
        };
        let _ = std::fs::remove_dir_all(&work);
        match result {
            Ok(table) => print!("{table}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    if mode.as_deref() == Some("--emit") {
        let dir = std::env::args().nth(2).expect("--emit needs a directory");
        let result = emit_listings(Path::new(&dir), &work);
        let _ = std::fs::remove_dir_all(&work);
        if let Err(e) = result {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    let mut rows: Vec<Row> = Vec::new();
    let mut times: Vec<TimeRow> = Vec::new();
    for file in CORPUS {
        match measure_kernel(file, &work.join(file.name)) {
            Ok((r, t)) => {
                rows.extend(r);
                times.extend(t);
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    }
    let table = render_rows(&rows);
    let (parity, e2e) = match mode.as_deref() {
        None | Some("--bless") => {
            let e2e = measure_e2e(&work.join("e2e"), "").unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            (parity_or_exit(&work), e2e)
        }
        _ => (Vec::new(), Vec::new()),
    };
    let _ = std::fs::remove_dir_all(&work);

    match mode.as_deref() {
        Some("--table") => print!("{table}"),
        Some("--bless") => {
            for (name, text) in [
                ("artifacts/v2_bench_gap.tsv", &table),
                ("artifacts/v2_rust_parity.tsv", &render_parity(&parity)),
                ("artifacts/v2_rust_e2e.tsv", &render_rows(&e2e)),
            ] {
                let path = repo_root().join(name);
                std::fs::write(&path, text).expect("write baseline");
                println!("wrote {}", path.display());
            }
        }
        Some(other) => {
            eprintln!("unknown argument {other}");
            std::process::exit(2);
        }
        None => {
            let (off, total) = supported(&parity, false);
            let (on, _) = supported(&parity, true);
            println!(
                "Rust feature probes compiled with LLVM's answers: {off}/{total} (overflow checks off), {on}/{total} (on)\n"
            );
            println!("Magnetite / other, geometric mean over the corpus (1.00 = parity, lower is better)");
            for (target, others) in [
                (
                    "aarch64",
                    &["cranelift-none", "cranelift-speed", "llvm-O0", "llvm-O2"][..],
                ),
                ("rv32i", &["llvm-O0", "llvm-O2"][..]),
            ] {
                for other in others {
                    let insns = geomean_ratio(&rows, "insns", target, other).unwrap_or(f64::NAN);
                    let size = geomean_ratio(&rows, "size", target, other).unwrap_or(f64::NAN);
                    println!(
                        "  {target:8} vs {other:16} executed instructions {insns:5.2}x   code size {size:5.2}x"
                    );
                }
            }
            let probes = e2e
                .iter()
                .filter(|r| r.metric == "size" && r.backend == "magnetite");
            println!(
                "\nRust source to RV32I, Magnetite / rustc's own backend, geometric mean over {} probes",
                probes.count()
            );
            for (other, _) in RUSTC_LLVM {
                let insns = geomean_ratio(&e2e, "insns", "rv32i", other).unwrap_or(f64::NAN);
                let size = geomean_ratio(&e2e, "size", "rv32i", other).unwrap_or(f64::NAN);
                println!(
                    "  {:8} vs {other:16} executed instructions {insns:5.2}x   code size {size:5.2}x",
                    "rv32i"
                );
            }
            println!("\nCompile time per kernel file (one run, microseconds)");
            println!(
                "  {:8} {:8} {:16} {:>10} {:>12}",
                "kernel", "target", "backend", "codegen", "validation"
            );
            for t in &times {
                println!(
                    "  {:8} {:8} {:16} {:>10} {:>12}",
                    t.subject,
                    t.target,
                    t.backend,
                    t.time.codegen.as_micros(),
                    t.time.validation.as_micros()
                );
            }
        }
    }
}
