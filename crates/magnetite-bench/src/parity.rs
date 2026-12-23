//! Rust-feature parity of `rustc_codegen_magnetite` with rustc's own LLVM backend.
//!
//! Each file in `probes/` exercises one language or library feature behind
//! `pub fn probe(x: u32) -> u32`. A probe is built twice from the same source: natively by
//! LLVM, and by the Magnetite backend into `MiniIR v2` and on into verified RV32I and AArch64
//! code. Where Magnetite accepts a probe, every input must give the native answer, a native
//! panic matching a trap. Where it does not, its diagnostic is recorded: those rows are the
//! parity gap. MIR lowering is outside both verified gates, so this comparison is its test.

use std::path::{Path, PathBuf};
use std::process::Command;

use magnetite_ir_v2::IntTy;

use crate::exec::{self, RunError};
use crate::interp::{interp, InterpError};
use crate::kernels::{func_index, lower_source};
use crate::measure::magnetite;
use crate::{repo_root, Target, NIGHTLY_TOOLCHAIN};

/// Edge values every probe is called with.
const EDGE_INPUTS: [u32; 36] = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    15,
    16,
    26,
    31,
    32,
    33,
    63,
    64,
    100,
    127,
    128,
    255,
    256,
    999,
    1000,
    1001,
    0xDEAD,
    0xFFFF,
    0x1_0000,
    0x7FFF_FFFF,
    0x8000_0000,
    0x8000_0001,
    0xFFFF_FF00,
    0xFFFF_FFF0,
    0xFFFF_FFFE,
    0xFFFF_FFFF,
];

/// Arguments every probe is called with: the edge values, then a fixed pseudo-random sample.
pub fn inputs() -> Vec<u32> {
    let mut out = EDGE_INPUTS.to_vec();
    let mut state = 0x9E37_79B9u32;
    for _ in 0..28 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        out.push(state);
    }
    out
}

const MAX_FUEL: u64 = 10_000_000;

/// The value a call returned, or `None` when it panicked (natively) or trapped.
type Answer = Option<u32>;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ParityRow {
    pub probe: String,
    pub overflow_checks: bool,
    /// `None` when Magnetite compiled the probe and agreed with LLVM on every input;
    /// otherwise the backend's reason for refusing it.
    pub unsupported: Option<String>,
}

pub(crate) fn probes_dir() -> PathBuf {
    repo_root().join("crates/magnetite-bench/probes")
}

pub fn probe_names() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(probes_dir())
        .expect("probes directory")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn on_off(flag: bool) -> &'static str {
    if flag {
        "on"
    } else {
        "off"
    }
}

pub(crate) fn rustc() -> Command {
    let mut cmd = Command::new("rustc");
    cmd.env_remove("RUSTFLAGS")
        .env_remove("RUSTC")
        .env_remove("RUSTUP_TOOLCHAIN")
        .arg(format!("+{NIGHTLY_TOOLCHAIN}"));
    cmd
}

/// Build the probe for the host with LLVM and call it once per input.
fn native_answers(
    source: &str,
    stem: &str,
    checks: bool,
    work: &Path,
) -> Result<Vec<Answer>, String> {
    let src = work.join(format!("{stem}_native.rs"));
    let bin = work.join(format!("{stem}_native"));
    // One line per argument: the result, or `panic`.
    let main = r#"
fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    for arg in std::env::args().skip(1) {
        let x: u32 = arg.parse().unwrap();
        match std::panic::catch_unwind(|| probe(x)) {
            Ok(v) => println!("{v}"),
            Err(_) => println!("panic"),
        }
    }
}
"#;
    std::fs::write(&src, format!("{source}{main}")).map_err(|e| e.to_string())?;
    let out = rustc()
        .args([
            "--edition=2021",
            "-C",
            "opt-level=3",
            "-A",
            "warnings",
            "-C",
        ])
        .arg(format!("overflow-checks={}", on_off(checks)))
        .arg("-o")
        .arg(&bin)
        .arg(&src)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "native build failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let inputs = inputs();
    let run = Command::new(&bin)
        .args(inputs.iter().map(u32::to_string))
        .output()
        .map_err(|e| e.to_string())?;
    if !run.status.success() {
        return Err(format!("native run ended with {:?}", run.status.code()));
    }
    let answers: Vec<Answer> = String::from_utf8_lossy(&run.stdout)
        .lines()
        .map(|line| match line {
            "panic" => Ok(None),
            value => value
                .parse()
                .map(Some)
                .map_err(|e| format!("native output `{value}`: {e}")),
        })
        .collect::<Result<_, _>>()?;
    if answers.len() != inputs.len() {
        return Err(format!(
            "native run printed {} results for {} inputs",
            answers.len(),
            inputs.len()
        ));
    }
    Ok(answers)
}

/// The one-line reason out of the backend's diagnostics.
fn reason(stderr: &str) -> String {
    let line = stderr
        .lines()
        .find(|l| l.starts_with("error"))
        .unwrap_or("error: no diagnostic");
    let msg = line
        .split_once("MIR to MiniIR v2: ")
        .or_else(|| line.split_once("rustc_codegen_magnetite: "))
        .map_or(line, |(_, m)| m);
    let msg = msg
        .strip_prefix("in function `")
        .and_then(|m| m.split_once("`: "))
        .map_or(msg, |(_, m)| m);
    msg.chars().take(96).collect()
}

/// Build the probe with the Magnetite backend and call it once per input on the reference
/// interpreter and on the verified RV32I and AArch64 images, which must all agree.
fn magnetite_answers(
    source: &str,
    stem: &str,
    checks: bool,
    work: &Path,
) -> Result<Result<Vec<Answer>, String>, String> {
    let src = work.join(format!("{stem}.rs"));
    std::fs::write(&src, format!("#![no_std]\n{source}")).map_err(|e| e.to_string())?;
    let m = match lower_source(&src, 0, checks, work) {
        Ok(m) => m,
        Err(stderr) => return Ok(Err(reason(&stderr))),
    };
    let func = func_index(&m, "probe");
    let mem = vec![0u8; m.mem_size as usize];
    let images = [
        magnetite(&m, Target::Rv32i)?.image,
        magnetite(&m, Target::AArch64)?.image,
    ];
    let inputs = inputs();
    let mut answers = Vec::with_capacity(inputs.len());
    for &x in &inputs {
        let args = [u64::from(x)];
        let want: Answer = match interp(&m, func, &args, &mem, MAX_FUEL) {
            Ok(o) => Some(o.value as u32),
            Err(InterpError::Trapped) => None,
            Err(e) => return Err(format!("reference interpreter on {x}: {e:?}")),
        };
        for image in &images {
            let got: Answer = match exec::run(image, func, &[IntTy::U32], IntTy::U32, &args, &mem) {
                Ok(r) => Some(r.value as u32),
                Err(RunError::Trapped) => None,
                Err(RunError::Failed(e)) => {
                    return Err(format!("{} image on {x}: {e}", image.target.name()))
                }
            };
            if got != want {
                return Err(format!(
                    "{} image on {x}: {got:?}, reference interpreter {want:?}",
                    image.target.name()
                ));
            }
        }
        answers.push(want);
    }
    Ok(Ok(answers))
}

/// Compare one probe under one overflow-check setting. An answer that differs from LLVM's is
/// an error, not a row.
pub fn check_probe(name: &str, checks: bool, work: &Path) -> Result<ParityRow, String> {
    let label = format!("{name} (overflow-checks={})", on_off(checks));
    let stem = format!("{name}_{}", on_off(checks));
    let source = std::fs::read_to_string(probes_dir().join(format!("{name}.rs")))
        .map_err(|e| format!("{label}: {e}"))?;
    let native =
        native_answers(&source, &stem, checks, work).map_err(|e| format!("{label}: {e}"))?;
    let unsupported = match magnetite_answers(&source, &stem, checks, work)
        .map_err(|e| format!("{label}: {e}"))?
    {
        Ok(answers) => {
            for ((x, want), got) in inputs().iter().zip(&native).zip(&answers) {
                if want != got {
                    return Err(format!(
                        "{label}: probe({x}) is {got:?} under Magnetite, {want:?} under LLVM"
                    ));
                }
            }
            None
        }
        Err(why) => Some(why),
    };
    Ok(ParityRow {
        probe: name.to_string(),
        overflow_checks: checks,
        unsupported,
    })
}

/// Every probe under both overflow-check settings.
pub fn measure_parity(work: &Path) -> Result<Vec<ParityRow>, String> {
    measure_probes(work, "")
}

/// The probes whose name contains `filter`, under both overflow-check settings.
pub fn measure_probes(work: &Path, filter: &str) -> Result<Vec<ParityRow>, String> {
    std::fs::create_dir_all(work).map_err(|e| e.to_string())?;
    let jobs: Vec<(String, bool)> = probe_names()
        .into_iter()
        .filter(|n| n.contains(filter))
        .flat_map(|n| [(n.clone(), false), (n, true)])
        .collect();
    if jobs.is_empty() {
        return Err(format!("no probe is named like `{filter}`"));
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(jobs.len());
    let results: Vec<Result<ParityRow, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let jobs = &jobs;
                s.spawn(move || {
                    jobs.iter()
                        .skip(t)
                        .step_by(threads)
                        .map(|(name, checks)| check_probe(name, *checks, work))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let mut rows = results.into_iter().collect::<Result<Vec<_>, _>>()?;
    rows.sort();
    Ok(rows)
}

/// Render rows as the tab-separated table committed in `artifacts/v2_rust_parity.tsv`.
pub fn render_parity(rows: &[ParityRow]) -> String {
    let mut out = String::from("probe\toverflow_checks\tmagnetite\n");
    for r in rows {
        let status = match &r.unsupported {
            None => "ok".to_string(),
            Some(why) => format!("unsupported: {why}"),
        };
        out.push_str(&format!(
            "{}\t{}\t{status}\n",
            r.probe,
            on_off(r.overflow_checks)
        ));
    }
    out
}

/// Probes Magnetite compiles correctly, out of all probes, for one overflow-check setting.
pub fn supported(rows: &[ParityRow], checks: bool) -> (usize, usize) {
    let of = rows.iter().filter(|r| r.overflow_checks == checks);
    (
        of.clone().filter(|r| r.unsupported.is_none()).count(),
        of.count(),
    )
}
