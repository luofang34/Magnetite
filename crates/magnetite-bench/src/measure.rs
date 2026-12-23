//! Build every backend's image of a kernel module, run every case on each, and check all of
//! them against the reference interpreter.

use std::path::Path;
use std::time::{Duration, Instant};

use magnetite_ir_v2::{IntTy, ModuleV2};
use magnetite_v2_opt::{
    codegen_aarch64_v2, codegen_rv32i_v2, optimize_v2_module_with_cert, AArch64CodegenOpts,
    CodegenOpts,
};
use magnetite_v2_validator::{validate_v2_aarch64_pipeline, validate_v2_pipeline};

use crate::interp::interp;
use crate::kernels::{func_index, init_mem, lower_kernel, KernelFile};
use crate::link::Image;
use crate::{clif, exec, llvm, Target};

/// Fuel bound for the reference interpreter on any benchmark case.
const MAX_FUEL: u64 = 50_000_000;

/// Wall-clock cost of producing one image, split where the backend exposes it.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompileTime {
    /// Untrusted optimizer and code generator (for Cranelift: function compilation only;
    /// for LLVM: the `opt` and `llc` processes including start-up).
    pub codegen: Duration,
    /// Lean-verified Gate 1 + Gate 2 translation validation (Magnetite only).
    pub validation: Duration,
}

pub struct Built {
    pub backend: &'static str,
    pub image: Image,
    pub time: CompileTime,
}

/// Magnetite's own image of `m`: optimizer, code generator and both verified gates.
pub fn magnetite(m: &ModuleV2, target: Target) -> Result<Built, String> {
    let start = Instant::now();
    let (opt, cert) = optimize_v2_module_with_cert(m);
    let (image, validation) = match target {
        Target::AArch64 => {
            let (plan, code) = codegen_aarch64_v2(&opt, AArch64CodegenOpts::default())?;
            let codegen_done = Instant::now();
            if !validate_v2_aarch64_pipeline(m, &opt, &cert, &plan, &code) {
                return Err("AArch64 translation validation rejected the output".into());
            }
            let entries: Vec<u64> = plan
                .funcs
                .iter()
                .map(|f| u64::from(f.entry_idx) * 4)
                .collect();
            (Image::from_text(target, &code, &entries), codegen_done)
        }
        Target::Rv32i => {
            let (plan, code) = codegen_rv32i_v2(&opt, CodegenOpts::default())?;
            let codegen_done = Instant::now();
            if !validate_v2_pipeline(m, &opt, &cert, &plan, &code) {
                return Err("RV32I translation validation rejected the output".into());
            }
            let entries: Vec<u64> = plan
                .funcs
                .iter()
                .map(|f| u64::from(f.entry_idx) * 4)
                .collect();
            (Image::from_text(target, &code, &entries), codegen_done)
        }
    };
    Ok(Built {
        backend: "magnetite",
        image,
        time: CompileTime {
            codegen: validation - start,
            validation: validation.elapsed(),
        },
    })
}

fn cranelift(
    m: &ModuleV2,
    level: &str,
    backend: &'static str,
    work_dir: &Path,
) -> Result<Built, String> {
    let (object, codegen) = clif::compile_aarch64(m, level)?;
    let obj_path = work_dir.join(format!("{backend}.o"));
    std::fs::write(&obj_path, object).map_err(|e| e.to_string())?;
    let image = Image::link(Target::AArch64, &obj_path, work_dir, m.functions.len())?;
    Ok(Built {
        backend,
        image,
        time: CompileTime {
            codegen,
            validation: Duration::ZERO,
        },
    })
}

fn llvm_backend(
    m: &ModuleV2,
    target: Target,
    level: &str,
    backend: &'static str,
    work_dir: &Path,
) -> Result<Built, String> {
    let obj_path = work_dir.join(format!("{backend}.{}.o", target.name()));
    let codegen = llvm::compile(m, target, level, work_dir, &obj_path)?;
    let image = Image::link(target, &obj_path, work_dir, m.functions.len())?;
    Ok(Built {
        backend,
        image,
        time: CompileTime {
            codegen,
            validation: Duration::ZERO,
        },
    })
}

/// Every backend available for `target`, Magnetite first.
pub fn build_all(m: &ModuleV2, target: Target, work_dir: &Path) -> Result<Vec<Built>, String> {
    let mut out = vec![magnetite(m, target)?];
    if target == Target::AArch64 {
        out.push(cranelift(m, "none", "cranelift-none", work_dir)?);
        out.push(cranelift(m, "speed", "cranelift-speed", work_dir)?);
    }
    out.push(llvm_backend(m, target, "O0", "llvm-O0", work_dir)?);
    out.push(llvm_backend(m, target, "O2", "llvm-O2", work_dir)?);
    Ok(out)
}

/// One deterministic measurement.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Row {
    /// `size` (bytes of `.text` for the whole kernel file) or `insns` (executed instructions).
    pub metric: &'static str,
    /// `<kernel file>` for `size`, `<kernel file>::<function>` for `insns`.
    pub subject: String,
    pub target: &'static str,
    pub backend: &'static str,
    pub value: u64,
}

#[derive(Clone, Debug)]
pub struct TimeRow {
    pub subject: String,
    pub target: &'static str,
    pub backend: &'static str,
    pub time: CompileTime,
}

fn arg_types(m: &ModuleV2, func: usize) -> Vec<IntTy> {
    let f = &m.functions[func];
    f.blocks[0]
        .params
        .iter()
        .map(|&p| f.value_types[p as usize])
        .collect()
}

/// Measure one kernel file on every target and backend. Any backend whose result or final
/// memory differs from the reference interpreter is an error.
pub fn measure_kernel(
    file: &KernelFile,
    work_dir: &Path,
) -> Result<(Vec<Row>, Vec<TimeRow>), String> {
    std::fs::create_dir_all(work_dir).map_err(|e| e.to_string())?;
    let m = lower_kernel(file, work_dir);
    let mem = init_mem(file.mem_size);
    let mut rows = Vec::new();
    let mut times = Vec::new();

    for target in [Target::AArch64, Target::Rv32i] {
        let builds = build_all(&m, target, work_dir)
            .map_err(|e| format!("{} on {}: {e}", file.name, target.name()))?;
        for built in &builds {
            rows.push(Row {
                metric: "size",
                subject: file.name.to_string(),
                target: target.name(),
                backend: built.backend,
                value: built.image.text_bytes,
            });
            times.push(TimeRow {
                subject: file.name.to_string(),
                target: target.name(),
                backend: built.backend,
                time: built.time,
            });
        }
        for case in file.cases {
            let func = func_index(&m, case.func);
            let args: Vec<u64> = case.args.iter().map(|a| a.raw()).collect();
            let tys = arg_types(&m, func);
            let ret_ty = m.functions[func].ret_ty;
            let expected = interp(&m, func, &args, &mem, MAX_FUEL)
                .map_err(|e| format!("{}::{}: reference failed: {e:?}", file.name, case.func))?;
            for built in &builds {
                let label = format!(
                    "{}::{} on {} via {}",
                    file.name,
                    case.func,
                    target.name(),
                    built.backend
                );
                let got = exec::run(&built.image, func, &tys, ret_ty, &args, &mem)
                    .map_err(|e| format!("{label}: {e}"))?;
                if got.value != expected.value {
                    return Err(format!(
                        "{label}: returned 0x{:x}, reference 0x{:x}",
                        got.value, expected.value
                    ));
                }
                if got.mem != expected.mem {
                    return Err(format!(
                        "{label}: final linear memory differs from reference"
                    ));
                }
                rows.push(Row {
                    metric: "insns",
                    subject: format!("{}::{}", file.name, case.func),
                    target: target.name(),
                    backend: built.backend,
                    value: got.insns,
                });
            }
        }
    }
    Ok((rows, times))
}

/// Render rows as the tab-separated table committed in `artifacts/v2_bench_gap.tsv`.
pub fn render_rows(rows: &[Row]) -> String {
    let mut sorted = rows.to_vec();
    sorted.sort();
    let mut out = String::from("metric\tsubject\ttarget\tbackend\tvalue\n");
    for r in &sorted {
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            r.metric, r.subject, r.target, r.backend, r.value
        ));
    }
    out
}

/// Geometric mean over all subjects of `magnetite / other` for one metric and target.
pub fn geomean_ratio(rows: &[Row], metric: &str, target: &str, other: &str) -> Option<f64> {
    let mut log_sum = 0.0f64;
    let mut n = 0u32;
    for r in rows
        .iter()
        .filter(|r| r.metric == metric && r.target == target && r.backend == "magnetite")
    {
        if let Some(o) = rows.iter().find(|o| {
            o.metric == metric && o.target == target && o.backend == other && o.subject == r.subject
        }) {
            log_sum += (r.value as f64 / o.value as f64).ln();
            n += 1;
        }
    }
    (n > 0).then(|| (log_sum / f64::from(n)).exp())
}
