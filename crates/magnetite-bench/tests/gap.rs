//! Checks on the gap harness itself, and the gate that keeps `artifacts/v2_bench_gap.tsv`
//! equal to a fresh measurement.

use std::path::PathBuf;

use magnetite_bench::exec::{run_counting, Counter};
use magnetite_bench::interp::{interp, InterpError};
use magnetite_bench::kernels::{func_index, init_mem, lower_kernel, CORPUS};
use magnetite_bench::measure::{build_all, measure_kernel, render_rows};
use magnetite_bench::{repo_root, Target};
use magnetite_ir_v2::{eval_v2_module, EvalErrorV2, IntTy, ModuleV2};

/// Short inputs for every measured kernel: `(kernel file, function, raw arguments)`.
const SMALL: &[(&str, &str, &[u64])] = &[
    ("alu", "gcd_sub", &[48, 18]),
    ("alu", "fib_iter", &[30]),
    ("alu", "collatz_total", &[20]),
    ("alu", "isqrt_total", &[30]),
    ("alu", "xorshift64", &[0x9E37_79B9_7F4A_7C15, 20]),
    ("alu", "xorshift_popcount", &[0x9E37_79B9_7F4A_7C15, 5]),
    ("alu", "arx_mix", &[0xDEAD_BEEF, 20]),
    ("alu", "narrow_mix", &[0x5A, 20]),
    ("alu", "clamp_walk", &[30]),
    ("calls", "fib_rec", &[10]),
    ("calls", "tak", &[6, 3, 1]),
    ("calls", "ackermann", &[2, 3]),
    ("calls", "call_chain", &[20]),
    ("calls", "call_chain_wide", &[20]),
    ("mem", "sum_u32", &[0, 50]),
    ("mem", "copy_u8", &[32_768, 0, 50]),
    ("mem", "reverse_u8", &[0, 51]),
    ("mem", "bubble_sort_u32", &[0, 12]),
    ("mem", "insertion_sort_i16", &[0, 15]),
    ("mem", "sieve", &[0, 200]),
    ("mem", "sort_then_search", &[1_024, 10]),
    ("mem", "crc32_bitwise", &[0, 20]),
    ("mem", "prefix_sum_u64", &[0, 30]),
    ("mem", "histogram_u8", &[0, 100, 16_384]),
    ("mem", "sum_signed_i8", &[0, 100]),
    ("muldiv", "lcg", &[12_345, 10]),
    ("muldiv", "fnv1a", &[0, 20]),
    ("muldiv", "gcd_mod", &[1_071, 462]),
    ("muldiv", "digit_sum", &[98_765]),
    ("muldiv", "dot_u32", &[0, 8_192, 10]),
    ("muldiv", "horner_i32", &[3, 10]),
];

/// Inputs on which the reference evaluator reports an error.
const FAULTING: &[(&str, &str, &[u64])] = &[
    ("mem", "sum_u32", &[65_532, 4]),
    ("mem", "sum_u32", &[2, 1]),
    ("mem", "copy_u8", &[65_530, 0, 50]),
];

const FUEL: u32 = 1_000_000;

fn work_dir(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn arg_types(m: &ModuleV2, func: usize) -> Vec<IntTy> {
    let f = &m.functions[func];
    f.blocks[0]
        .params
        .iter()
        .map(|&p| f.value_types[p as usize])
        .collect()
}

/// `eval_v2_module` recurses once per executed block: give it a deep native stack.
fn on_deep_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn interp_agrees_with_reference_evaluator() {
    let dir = work_dir("interp");
    on_deep_stack(move || {
        for file in CORPUS {
            let m = lower_kernel(file, &dir);
            let mem = init_mem(file.mem_size);
            for &(_, func, args) in SMALL.iter().filter(|c| c.0 == file.name) {
                let fi = func_index(&m, func);
                let want = eval_v2_module(&m, fi as u32, args, &mem, FUEL)
                    .unwrap_or_else(|e| panic!("{func}: reference evaluator failed: {e:?}"));
                let got = interp(&m, fi, args, &mem, u64::from(FUEL))
                    .unwrap_or_else(|e| panic!("{func}: interp failed: {e:?}"));
                assert_eq!(got.value, want.value, "{func}: value");
                assert_eq!(got.mem, want.mem, "{func}: final memory");

                // `fuel_used` is exactly the fuel the reference evaluator needs.
                let exact = u32::try_from(got.fuel_used).unwrap();
                assert!(
                    eval_v2_module(&m, fi as u32, args, &mem, exact).is_ok(),
                    "{func}: reference evaluator needs more than fuel_used"
                );
                assert_eq!(
                    eval_v2_module(&m, fi as u32, args, &mem, exact - 1),
                    Err(EvalErrorV2::OutOfFuel),
                    "{func}: reference evaluator succeeds below fuel_used"
                );
                assert_eq!(
                    interp(&m, fi, args, &mem, got.fuel_used - 1),
                    Err(InterpError::StepLimit),
                    "{func}: interp step limit"
                );
            }
            for &(_, func, args) in FAULTING.iter().filter(|c| c.0 == file.name) {
                let fi = func_index(&m, func);
                let want = eval_v2_module(&m, fi as u32, args, &mem, FUEL);
                let got = interp(&m, fi, args, &mem, u64::from(FUEL));
                match (want, got) {
                    (
                        Err(EvalErrorV2::MemoryOutOfBounds | EvalErrorV2::MemoryMisaligned),
                        Err(InterpError::MemoryFault),
                    ) => {}
                    (want, got) => panic!("{func}{args:?}: reference {want:?}, interp {got:?}"),
                }
            }
        }
    });
}

/// Every backend returns the reference result on the short inputs, and the block-size
/// instruction count used for all measurements equals a per-instruction count.
#[test]
fn backends_agree_and_block_count_is_exact() {
    let dir = work_dir("counts");
    for file in CORPUS {
        let kdir = dir.join(file.name);
        std::fs::create_dir_all(&kdir).unwrap();
        let m = lower_kernel(file, &kdir);
        let mem = init_mem(file.mem_size);
        for target in [Target::AArch64, Target::Rv32i] {
            let builds = build_all(&m, target, &kdir).unwrap();
            for &(_, func, args) in SMALL.iter().filter(|c| c.0 == file.name) {
                let fi = func_index(&m, func);
                let tys = arg_types(&m, fi);
                let ret_ty = m.functions[fi].ret_ty;
                let want = interp(&m, fi, args, &mem, u64::from(FUEL)).unwrap();
                for built in &builds {
                    let label = format!("{func} on {} via {}", target.name(), built.backend);
                    let run = |counter| {
                        run_counting(&built.image, fi, &tys, ret_ty, args, &mem, counter)
                            .unwrap_or_else(|e| panic!("{label}: {e}"))
                    };
                    let by_block = run(Counter::Blocks);
                    let by_insn = run(Counter::Instructions);
                    assert_eq!(by_block.value, want.value, "{label}: value");
                    assert_eq!(by_block.mem, want.mem, "{label}: final memory");
                    assert_eq!(by_block, by_insn, "{label}: instruction count");
                    assert!(by_block.insns > 0, "{label}: nothing executed");
                }
            }
        }
    }
}

/// `artifacts/v2_bench_gap.tsv` is exactly what the harness measures today. A code generator
/// change that moves any number must re-bless the table, so the gap is reviewed in the diff.
#[test]
fn committed_gap_table_is_current() {
    let dir = work_dir("table");
    let mut rows = Vec::new();
    for file in CORPUS {
        let (r, _) = measure_kernel(file, &dir.join(file.name)).unwrap();
        rows.extend(r);
    }
    let fresh = render_rows(&rows);
    let path = repo_root().join("artifacts/v2_bench_gap.tsv");
    let committed = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    if fresh != committed {
        let old: std::collections::BTreeSet<&str> = committed.lines().collect();
        let new: std::collections::BTreeSet<&str> = fresh.lines().collect();
        let mut msg = String::from("artifacts/v2_bench_gap.tsv is stale:\n");
        for l in old.difference(&new) {
            msg.push_str(&format!("  - {l}\n"));
        }
        for l in new.difference(&old) {
            msg.push_str(&format!("  + {l}\n"));
        }
        msg.push_str(
            "re-bless with: cargo run --release --manifest-path crates/magnetite-bench/Cargo.toml -- --bless",
        );
        panic!("{msg}");
    }
}
