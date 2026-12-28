//! The gate that keeps `artifacts/v2_rust_e2e.tsv` equal to a fresh measurement of what the
//! probe corpus costs under Magnetite and under rustc's LLVM backend on RV32I.

use std::path::PathBuf;

use magnetite_bench::e2e::measure_e2e;
use magnetite_bench::measure::render_rows;
use magnetite_bench::repo_root;

/// Fails on any probe whose RV32I build by rustc's LLVM backend returns something else than
/// Magnetite's, and when a size or an executed-instruction count moves without re-blessing
/// the table, so every change to MIR lowering or code generation shows up as a reviewed diff.
#[test]
fn committed_e2e_table_is_current() {
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("e2e");
    let _ = std::fs::remove_dir_all(&work);
    let fresh = render_rows(&measure_e2e(&work, "").unwrap_or_else(|e| panic!("{e}")));
    let path = repo_root().join("artifacts/v2_rust_e2e.tsv");
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    if fresh != committed {
        let mut msg = String::from("artifacts/v2_rust_e2e.tsv is stale:\n");
        for line in fresh
            .lines()
            .filter(|l| !committed.lines().any(|c| c == *l))
        {
            msg.push_str(&format!("  now: {line}\n"));
        }
        for line in committed
            .lines()
            .filter(|l| !fresh.lines().any(|f| f == *l))
        {
            msg.push_str(&format!("  was: {line}\n"));
        }
        msg.push_str("re-bless inside crates/magnetite-bench with: cargo run --release -- --bless");
        panic!("{msg}");
    }
}
