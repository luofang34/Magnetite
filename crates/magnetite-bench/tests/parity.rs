//! The gate that keeps `artifacts/v2_rust_parity.tsv` equal to a fresh comparison of
//! `rustc_codegen_magnetite` against rustc's LLVM backend on the probe corpus.

use std::path::PathBuf;

use magnetite_bench::parity::{measure_parity, render_parity};
use magnetite_bench::repo_root;

/// Fails on any probe where Magnetite's answer differs from LLVM's, and when the set of
/// supported probes or a refusal reason changes without re-blessing the table, so every
/// change to MIR lowering shows up as a reviewed diff.
#[test]
fn committed_parity_table_is_current() {
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parity");
    let _ = std::fs::remove_dir_all(&work);
    let fresh = render_parity(&measure_parity(&work).unwrap_or_else(|e| panic!("{e}")));
    let path = repo_root().join("artifacts/v2_rust_parity.tsv");
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    if fresh != committed {
        let mut msg = String::from("artifacts/v2_rust_parity.tsv is stale:\n");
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
