//! Same-IR comparison of Magnetite's verified `MiniIR v2` backends against Cranelift and LLVM.
//!
//! Every backend receives the identical `ModuleV2`, and every produced image is executed on
//! Unicorn with the same inputs: results and final linear memory must equal
//! `eval_v2_module`, and executed instructions are counted. `parity` compares the MIR bridge
//! itself with rustc's LLVM backend, feature by feature. Nothing here is trusted or verified;
//! it measures the untrusted optimizer and code generators in `magnetite-v2-opt` and the
//! untrusted lowering in `rustc_codegen_magnetite`.

pub mod clif;
pub mod e2e;
pub mod exec;
pub mod interp;
pub mod kernels;
pub mod link;
pub mod llvm;
pub mod measure;
pub mod parity;

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// Nightly toolchain pinned in `rust-toolchain.toml` and `scripts/setup-tools.sh`; its
/// `llvm-tools` component supplies `opt`, `llc`, and `rust-lld`.
pub const NIGHTLY_TOOLCHAIN: &str = "nightly-2026-11-25";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Target {
    AArch64,
    Rv32i,
}

impl Target {
    pub fn name(self) -> &'static str {
        match self {
            Target::AArch64 => "aarch64",
            Target::Rv32i => "rv32i",
        }
    }

    pub fn llvm_triple(self) -> &'static str {
        match self {
            Target::AArch64 => "aarch64-unknown-none",
            Target::Rv32i => "riscv32-unknown-none-elf",
        }
    }

    /// Restrict LLVM to the instruction set Magnetite itself targets.
    pub fn llvm_features(self) -> &'static str {
        match self {
            Target::AArch64 => "",
            Target::Rv32i => "-m,-a,-f,-d,-c",
        }
    }
}

/// Link-time symbol of `functions[index]` in every non-Magnetite backend.
pub fn func_symbol(index: usize) -> String {
    format!("mg_f{index}")
}

pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Path of an LLVM tool inside the pinned nightly toolchain's `llvm-tools` component.
pub fn llvm_tool(name: &str) -> PathBuf {
    static BIN_DIR: OnceLock<PathBuf> = OnceLock::new();
    let dir = BIN_DIR.get_or_init(|| {
        let out = Command::new("rustc")
            .args([&format!("+{NIGHTLY_TOOLCHAIN}"), "--print", "target-libdir"])
            .output()
            .expect("failed to invoke rustc --print target-libdir");
        assert!(
            out.status.success(),
            "rustc +{NIGHTLY_TOOLCHAIN} is unavailable; run ./scripts/setup-tools.sh"
        );
        let libdir = PathBuf::from(String::from_utf8(out.stdout).unwrap().trim());
        libdir.parent().unwrap().join("bin")
    });
    let path = dir.join(name);
    assert!(
        path.is_file(),
        "{} not found; the llvm-tools component of {NIGHTLY_TOOLCHAIN} is required",
        path.display()
    );
    path
}
