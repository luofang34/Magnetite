//! Benchmark corpus: `#![no_std]` Rust kernels lowered to `MiniIR v2` by
//! `rustc_codegen_magnetite`, plus the inputs each measured function runs on.

use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use magnetite_ir_v2::{decode_module_v2, ModuleV2};

use crate::{repo_root, NIGHTLY_TOOLCHAIN};

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Val(u64),
    /// Byte offset into linear memory (`MiniIR v2` pointers are `u32` offsets).
    Ptr(u32),
}

impl Arg {
    pub fn raw(self) -> u64 {
        match self {
            Arg::Val(v) => v,
            Arg::Ptr(p) => u64::from(p),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub func: &'static str,
    pub args: &'static [Arg],
}

#[derive(Clone, Copy, Debug)]
pub struct KernelFile {
    /// `kernels/<name>.rs`.
    pub name: &'static str,
    /// Linear memory size in bytes, or `0` for a kernel file without loads and stores.
    pub mem_size: u32,
    pub cases: &'static [Case],
}

use Arg::{Ptr, Val};

pub const CORPUS: &[KernelFile] = &[
    KernelFile {
        name: "alu",
        mem_size: 0,
        cases: &[
            Case {
                func: "gcd_sub",
                args: &[Val(1_000_003), Val(17)],
            },
            Case {
                func: "fib_iter",
                args: &[Val(10_000)],
            },
            Case {
                func: "collatz_total",
                args: &[Val(2_000)],
            },
            Case {
                func: "isqrt_total",
                args: &[Val(2_000)],
            },
            Case {
                func: "xorshift64",
                args: &[Val(0x9E37_79B9_7F4A_7C15), Val(5_000)],
            },
            Case {
                func: "xorshift_popcount",
                args: &[Val(0x9E37_79B9_7F4A_7C15), Val(500)],
            },
            Case {
                func: "arx_mix",
                args: &[Val(0xDEAD_BEEF), Val(5_000)],
            },
            Case {
                func: "narrow_mix",
                args: &[Val(0x5A), Val(5_000)],
            },
            Case {
                func: "clamp_walk",
                args: &[Val(5_000)],
            },
        ],
    },
    KernelFile {
        name: "calls",
        mem_size: 0,
        cases: &[
            Case {
                func: "fib_rec",
                args: &[Val(20)],
            },
            Case {
                func: "tak",
                args: &[Val(14), Val(8), Val(2)],
            },
            Case {
                func: "ackermann",
                args: &[Val(2), Val(60)],
            },
            Case {
                func: "call_chain",
                args: &[Val(5_000)],
            },
            Case {
                func: "call_chain_wide",
                args: &[Val(5_000)],
            },
        ],
    },
    KernelFile {
        name: "mem",
        mem_size: 65_536,
        cases: &[
            Case {
                func: "sum_u32",
                args: &[Ptr(0), Val(4_000)],
            },
            Case {
                func: "copy_u8",
                args: &[Ptr(32_768), Ptr(0), Val(8_000)],
            },
            Case {
                func: "reverse_u8",
                args: &[Ptr(0), Val(8_001)],
            },
            Case {
                func: "bubble_sort_u32",
                args: &[Ptr(0), Val(200)],
            },
            Case {
                func: "insertion_sort_i16",
                args: &[Ptr(0), Val(300)],
            },
            Case {
                func: "sieve",
                args: &[Ptr(0), Val(20_000)],
            },
            Case {
                func: "sort_then_search",
                args: &[Ptr(1_024), Val(150)],
            },
            Case {
                func: "crc32_bitwise",
                args: &[Ptr(0), Val(2_000)],
            },
            Case {
                func: "prefix_sum_u64",
                args: &[Ptr(0), Val(2_000)],
            },
            Case {
                func: "histogram_u8",
                args: &[Ptr(0), Val(8_000), Ptr(16_384)],
            },
            Case {
                func: "sum_signed_i8",
                args: &[Ptr(0), Val(8_000)],
            },
        ],
    },
    KernelFile {
        name: "muldiv",
        mem_size: 65_536,
        cases: &[
            Case {
                func: "lcg",
                args: &[Val(12_345), Val(2_000)],
            },
            Case {
                func: "fnv1a",
                args: &[Ptr(0), Val(2_000)],
            },
            Case {
                func: "gcd_mod",
                args: &[Val(1_000_000_007), Val(998_244_353)],
            },
            Case {
                func: "digit_sum",
                args: &[Val(4_294_967_295)],
            },
            Case {
                func: "dot_u32",
                args: &[Ptr(0), Ptr(8_192), Val(1_000)],
            },
            Case {
                func: "horner_i32",
                args: &[Val(3), Val(2_000)],
            },
        ],
    },
];

/// Deterministic initial contents of a kernel's linear memory.
pub fn init_mem(size: u32) -> Vec<u8> {
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    (0..size)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

fn backend_dylib() -> &'static Path {
    static BUILT: OnceLock<std::path::PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let crate_dir = repo_root().join("crates/rustc_codegen_magnetite");
        let out = Command::new("cargo")
            .args([
                &format!("+{NIGHTLY_TOOLCHAIN}"),
                "build",
                "--release",
                "--manifest-path",
            ])
            .arg(crate_dir.join("Cargo.toml"))
            // The backend pins its own toolchain and must not inherit this build's flags.
            .env_remove("RUSTFLAGS")
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .env_remove("RUSTC")
            .env_remove("RUSTUP_TOOLCHAIN")
            .output()
            .expect("failed to invoke cargo for rustc_codegen_magnetite");
        assert!(
            out.status.success(),
            "failed to build rustc_codegen_magnetite:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let dylib = crate_dir.join(format!("target/release/librustc_codegen_magnetite.{ext}"));
        assert!(
            dylib.is_file(),
            "backend dylib missing at {}",
            dylib.display()
        );
        dylib
    })
}

/// Lower one Rust source file to `MiniIR v2` with `rustc_codegen_magnetite`, or return the
/// compiler's diagnostics.
pub fn lower_source(
    src: &Path,
    mem_size: u32,
    overflow_checks: bool,
    work_dir: &Path,
) -> Result<ModuleV2, String> {
    let stem = src.file_stem().unwrap().to_string_lossy();
    let ir_path = work_dir.join(format!("{stem}.mni2"));
    let _ = std::fs::remove_file(&ir_path);
    let mut cmd = Command::new("rustc");
    cmd.env_remove("RUSTFLAGS")
        .env_remove("RUSTC")
        .env_remove("RUSTUP_TOOLCHAIN")
        .env("MAGNETITE_DUMP_IR", &ir_path)
        .args([
            &format!("+{NIGHTLY_TOOLCHAIN}"),
            "--target=riscv32i-unknown-none-elf",
            "-Z",
            &format!("codegen-backend={}", backend_dylib().display()),
            "--crate-type=lib",
            "--edition=2021",
            "-C",
            "opt-level=3",
            "-C",
            &format!(
                "overflow-checks={}",
                if overflow_checks { "on" } else { "off" }
            ),
            "-C",
            "panic=abort",
            "-o",
        ])
        .arg(work_dir.join(format!("{stem}.o")))
        .arg(src);
    if mem_size > 0 {
        cmd.env("MAGNETITE_MEM_SIZE", mem_size.to_string());
    } else {
        cmd.env_remove("MAGNETITE_MEM_SIZE");
    }
    let out = cmd.output().expect("failed to invoke rustc");
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let bytes = std::fs::read(&ir_path).expect("missing MAGNETITE_DUMP_IR output");
    Ok(decode_module_v2(&bytes).expect("dumped .mni2 must decode"))
}

/// Lower `kernels/<file.name>.rs` to `MiniIR v2` with `rustc_codegen_magnetite`.
pub fn lower_kernel(file: &KernelFile, work_dir: &Path) -> ModuleV2 {
    let src = repo_root().join(format!("crates/magnetite-bench/kernels/{}.rs", file.name));
    let module = lower_source(&src, file.mem_size, false, work_dir).unwrap_or_else(|e| {
        panic!(
            "rustc_codegen_magnetite failed on kernel {}:\n{e}",
            file.name
        )
    });
    assert_eq!(
        module.mem_size, file.mem_size,
        "kernel {} memory size",
        file.name
    );
    module
}

/// Index of the function named `name` in `m`.
pub fn func_index(m: &ModuleV2, name: &str) -> usize {
    m.functions
        .iter()
        .position(|f| f.name == name.as_bytes())
        .unwrap_or_else(|| panic!("kernel function {name} not found in lowered module"))
}
