//! `rustc_codegen_magnetite`: minimal `rustc -Z codegen-backend=...` MIR bridge.
//!
//! Compiles a `#![no_std]` pure Rust subset straight from `rustc_middle::mir` through:
//!   1. `mir_lower::lower_crate_to_miniir_v2` (MIR -> backend-independent `MiniIR v2` SSA/CFG),
//!   2. Untrusted `magnetite-v2-opt` IR optimizer + RV32I register allocator + peephole codegen,
//!   3. **Lean-verified Gate 1 (`magnetite_v2_validator::validate_ir_opt`)**,
//!   4. **Lean-verified Gate 2 (`magnetite_v2_validator::validate_rv32i_v2` + `validate_v2_pipeline`)**,
//!   5. Direct RV32I `.text` binary emission, linkable `ET_REL` ELF32 object wrapper, and JSON manifest.
//!
//! Compilation is aborted via `sess.dcx().fatal(...)` if either Lean-verified translation validator
//! rejects the lowered/optimized output. No unverified post-processing touches the emitted bytes.

#![feature(rustc_private)]

extern crate rustc_abi;
extern crate rustc_driver;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_hir;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_target;

mod arith_helpers;
mod const_arith;
mod elf;
mod mir_lower;

use std::any::Any;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use magnetite_ir_v2::IntTy;
use magnetite_v2_opt::{compile_v2_verified, CompileV2Error};
use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo, TargetConfig};
use rustc_data_structures::unord::UnordSet;
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OutFileName, OutputFilenames};
use rustc_session::output::OutputType;
use rustc_session::{EarlySession, IncrCompSession, Session};
use rustc_span::{sym, Symbol};
use rustc_target::spec::{Arch, Os};

use crate::elf::{sha256_hex, wrap_rv32i_multi_func_elf32, ElfFuncSymbol};
use crate::mir_lower::lower_crate_to_miniir_v2;

#[derive(Clone, Debug)]
struct ManifestFuncEntry {
    name: String,
    index: usize,
    entry_idx: u32,
    entry_byte_offset: u32,
    frame_bytes: u32,
    param_types: Vec<String>,
    ret_ty: String,
}

#[derive(Clone, Debug)]
struct ManifestStats {
    orig_ir_instrs: usize,
    opt_ir_instrs: usize,
    rv32i_instrs: usize,
    rv32i_bytes: usize,
}

#[derive(Clone, Debug)]
struct VerifiedCrateManifest {
    backend: String,
    mini_ir_version: u32,
    crate_name: String,
    mem_size: u32,
    gate1_ir_opt_verified: bool,
    gate2_rv32i_binary_verified: bool,
    code_sha256: String,
    elf_sha256: String,
    stats: ManifestStats,
    functions: Vec<ManifestFuncEntry>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_manifest_json(m: &VerifiedCrateManifest) -> String {
    let mut s = String::new();
    s.push_str("{\n");
    let _ = writeln!(s, "  \"backend\": {},", json_escape(&m.backend));
    let _ = writeln!(s, "  \"mini_ir_version\": {},", m.mini_ir_version);
    let _ = writeln!(s, "  \"crate_name\": {},", json_escape(&m.crate_name));
    let _ = writeln!(s, "  \"mem_size\": {},", m.mem_size);
    let _ = writeln!(s, "  \"gate1_ir_opt_verified\": {},", m.gate1_ir_opt_verified);
    let _ = writeln!(
        s,
        "  \"gate2_rv32i_binary_verified\": {},",
        m.gate2_rv32i_binary_verified
    );
    let _ = writeln!(s, "  \"code_sha256\": {},", json_escape(&m.code_sha256));
    let _ = writeln!(s, "  \"elf_sha256\": {},", json_escape(&m.elf_sha256));
    s.push_str("  \"stats\": {\n");
    let _ = writeln!(s, "    \"orig_ir_instrs\": {},", m.stats.orig_ir_instrs);
    let _ = writeln!(s, "    \"opt_ir_instrs\": {},", m.stats.opt_ir_instrs);
    let _ = writeln!(s, "    \"rv32i_instrs\": {},", m.stats.rv32i_instrs);
    let _ = writeln!(s, "    \"rv32i_bytes\": {}", m.stats.rv32i_bytes);
    s.push_str("  },\n");
    if m.functions.is_empty() {
        s.push_str("  \"functions\": []\n");
    } else {
        s.push_str("  \"functions\": [\n");
        for (fi, f) in m.functions.iter().enumerate() {
            s.push_str("    {\n");
            let _ = writeln!(s, "      \"name\": {},", json_escape(&f.name));
            let _ = writeln!(s, "      \"index\": {},", f.index);
            let _ = writeln!(s, "      \"entry_idx\": {},", f.entry_idx);
            let _ = writeln!(s, "      \"entry_byte_offset\": {},", f.entry_byte_offset);
            let _ = writeln!(s, "      \"frame_bytes\": {},", f.frame_bytes);
            if f.param_types.is_empty() {
                s.push_str("      \"param_types\": [],\n");
            } else {
                s.push_str("      \"param_types\": [\n");
                for (pi, pt) in f.param_types.iter().enumerate() {
                    let comma = if pi + 1 < f.param_types.len() { "," } else { "" };
                    let _ = writeln!(s, "        {}{comma}", json_escape(pt));
                }
                s.push_str("      ],\n");
            }
            let _ = writeln!(s, "      \"ret_ty\": {}", json_escape(&f.ret_ty));
            let fcomma = if fi + 1 < m.functions.len() { "," } else { "" };
            let _ = writeln!(s, "    }}{fcomma}");
        }
        s.push_str("  ]\n");
    }
    s.push_str("}\n");
    s
}

struct MagnetiteOngoingCodegen {
    crate_name: String,
    code_bytes: Vec<u8>,
    elf_bytes: Vec<u8>,
    manifest_json: String,
}

fn int_ty_name(ty: IntTy) -> &'static str {
    match ty {
        IntTy::U8 => "u8",
        IntTy::I8 => "i8",
        IntTy::U16 => "u16",
        IntTy::I16 => "i16",
        IntTy::U32 => "u32",
        IntTy::I32 => "i32",
        IntTy::U64 => "u64",
        IntTy::I64 => "i64",
    }
}

pub struct MagnetiteCodegenBackend;

impl CodegenBackend for MagnetiteCodegenBackend {
    fn name(&self) -> &'static str {
        "magnetite"
    }

    fn target_config(&self, sess: &EarlySession) -> TargetConfig {
        let target_features = match sess.target.arch {
            Arch::X86_64 if sess.target.os != Os::None => {
                vec![sym::fxsr, sym::sse, sym::sse2, Symbol::intern("x87")]
            }
            Arch::AArch64 => match &sess.target.os {
                Os::None => vec![],
                Os::MacOs => vec![
                    sym::neon,
                    Symbol::intern("fp-armv8"),
                    sym::aes,
                    sym::sha2,
                    sym::sha3,
                ],
                _ => vec![sym::neon, Symbol::intern("fp-armv8")],
            },
            Arch::RiscV32 => vec![Symbol::intern("forced-atomics")],
            _ => vec![],
        };
        TargetConfig {
            internal_target_features: UnordSet::from_iter(target_features),
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            has_reliable_f16b: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        }
    }

    fn target_cpu(&self, _sess: &Session) -> String {
        "generic-rv32".to_string()
    }

    fn codegen_crate<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Box<dyn Any> {
        let crate_name = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str().to_string();

        let lowered = match lower_crate_to_miniir_v2(tcx) {
            Ok(l) => l,
            Err(err) => {
                tcx.dcx().fatal(format!(
                    "rustc_codegen_magnetite: failed to lower crate `{crate_name}` MIR to MiniIR v2: {err}"
                ));
            }
        };

        // Optional external-frontend interchange dump (`MAGNETITE_DUMP_IR=<path.mni2>`):
        // writes the verified binary wire encoding (`magnetite_ir_v2::encode_module_v2`) so the
        // lowered module can be fed directly into `magnetite-cli compile-rv32i-v2 --in-ir`.
        if let Ok(dump_path) = std::env::var("MAGNETITE_DUMP_IR") {
            if !dump_path.is_empty() {
                let p = PathBuf::from(&dump_path);
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        if let Err(e) = fs::create_dir_all(parent) {
                            tcx.dcx().fatal(format!(
                                "rustc_codegen_magnetite: failed to create MAGNETITE_DUMP_IR parent `{}`: {e}",
                                parent.display()
                            ));
                        }
                    }
                }
                let encoded = magnetite_ir_v2::encode_module_v2(&lowered.module);
                if let Err(e) = fs::write(&p, &encoded) {
                    tcx.dcx().fatal(format!(
                        "rustc_codegen_magnetite: failed to write MAGNETITE_DUMP_IR `{}`: {e}",
                        p.display()
                    ));
                }
            }
        }

        // Run untrusted optimizer + regalloc + RV32I codegen, strictly gated by BOTH Lean-verified
        // Rust translation validators (Gate 1: validate_ir_opt, Gate 2: validate_rv32i_v2 +
        // validate_v2_pipeline).
        let verified = match compile_v2_verified(&lowered.module) {
            Ok(art) => art,
            Err(CompileV2Error::InvalidInputModule) => {
                tcx.dcx().fatal(format!(
                    "rustc_codegen_magnetite: lowered MiniIR v2 for `{crate_name}` failed validate_v2_module"
                ));
            }
            Err(CompileV2Error::Gate1IrOptRejected) => {
                tcx.dcx().fatal(format!(
                    "rustc_codegen_magnetite: VERIFIED GATE 1 (validate_ir_opt) rejected optimization of `{crate_name}`"
                ));
            }
            Err(CompileV2Error::CodegenFailed(msg)) => {
                tcx.dcx().fatal(format!(
                    "rustc_codegen_magnetite: RV32I codegen failed for `{crate_name}`: {msg}"
                ));
            }
            Err(CompileV2Error::Gate2Rv32iBytesRejected) => {
                tcx.dcx().fatal(format!(
                    "rustc_codegen_magnetite: VERIFIED GATE 2 (validate_rv32i_v2) rejected emitted RV32I bytes for `{crate_name}`"
                ));
            }
            Err(CompileV2Error::BranchTraceExtractionFailed) => {
                tcx.dcx().fatal(format!(
                    "rustc_codegen_magnetite: VERIFIED branch traceability extraction failed for `{crate_name}`"
                ));
            }
        };

        let mut elf_syms = Vec::with_capacity(lowered.func_names.len());
        let mut manifest_funcs = Vec::with_capacity(lowered.func_names.len());
        for i in 0..lowered.func_names.len() {
            let fplan = &verified.plan.funcs[i];
            let entry_byte_offset = fplan.entry_idx * 4;
            let end_instr = fplan
                .blocks
                .iter()
                .map(|b| b.end_idx)
                .max()
                .unwrap_or(fplan.entry_idx);
            let byte_size = end_instr.saturating_sub(fplan.entry_idx) * 4;
            elf_syms.push(ElfFuncSymbol {
                name: lowered.func_names[i].clone(),
                byte_offset: entry_byte_offset,
                byte_size,
            });
            manifest_funcs.push(ManifestFuncEntry {
                name: lowered.func_names[i].clone(),
                index: i,
                entry_idx: fplan.entry_idx,
                entry_byte_offset,
                frame_bytes: fplan.frame_bytes,
                param_types: lowered.func_param_types[i]
                    .iter()
                    .map(|&t| int_ty_name(t).to_string())
                    .collect(),
                ret_ty: int_ty_name(lowered.func_ret_types[i]).to_string(),
            });
        }

        let elf_bytes = wrap_rv32i_multi_func_elf32(&verified.code_bytes, &elf_syms);
        let manifest = VerifiedCrateManifest {
            backend: "rustc_codegen_magnetite".to_string(),
            mini_ir_version: magnetite_ir_v2::MINI_IR_V2_VERSION,
            crate_name: crate_name.clone(),
            mem_size: lowered.module.mem_size,
            gate1_ir_opt_verified: true,
            gate2_rv32i_binary_verified: true,
            code_sha256: sha256_hex(&verified.code_bytes),
            elf_sha256: sha256_hex(&elf_bytes),
            stats: ManifestStats {
                orig_ir_instrs: verified.stats.orig_ir_instrs,
                opt_ir_instrs: verified.stats.opt_ir_instrs,
                rv32i_instrs: verified.stats.rv32i_instrs,
                rv32i_bytes: verified.stats.rv32i_bytes,
            },
            functions: manifest_funcs,
        };
        let manifest_json = format_manifest_json(&manifest);

        Box::new(MagnetiteOngoingCodegen {
            crate_name,
            code_bytes: verified.code_bytes,
            elf_bytes,
            manifest_json,
        })
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        _incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        _crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        let ongoing = *ongoing_codegen
            .downcast::<MagnetiteOngoingCodegen>()
            .expect("ongoing_codegen must be MagnetiteOngoingCodegen");

        // Determine deterministic output base path from rustc's OutputFilenames.
        let base_path: PathBuf = match outputs.path(OutputType::Object) {
            OutFileName::Real(p) => p,
            OutFileName::Stdout => PathBuf::from(format!("{}.o", ongoing.crate_name)),
        };

        let bin_path = base_path.with_extension("rv32i.bin");
        let elf_path = base_path.with_extension("rv32i.o");
        let manifest_path = base_path.with_extension("manifest.json");

        if let Some(parent) = bin_path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    sess.dcx().fatal(format!(
                        "rustc_codegen_magnetite: failed to create output directory `{}`: {e}",
                        parent.display()
                    ));
                }
            }
        }

        if let Err(e) = fs::write(&bin_path, &ongoing.code_bytes) {
            sess.dcx().fatal(format!(
                "rustc_codegen_magnetite: failed to write `{}`: {e}",
                bin_path.display()
            ));
        }
        if let Err(e) = fs::write(&elf_path, &ongoing.elf_bytes) {
            sess.dcx().fatal(format!(
                "rustc_codegen_magnetite: failed to write `{}`: {e}",
                elf_path.display()
            ));
        }
        if let Err(e) = fs::write(&manifest_path, &ongoing.manifest_json) {
            sess.dcx().fatal(format!(
                "rustc_codegen_magnetite: failed to write `{}`: {e}",
                manifest_path.display()
            ));
        }
        // Also write the verified ET_REL ELF32 object to the primary `-o` path if specified.
        if let Some(OutFileName::Real(ref explicit_out)) = outputs.single_output_file {
            if explicit_out != &elf_path {
                if let Err(e) = fs::write(explicit_out, &ongoing.elf_bytes) {
                    sess.dcx().fatal(format!(
                        "rustc_codegen_magnetite: failed to write `{}`: {e}",
                        explicit_out.display()
                    ));
                }
            }
        }

        (
            CompiledModules {
                modules: Vec::new(),
                allocator_module: None,
            },
            WorkProductMap::default(),
        )
    }

    fn link(
        &self,
        _sess: &Session,
        _compiled_modules: CompiledModules,
        _crate_info: CrateInfo,
        _metadata: EncodedMetadata,
        _outputs: &OutputFilenames,
    ) {
        // Verified RV32I `.bin`, `ET_REL` ELF32 `.o`, and `.manifest.json` were already emitted
        // verbatim in `join_codegen` with zero unverified linker post-processing.
    }
}

#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(MagnetiteCodegenBackend)
}
