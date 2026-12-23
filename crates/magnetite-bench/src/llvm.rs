//! `MiniIR v2` -> textual LLVM IR -> relocatable object, using the `opt` and `llc` shipped in the
//! pinned nightly toolchain's `llvm-tools` component (the same LLVM `rustc` itself links).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use magnetite_ir_v2::{BinOpV2, CastOp, FunctionV2, InstrV2, IntTy, ModuleV2, TermV2};

use crate::{func_symbol, llvm_tool, Target};

fn ty(t: IntTy) -> &'static str {
    match t.bit_width() {
        8 => "i8",
        16 => "i16",
        32 => "i32",
        _ => "i64",
    }
}

/// Textual operand for every SSA value: constants and copies are folded into their uses.
struct Names(HashMap<u32, String>);

impl Names {
    fn get(&self, v: u32) -> String {
        self.0.get(&v).cloned().unwrap_or_else(|| format!("%v{v}"))
    }
}

fn emit_function(m: &ModuleV2, fi: usize, f: &FunctionV2, out: &mut String) {
    let has_mem = m.mem_size > 0;
    let mut names = Names(HashMap::new());

    // Incoming phi edges per block: (predecessor label, argument values).
    let mut incoming: Vec<Vec<(String, Vec<u32>)>> = vec![Vec::new(); f.blocks.len()];
    for (bi, blk) in f.blocks.iter().enumerate() {
        match &blk.term {
            TermV2::Jump { target, args } => {
                incoming[*target as usize].push((format!("b{bi}"), args.clone()));
            }
            TermV2::BrIf {
                then_target,
                then_args,
                else_target,
                else_args,
                ..
            } => {
                // A phi cannot list the same predecessor twice with different values, so a
                // two-way branch to one block goes through per-edge trampolines.
                let split = then_target == else_target;
                let (tl, el) = if split {
                    (format!("b{bi}.t"), format!("b{bi}.e"))
                } else {
                    (format!("b{bi}"), format!("b{bi}"))
                };
                incoming[*then_target as usize].push((tl, then_args.clone()));
                incoming[*else_target as usize].push((el, else_args.clone()));
            }
            TermV2::Return { .. } | TermV2::Trap => {}
        }
    }

    let mut params: Vec<String> = Vec::new();
    if has_mem {
        params.push("ptr %mem".to_string());
    }
    for (pi, &p) in f.blocks[0].params.iter().enumerate() {
        params.push(format!("{} %a{pi}", ty(f.value_types[p as usize])));
    }
    let _ = writeln!(
        out,
        "define dso_local {} @{}({}) #0 {{",
        ty(f.ret_ty),
        func_symbol(fi),
        params.join(", ")
    );
    out.push_str("entry:\n  br label %b0\n");

    let mut tmp = 0u32;
    for (bi, blk) in f.blocks.iter().enumerate() {
        let _ = writeln!(out, "b{bi}:");
        for (pi, &p) in blk.params.iter().enumerate() {
            let t = ty(f.value_types[p as usize]);
            let mut edges: Vec<String> = Vec::new();
            if bi == 0 {
                edges.push(format!("[ %a{pi}, %entry ]"));
            }
            for (label, args) in &incoming[bi] {
                // Operand text is resolved after all blocks are named; block-local constants
                // of the predecessor are substituted through a per-edge placeholder below.
                edges.push(format!("[ @@{}@@{}@@, %{label} ]", label, args[pi]));
            }
            if edges.is_empty() {
                // Unreachable block: no predecessor can supply a value.
                names.0.insert(p, "undef".to_string());
            } else {
                let _ = writeln!(out, "  %v{p} = phi {t} {}", edges.join(", "));
            }
        }
        for instr in &blk.instrs {
            match instr {
                InstrV2::Const { dst, ty: t, val } => {
                    names.0.insert(*dst, format!("{}", val & t.mask()));
                }
                InstrV2::Copy { dst, src } => {
                    let s = names.get(*src);
                    names.0.insert(*dst, s);
                }
                InstrV2::Binary {
                    dst,
                    op,
                    op_ty,
                    lhs,
                    rhs,
                } => {
                    let t = ty(*op_ty);
                    let (a, b) = (names.get(*lhs), names.get(*rhs));
                    tmp += 1;
                    let t1 = tmp;
                    let simple = |name: &str| format!("  %v{dst} = {name} {t} {a}, {b}\n");
                    let shift = |name: &str| {
                        format!(
                            "  %t{t1} = and {t} {b}, {}\n  %v{dst} = {name} {t} {a}, %t{t1}\n",
                            op_ty.shift_mask()
                        )
                    };
                    let cmp = |cc: &str| {
                        format!(
                            "  %t{t1} = icmp {cc} {t} {a}, {b}\n  %v{dst} = zext i1 %t{t1} to i32\n"
                        )
                    };
                    out.push_str(&match op {
                        BinOpV2::Add => simple("add"),
                        BinOpV2::Sub => simple("sub"),
                        BinOpV2::And => simple("and"),
                        BinOpV2::Or => simple("or"),
                        BinOpV2::Xor => simple("xor"),
                        BinOpV2::Shl => shift("shl"),
                        BinOpV2::ShrU => shift("lshr"),
                        BinOpV2::ShrS => shift("ashr"),
                        BinOpV2::Eq => cmp("eq"),
                        BinOpV2::Ne => cmp("ne"),
                        BinOpV2::LtU => cmp("ult"),
                        BinOpV2::LeU => cmp("ule"),
                        BinOpV2::GtU => cmp("ugt"),
                        BinOpV2::GeU => cmp("uge"),
                        BinOpV2::LtS => cmp("slt"),
                        BinOpV2::LeS => cmp("sle"),
                        BinOpV2::GtS => cmp("sgt"),
                        BinOpV2::GeS => cmp("sge"),
                    });
                }
                InstrV2::Cast {
                    dst,
                    op,
                    src_ty,
                    dst_ty,
                    src,
                } => {
                    let s = names.get(*src);
                    let name = match op {
                        CastOp::ZExt => "zext",
                        CastOp::SExt => "sext",
                        CastOp::Trunc => "trunc",
                        CastOp::Bitcast => {
                            names.0.insert(*dst, s);
                            continue;
                        }
                    };
                    let _ = writeln!(
                        out,
                        "  %v{dst} = {name} {} {s} to {}",
                        ty(*src_ty),
                        ty(*dst_ty)
                    );
                }
                InstrV2::Load {
                    dst,
                    width,
                    signed,
                    dst_ty,
                    addr,
                } => {
                    let wt = ty(width.as_int_ty());
                    tmp += 2;
                    let (z, p) = (tmp - 1, tmp);
                    let _ = writeln!(out, "  %t{z} = zext i32 {} to i64", names.get(*addr));
                    let _ = writeln!(
                        out,
                        "  %t{p} = getelementptr inbounds i8, ptr %mem, i64 %t{z}"
                    );
                    if width.bits() == dst_ty.bit_width() {
                        let _ = writeln!(
                            out,
                            "  %v{dst} = load {wt}, ptr %t{p}, align {}",
                            width.bytes()
                        );
                    } else {
                        tmp += 1;
                        let _ = writeln!(
                            out,
                            "  %t{tmp} = load {wt}, ptr %t{p}, align {}",
                            width.bytes()
                        );
                        let ext = if *signed { "sext" } else { "zext" };
                        let _ = writeln!(out, "  %v{dst} = {ext} {wt} %t{tmp} to {}", ty(*dst_ty));
                    }
                }
                InstrV2::Store { width, addr, val } => {
                    let wt = ty(width.as_int_ty());
                    let vt = f.value_types[*val as usize];
                    tmp += 2;
                    let (z, p) = (tmp - 1, tmp);
                    let _ = writeln!(out, "  %t{z} = zext i32 {} to i64", names.get(*addr));
                    let _ = writeln!(
                        out,
                        "  %t{p} = getelementptr inbounds i8, ptr %mem, i64 %t{z}"
                    );
                    let v = if width.bits() < vt.bit_width() {
                        tmp += 1;
                        let _ = writeln!(
                            out,
                            "  %t{tmp} = trunc {} {} to {wt}",
                            ty(vt),
                            names.get(*val)
                        );
                        format!("%t{tmp}")
                    } else {
                        names.get(*val)
                    };
                    let _ = writeln!(out, "  store {wt} {v}, ptr %t{p}, align {}", width.bytes());
                }
                InstrV2::Call { dst, callee, args } => {
                    let cf = &m.functions[*callee as usize];
                    let mut actuals: Vec<String> = Vec::new();
                    if has_mem {
                        actuals.push("ptr %mem".to_string());
                    }
                    for &a in args {
                        actuals.push(format!(
                            "{} {}",
                            ty(f.value_types[a as usize]),
                            names.get(a)
                        ));
                    }
                    let _ = writeln!(
                        out,
                        "  %v{dst} = call {} @{}({})",
                        ty(cf.ret_ty),
                        func_symbol(*callee as usize),
                        actuals.join(", ")
                    );
                }
            }
        }
        match &blk.term {
            TermV2::Jump { target, .. } => {
                let _ = writeln!(out, "  br label %b{target}");
            }
            TermV2::BrIf {
                cond,
                then_target,
                else_target,
                ..
            } => {
                tmp += 1;
                let ct = ty(f.value_types[*cond as usize]);
                let _ = writeln!(out, "  %t{tmp} = icmp ne {ct} {}, 0", names.get(*cond));
                if then_target == else_target {
                    let _ = writeln!(out, "  br i1 %t{tmp}, label %b{bi}.t, label %b{bi}.e");
                    let _ = writeln!(out, "b{bi}.t:\n  br label %b{then_target}");
                    let _ = writeln!(out, "b{bi}.e:\n  br label %b{else_target}");
                } else {
                    let _ = writeln!(
                        out,
                        "  br i1 %t{tmp}, label %b{then_target}, label %b{else_target}"
                    );
                }
            }
            TermV2::Return { val } => {
                let _ = writeln!(out, "  ret {} {}", ty(f.ret_ty), names.get(*val));
            }
            TermV2::Trap => {
                out.push_str("  call void @llvm.trap()\n  unreachable\n");
            }
        }
    }
    out.push_str("}\n\n");

    // Resolve phi operand placeholders now that every constant/copy alias is known.
    while let Some(start) = out.find("@@") {
        let rest = &out[start + 2..];
        let mid = rest.find("@@").unwrap();
        let rest2 = &rest[mid + 2..];
        let end = rest2.find("@@").unwrap();
        let v: u32 = rest2[..end].parse().unwrap();
        let total = 2 + mid + 2 + end + 2;
        out.replace_range(start..start + total, &names.get(v));
    }
}

/// Render `m` as one LLVM IR module for `target`.
pub fn emit_llvm_ir(m: &ModuleV2, target: Target) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "target triple = \"{}\"\n", target.llvm_triple());
    for (fi, f) in m.functions.iter().enumerate() {
        emit_function(m, fi, f, &mut out);
    }
    out.push_str("declare void @llvm.trap()\n\n");
    let _ = writeln!(
        out,
        // "no-builtins": the images are freestanding like Magnetite's own output, so LLVM may
        // not turn loops into calls to a `memset`/`memcpy` nobody provides.
        "attributes #0 = {{ nounwind \"no-builtins\" \"target-features\"=\"{}\" }}",
        target.llvm_features()
    );
    out
}

fn run(cmd: &mut Command) -> Result<(), String> {
    let out = cmd.output().map_err(|e| format!("{cmd:?}: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{cmd:?} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

/// Compile `m` through `opt -<opt_level>` and `llc` into a relocatable object at `obj_path`.
/// The returned duration is the wall-clock time of both processes, process start-up included.
pub fn compile(
    m: &ModuleV2,
    target: Target,
    opt_level: &str,
    work_dir: &Path,
    obj_path: &Path,
) -> Result<Duration, String> {
    let ll = work_dir.join("module.ll");
    let bc = work_dir.join("module.opt.bc");
    std::fs::write(&ll, emit_llvm_ir(m, target)).map_err(|e| e.to_string())?;
    let start = Instant::now();
    run(Command::new(llvm_tool("opt"))
        .arg(format!("-{opt_level}"))
        .arg(&ll)
        .arg("-o")
        .arg(&bc))?;
    run(Command::new(llvm_tool("llc"))
        .arg(format!("-{}", if opt_level == "O0" { "O0" } else { "O2" }))
        .arg("-filetype=obj")
        .arg("-relocation-model=static")
        .arg(&bc)
        .arg("-o")
        .arg(obj_path))?;
    Ok(start.elapsed())
}
