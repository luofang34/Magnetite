//! `MiniIR v2` -> Cranelift IR -> AArch64 relocatable object.
//!
//! Each `MiniIR v2` construct maps to the obvious Cranelift instruction, so the emitted code
//! reflects Cranelift's instruction selection and register allocation on the same program
//! Magnetite's own AArch64 backend receives.

use std::time::{Duration, Instant};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, BlockArg, InstBuilder, MemFlagsData, Signature, TrapCode, Type, UserFuncName,
    Value,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{isa, Context};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{default_libcall_names, FuncId, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use magnetite_ir_v2::{BinOpV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth, ModuleV2, TermV2};

use crate::func_symbol;

fn clif_ty(ty: IntTy) -> Type {
    match ty.bit_width() {
        8 => types::I8,
        16 => types::I16,
        32 => types::I32,
        _ => types::I64,
    }
}

fn width_ty(w: MemWidth) -> Type {
    clif_ty(w.as_int_ty())
}

fn signature(m: &ModuleV2, f: &FunctionV2, mut sig: Signature) -> Signature {
    if m.mem_size > 0 {
        sig.params.push(AbiParam::new(types::I64));
    }
    for &p in &f.blocks[0].params {
        sig.params
            .push(AbiParam::new(clif_ty(f.value_types[p as usize])));
    }
    sig.returns.push(AbiParam::new(clif_ty(f.ret_ty)));
    sig
}

fn block_args(vals: &[Value], args: &[u32]) -> Vec<BlockArg> {
    args.iter()
        .map(|&a| BlockArg::Value(vals[a as usize]))
        .collect()
}

fn lower_function(
    m: &ModuleV2,
    f: &FunctionV2,
    module: &mut ObjectModule,
    func_ids: &[FuncId],
    ctx: &mut Context,
    fctx: &mut FunctionBuilderContext,
) {
    let has_mem = m.mem_size > 0;
    let frontend_config = module.isa().frontend_config();
    let callee_refs: Vec<_> = func_ids
        .iter()
        .map(|&id| module.declare_func_in_func(id, &mut ctx.func))
        .collect();
    let mut b = FunctionBuilder::new(&mut ctx.func, fctx);

    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    let blocks: Vec<_> = f.blocks.iter().map(|_| b.create_block()).collect();
    let placeholder = Value::from_u32(0);
    let mut vals: Vec<Value> = vec![placeholder; f.value_types.len()];
    for (bi, blk) in f.blocks.iter().enumerate() {
        for &p in &blk.params {
            vals[p as usize] = b.append_block_param(blocks[bi], clif_ty(f.value_types[p as usize]));
        }
    }

    b.switch_to_block(entry);
    let entry_params = b.block_params(entry).to_vec();
    let (mem_base, ir_params) = if has_mem {
        (Some(entry_params[0]), &entry_params[1..])
    } else {
        (None, &entry_params[..])
    };
    let entry_args: Vec<BlockArg> = ir_params.iter().map(|&v| BlockArg::Value(v)).collect();
    b.ins().jump(blocks[0], &entry_args);

    let flags = MemFlagsData::trusted();
    for (bi, blk) in f.blocks.iter().enumerate() {
        b.switch_to_block(blocks[bi]);
        for instr in &blk.instrs {
            match instr {
                InstrV2::Const { dst, ty, val } => {
                    let masked = (*val & ty.mask()) as i64;
                    vals[*dst as usize] = b.ins().iconst(clif_ty(*ty), masked);
                }
                InstrV2::Copy { dst, src } => vals[*dst as usize] = vals[*src as usize],
                InstrV2::Binary {
                    dst, op, lhs, rhs, ..
                } => {
                    let (x, y) = (vals[*lhs as usize], vals[*rhs as usize]);
                    let cmp = |b: &mut FunctionBuilder, cc: IntCC| {
                        let c = b.ins().icmp(cc, x, y);
                        b.ins().uextend(types::I32, c)
                    };
                    vals[*dst as usize] = match op {
                        BinOpV2::Add => b.ins().iadd(x, y),
                        BinOpV2::Sub => b.ins().isub(x, y),
                        BinOpV2::And => b.ins().band(x, y),
                        BinOpV2::Or => b.ins().bor(x, y),
                        BinOpV2::Xor => b.ins().bxor(x, y),
                        BinOpV2::Shl => b.ins().ishl(x, y),
                        BinOpV2::ShrU => b.ins().ushr(x, y),
                        BinOpV2::ShrS => b.ins().sshr(x, y),
                        BinOpV2::Eq => cmp(&mut b, IntCC::Equal),
                        BinOpV2::Ne => cmp(&mut b, IntCC::NotEqual),
                        BinOpV2::LtU => cmp(&mut b, IntCC::UnsignedLessThan),
                        BinOpV2::LeU => cmp(&mut b, IntCC::UnsignedLessThanOrEqual),
                        BinOpV2::GtU => cmp(&mut b, IntCC::UnsignedGreaterThan),
                        BinOpV2::GeU => cmp(&mut b, IntCC::UnsignedGreaterThanOrEqual),
                        BinOpV2::LtS => cmp(&mut b, IntCC::SignedLessThan),
                        BinOpV2::LeS => cmp(&mut b, IntCC::SignedLessThanOrEqual),
                        BinOpV2::GtS => cmp(&mut b, IntCC::SignedGreaterThan),
                        BinOpV2::GeS => cmp(&mut b, IntCC::SignedGreaterThanOrEqual),
                    };
                }
                InstrV2::Cast {
                    dst,
                    op,
                    dst_ty,
                    src,
                    ..
                } => {
                    let x = vals[*src as usize];
                    vals[*dst as usize] = match op {
                        CastOp::ZExt => b.ins().uextend(clif_ty(*dst_ty), x),
                        CastOp::SExt => b.ins().sextend(clif_ty(*dst_ty), x),
                        CastOp::Trunc => b.ins().ireduce(clif_ty(*dst_ty), x),
                        CastOp::Bitcast => x,
                    };
                }
                InstrV2::Load {
                    dst,
                    width,
                    signed,
                    dst_ty,
                    addr,
                } => {
                    let off = b.ins().uextend(types::I64, vals[*addr as usize]);
                    let p = b.ins().iadd(mem_base.unwrap(), off);
                    let raw = b.ins().load(width_ty(*width), flags, p, 0);
                    vals[*dst as usize] = if width.bits() == dst_ty.bit_width() {
                        raw
                    } else if *signed {
                        b.ins().sextend(clif_ty(*dst_ty), raw)
                    } else {
                        b.ins().uextend(clif_ty(*dst_ty), raw)
                    };
                }
                InstrV2::Store { width, addr, val } => {
                    let off = b.ins().uextend(types::I64, vals[*addr as usize]);
                    let p = b.ins().iadd(mem_base.unwrap(), off);
                    let v = vals[*val as usize];
                    let v = if width.bits() < f.value_types[*val as usize].bit_width() {
                        b.ins().ireduce(width_ty(*width), v)
                    } else {
                        v
                    };
                    b.ins().store(flags, v, p, 0);
                }
                InstrV2::Call { dst, callee, args } => {
                    let mut call_args: Vec<Value> = Vec::with_capacity(args.len() + 1);
                    call_args.extend(mem_base);
                    call_args.extend(args.iter().map(|&a| vals[a as usize]));
                    let inst = b.ins().call(callee_refs[*callee as usize], &call_args);
                    vals[*dst as usize] = b.inst_results(inst)[0];
                }
            }
        }
        match &blk.term {
            TermV2::Jump { target, args } => {
                b.ins()
                    .jump(blocks[*target as usize], &block_args(&vals, args));
            }
            TermV2::BrIf {
                cond,
                then_target,
                then_args,
                else_target,
                else_args,
            } => {
                b.ins().brif(
                    vals[*cond as usize],
                    blocks[*then_target as usize],
                    &block_args(&vals, then_args),
                    blocks[*else_target as usize],
                    &block_args(&vals, else_args),
                );
            }
            TermV2::Return { val } => {
                b.ins().return_(&[vals[*val as usize]]);
            }
            TermV2::Trap => {
                b.ins().trap(TrapCode::unwrap_user(1));
            }
        }
    }
    b.seal_all_blocks();
    b.finalize(frontend_config);
}

/// Compile `m` with Cranelift for AArch64 at `opt_level` (`"none"`, `"speed"`, or
/// `"speed_and_size"`). Returns the relocatable ELF object and the time spent inside
/// Cranelift's own compilation of the function bodies.
pub fn compile_aarch64(m: &ModuleV2, opt_level: &str) -> Result<(Vec<u8>, Duration), String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", opt_level)
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("enable_verifier", "true")
        .map_err(|e| e.to_string())?;
    let triple: target_lexicon::Triple = "aarch64-unknown-linux-gnu"
        .parse()
        .map_err(|e| format!("{e:?}"))?;
    let isa = isa::lookup(triple)
        .map_err(|e| e.to_string())?
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())?;
    let builder = ObjectBuilder::new(isa, "magnetite_bench", default_libcall_names())
        .map_err(|e| e.to_string())?;
    let mut module = ObjectModule::new(builder);

    let mut func_ids = Vec::with_capacity(m.functions.len());
    for (fi, f) in m.functions.iter().enumerate() {
        let sig = signature(m, f, module.make_signature());
        let id = module
            .declare_function(&func_symbol(fi), Linkage::Export, &sig)
            .map_err(|e| e.to_string())?;
        func_ids.push(id);
    }

    let mut fctx = FunctionBuilderContext::new();
    let mut ctx = module.make_context();
    let mut spent = Duration::ZERO;
    for (fi, f) in m.functions.iter().enumerate() {
        module.clear_context(&mut ctx);
        ctx.func.signature = signature(m, f, module.make_signature());
        ctx.func.name = UserFuncName::user(0, fi as u32);
        lower_function(m, f, &mut module, &func_ids, &mut ctx, &mut fctx);
        let start = Instant::now();
        module
            .define_function(func_ids[fi], &mut ctx)
            .map_err(|e| format!("cranelift failed on function {fi}: {e:?}"))?;
        spent += start.elapsed();
    }
    let object = module.finish().emit().map_err(|e| e.to_string())?;
    Ok((object, spent))
}
