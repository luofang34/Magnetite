//! Lower a `#![no_std]` pure Rust `rustc_middle::mir` subset to backend-independent `MiniIR v2`
//! (`ModuleV2`) in closed-scope block-parameter SSA form.
//!
//! Supported Rust subset:
//! - Scalars: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`, `usize`, `isize`, `bool`, `char`.
//! - By-value tuples, structs, closures and enums (`Option`, `Ordering`, user enums), spread
//!   over one SSA value per scalar they contain (`Shape`); an enum carries its discriminant
//!   in a tag value of its own, whichever way rustc encodes it in the enum's bytes. A
//!   function's aggregate parameters become one `MiniIR v2` parameter per scalar. An
//!   aggregate result of at most 64 bits is packed into the one value a `MiniIR v2` function
//!   returns; a wider one is stored at an address the caller passes (`RetAbi`).
//! - References and raw pointers, as `IntTy::U32` byte offsets in `MiniIR v2` linear memory
//!   (followed by the length for a slice, a `str` or a struct that ends in one). What they
//!   point to is loaded and stored at rustc's layout of its type (`*ptr`, `*ptr = v`,
//!   fields, `ptr::read`, `ptr::write`, `ptr.wrapping_add`/`offset`, `mem::swap`).
//! - Arrays and slices with constant and checked dynamic indexing, and every local whose
//!   address is taken: they live in a stack frame at the top of linear memory (`mem`), whose
//!   overflow traps. A value holding an array is passed and returned by address, whether a
//!   struct, a tuple or an enum holds it; copies and array fills too long to expand are
//!   calls to generated loops (`arith_helpers`).
//! - Unions: one whose single field with bytes is all scalars (`MaybeUninit<u32>`) is that
//!   field; any other is its bytes in memory, like an array.
//! - Values with drop glue: a MIR `Drop` is a call of the glue rustc generates for the
//!   type, on the address of the value.
//! - Wrapping & standard integer ops: `+`, `-`, `&`, `|`, `^`, `<<`, `>>`, `!`, unary `-`,
//!   comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, `cmp`), and `as` casts between scalars.
//! - Multiplication (`wrapping_mul`, `unchecked_mul`, `*`) and division/remainder (`/`, `%`)
//!   are lowered to generated `MiniIR v2` helper functions (`arith_helpers`), so they stay inside
//!   both verified gates. By a known factor or divisor of up to 32 bits they are straight-line
//!   shifts and additions instead (`const_arith`).
//! - Bit intrinsics as straight-line `MiniIR v2`: rotates, `count_ones`, `leading_zeros`,
//!   `trailing_zeros`, `swap_bytes`, `reverse_bits`, saturating add/sub, integer `min`/`max`.
//! - Checked arithmetic (`AddWithOverflow`, `SubWithOverflow`, `MulWithOverflow`) and MIR
//!   `TerminatorKind::Assert` checks (overflow, divide-by-zero, signed `INT_MIN / -1`,
//!   shift-count bounds) lower to `TermV2::BrIf` branching to a per-function `TermV2::Trap`
//!   block, setting `MINI_IR_V2_FEATURE_TRAP` in `ModuleV2::feature_flags` when emitted.
//!   Modules without any trap keep `feature_flags = 0`. An overflow check that a function
//!   of `core` leaves to the crate it is used in is made only with `-C overflow-checks`.
//! - Panics: a diverging call into `core` (`panic!`, `assert!`, `unreachable!`, `unwrap`
//!   failures) and MIR `Unreachable` lower to `TermV2::Trap`, as does every block that can only
//!   lead to one (`plan_blocks`); a `#[panic_handler]` is never run.
//! - Control flow: `if`/`else`, `while`, `loop`, `match` (`SwitchInt`), `break`, `continue`, `return`.
//! - Calls and recursion: every non-generic `fn` of the crate, plus each monomorphic instance
//!   reachable from them whose MIR is available (generic functions, trait methods,
//!   `#[inline]` functions of `core`). Arguments beyond the registers' capacity are passed
//!   in the caller's frame, except to a public function called from outside the module.
//!   The body of a small function, or of one called once, takes the place of the call
//!   (`inline`), and a function nothing outside the module can see is dropped once
//!   nothing calls it.
//! - A local whose address is taken, an argument passed on the stack: bytes of the frame,
//!   kept in values afterwards where no address that reaches them leaves the function's
//!   sight (`frame`). An address indexed into an array of known length reaches that
//!   array's bytes and no others, the bounds check before it having passed. Values and
//!   block parameters nothing reads are dropped, and block parameters that every edge
//!   gives the same value are one (`prune`).
//! - A loop that constants on the way in count the rounds of, sixteen at most, is written
//!   out round by round, each with its index a constant (`unroll`): an array it fills is
//!   then bytes of the frame at known offsets, which `frame` keeps in values.
//! - A branch the edges into its block settle is a jump, and a value they pin down a
//!   constant: each block parameter has the range its values lie in, each block the
//!   comparisons of its parameters that earlier branches made (`known`). An index the
//!   bound of its loop keeps inside the array is not checked.
//! - A multiplication or division one operand of which turns out a constant only then is
//!   done as the lowering does one it sees the constant of (`helper`): the helpers stay
//!   calls until the passes above have run, and take the place of the calls left after.
//! - Within a block, an operation made before is not made again, bytes loaded or stored
//!   before are not loaded again while nothing can have written them, and the constants
//!   in an address are added last, where the load or store holds them; a value cut or
//!   shifted out of one that holds it beside others is the value that was put in (`local`).
//! - A block that one edge leads to is handed what the block before that edge made and it
//!   would make again, a load while nothing is written between the two (`carry`).
//! - A branch on a comparison with zero, or on the equality of two values, tests the value
//!   or the exclusive or of the two instead (`branch`).
//! - Function pointers and trait objects behind `&` and `&mut`, closures among them: a
//!   pointer to a function or to a vtable holds a number, and a call through one goes to a
//!   generated function that calls the function of the module the number names
//!   (`indirect`). A cast from one trait object to another is not supported.
//! - String literals, promoted constants and statics that cannot change: they are in linear
//!   memory above the stack, written at each call of a public function that can reach them
//!   (`data`). So is a local in memory that is one constant and that nothing writes. A
//!   load of them at an address that is one constant is the constant they hold (`known`),
//!   and a module left with no load at all, in memory the caller did not give it, stores
//!   nothing (`prune`).
//! - Any unsupported construct (floats, 128-bit integers, statics that can change, heap
//!   allocation, unwinding, FFI calls, functions of `core` whose MIR is not shipped, etc.)
//!   fails compilation cleanly with a descriptive diagnostic rather than silently
//!   miscompiling.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::arith_helpers::{unsigned_for, ArithHelpers, ArithKind};
use crate::const_arith::{self, MulStep};
use magnetite_ir_v2::{
    validate_v2_module, BinOpV2, BlockV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth, ModuleV2,
    TermV2, MINI_IR_V2_FEATURE_TRAP, MINI_IR_V2_VERSION,
};
use rustc_abi::{Endian, ExternAbi};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_middle::mir::interpret::AllocId;
use rustc_middle::mir::{
    self, AggregateKind, BasicBlock, BinOp, Body, CastKind, ConstValue, Local,
    NonDivergingIntrinsic, Operand, Place, ProjectionElem, Rvalue, StatementKind, TerminatorKind,
    UnOp, RETURN_PLACE, START_BLOCK,
};
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::layout::ValidityRequirement;
use rustc_middle::ty::{
    self, Instance, InstanceKind, IntTy as RustIntTy, Ty, TyCtxt, TyKind, TypeFoldable,
    UintTy as RustUintTy,
};
use rustc_target::spec::Arch;

mod branch;
mod carry;
mod data;
mod frame;
mod helper;
mod indirect;
mod inline;
mod known;
mod local;
mod mem;
mod prune;
#[cfg(test)]
mod random_tests;
mod unroll;
use data::StaticData;
use indirect::{CallShape, Candidate, FnNumbers};
use mem::{FramePlan, MemAddr};

/// Default linear memory size (bytes) when a crate uses pointer loads/stores and
/// `MAGNETITE_MEM_SIZE` is not explicitly overridden.
const DEFAULT_LINEAR_MEM_SIZE: u32 = 4096;

/// Words of parameters a `MiniIR v2` function may take: with linear memory, the RV32I and
/// AArch64 generators pass its base and seven more words in registers.
const MAX_PARAM_WORDS: u32 = 7;

/// How many of `leaves`, the scalars of a call's arguments in order, are `MiniIR v2`
/// parameters after `fixed` earlier ones of one word each. The callee finds the rest 8
/// bytes apart from its stack pointer up.
fn param_leaf_count(fixed: u32, leaves: &[IntTy]) -> usize {
    let mut words = fixed;
    for (i, ty) in leaves.iter().enumerate() {
        words += if ty.is_64() { 2 } else { 1 };
        if words > MAX_PARAM_WORDS {
            return i;
        }
    }
    leaves.len()
}

/// The types of the scalars a call passes for arguments of types `args`, in order.
fn arg_leaf_tys<'tcx>(tcx: TyCtxt<'tcx>, args: impl Iterator<Item = Ty<'tcx>>) -> Vec<IntTy> {
    let mut tys = Vec::new();
    for ty in args {
        if mem::passed_in_memory(tcx, ty) {
            tys.push(IntTy::U32);
        } else if let Ok(shape) = lower_shape(tcx, ty) {
            tys.extend(shape.leaves().iter().map(|leaf| leaf.ir_ty));
        }
    }
    tys
}

/// Whether a call of a `func_ty` passes the fields of its last argument, a tuple, as
/// arguments of their own.
fn spreads_last_arg<'tcx>(tcx: TyCtxt<'tcx>, func_ty: Ty<'tcx>) -> bool {
    matches!(func_ty.kind(), TyKind::FnDef(..) | TyKind::FnPtr(..))
        && func_ty.fn_sig(tcx).abi() == ExternAbi::RustCall
}

/// The types of the arguments a callee takes for arguments of types `tys`: with `spread`,
/// the fields of the last one.
fn spread_arg_tys<'tcx>(mut tys: Vec<Ty<'tcx>>, spread: bool) -> Vec<Ty<'tcx>> {
    if let (true, Some(TyKind::Tuple(fields))) = (spread, tys.last().map(|ty| ty.kind())) {
        tys.pop();
        tys.extend(fields.iter());
    }
    tys
}

/// What a call through a pointer has to pass and expect to mean `instance`.
fn callee_shape<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> Option<CallShape> {
    let body = tcx.instance_mir(instance.def);
    let ty_of = |local: Local| mono_in(tcx, instance, body.local_decls[local].ty);
    let abi = RetAbi::of_ty(tcx, ty_of(RETURN_PLACE)).ok()?;
    let args = spread_arg_tys(
        body.args_iter().map(ty_of).collect(),
        body.spread_arg.is_some(),
    );
    Some(CallShape {
        ret_addr: abi.takes_address(),
        ret_ty: abi.ir_ty(),
        args: arg_leaf_tys(tcx, args.into_iter()),
    })
}

/// The most shifts, additions and subtractions that stand in for a 64-bit multiplication
/// by a known factor: each is three or four instructions on a 32-bit target, and past it
/// the call of the helper is the shorter code by far. A narrower multiplication by a known
/// factor is always done this way, in at most a shift and an addition per two bits of the
/// factor, which the helper does not match from its second step on.
const MAX_WIDE_MUL_STEPS: u32 = 16;

/// Rounds of settling what is known of the values of a function (`known`).
const KNOWN_ROUNDS: usize = 4;

/// Times loops are written out and frames kept in values, each making way for the other.
const UNROLL_ROUNDS: usize = 3;

/// Default size (bytes) of the stack above that memory when `MAGNETITE_STACK_SIZE` is not set.
const DEFAULT_STACK_SIZE: u32 = 16384;

#[derive(Clone, Debug)]
pub struct LoweredCrate {
    pub module: ModuleV2,
    pub func_names: Vec<String>,
    pub func_param_types: Vec<Vec<IntTy>>,
    pub func_ret_types: Vec<IntTy>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScalarInfo {
    ir_ty: IntTy,
    is_bool: bool,
}

fn lower_scalar_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Result<ScalarInfo, String> {
    match ty.kind() {
        TyKind::Bool => Ok(bool_scalar_info()),
        TyKind::Char => Ok(int_scalar_info(IntTy::U32)),
        TyKind::Uint(u) => {
            let ir_ty = match u {
                RustUintTy::U8 => IntTy::U8,
                RustUintTy::U16 => IntTy::U16,
                RustUintTy::U32 | RustUintTy::Usize => IntTy::U32,
                RustUintTy::U64 => IntTy::U64,
                RustUintTy::U128 => return Err("u128 is not supported in MiniIR v2".into()),
            };
            Ok(int_scalar_info(ir_ty))
        }
        TyKind::Int(i) => {
            let ir_ty = match i {
                RustIntTy::I8 => IntTy::I8,
                RustIntTy::I16 => IntTy::I16,
                RustIntTy::I32 | RustIntTy::Isize => IntTy::I32,
                RustIntTy::I64 => IntTy::I64,
                RustIntTy::I128 => return Err("i128 is not supported in MiniIR v2".into()),
            };
            Ok(int_scalar_info(ir_ty))
        }
        // The address of the pointee in linear memory.
        TyKind::RawPtr(elem_ty, _) | TyKind::Ref(_, elem_ty, _) => {
            if !elem_ty.is_sized(tcx, ty::TypingEnv::fully_monomorphized()) {
                return Err(format!("{} (wide pointer)", unsupported_ty(ty)));
            }
            Ok(int_scalar_info(IntTy::U32))
        }
        // The number of the function (`indirect`).
        TyKind::FnPtr(..) => Ok(int_scalar_info(IntTy::U32)),
        // A pattern type restricts the values of its base type, not its representation.
        TyKind::Pat(base, _) => lower_scalar_ty(tcx, *base),
        _ => Err(unsupported_ty(ty)),
    }
}

fn unsupported_ty<'tcx>(ty: Ty<'tcx>) -> String {
    rustc_middle::ty::print::with_no_trimmed_paths!(format!(
        "unsupported MIR type for MiniIR v2: {ty}"
    ))
}

/// How a by-value MIR type is spread over SSA values: one leaf per scalar it contains.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Shape {
    Scalar(ScalarInfo),
    /// Tuple, struct, or closure environment, as its fields in order. Zero-sized when empty.
    Struct(Vec<Shape>),
    /// One tag leaf holding the discriminant value, then the fields of every variant in
    /// turn. Only the leaves of the active variant are meaningful.
    Enum {
        tag: IntTy,
        variants: Vec<VariantShape>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VariantShape {
    /// Discriminant value in the tag type.
    discr: u64,
    fields: Vec<Shape>,
}

impl Shape {
    fn leaves_into(&self, out: &mut Vec<ScalarInfo>) {
        match self {
            Shape::Scalar(info) => out.push(*info),
            Shape::Struct(fields) => fields.iter().for_each(|f| f.leaves_into(out)),
            Shape::Enum { tag, variants } => {
                out.push(int_scalar_info(*tag));
                for v in variants {
                    v.fields.iter().for_each(|f| f.leaves_into(out));
                }
            }
        }
    }

    fn leaves(&self) -> Vec<ScalarInfo> {
        let mut out = Vec::new();
        self.leaves_into(&mut out);
        out
    }

    fn leaf_count(&self) -> u32 {
        self.leaves().len() as u32
    }

    /// The bytes the scalars of the shape take, if they are all there is to know of a value
    /// in memory: none of them a `bool`, which has one bit, or under the tag of an enum.
    fn plain_bytes(&self) -> Option<u64> {
        match self {
            Shape::Scalar(info) if info.is_bool => None,
            Shape::Scalar(info) => Some(u64::from(info.ir_ty.bit_width() / 8)),
            Shape::Struct(fields) => fields.iter().map(Shape::plain_bytes).sum(),
            Shape::Enum { .. } => None,
        }
    }

    /// The scalar that a chain of single-field wrappers holds. Such a wrapper has that
    /// scalar's memory layout, so transmuting it is a cast of the scalar.
    fn transparent_scalar(&self) -> Option<ScalarInfo> {
        match self {
            Shape::Scalar(info) => Some(*info),
            Shape::Struct(fields) => {
                let mut sized = fields.iter().filter(|f| f.leaf_count() > 0);
                let only = sized.next()?;
                if sized.next().is_some() {
                    return None;
                }
                only.transparent_scalar()
            }
            Shape::Enum { .. } => None,
        }
    }
}

fn lower_shape<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Result<Shape, String> {
    let typing_env = ty::TypingEnv::fully_monomorphized();
    let shapes = |tys: &mut dyn Iterator<Item = Ty<'tcx>>| -> Result<Vec<Shape>, String> {
        tys.map(|t| lower_shape(tcx, t)).collect()
    };
    match ty.kind() {
        TyKind::Never | TyKind::FnDef(..) => Ok(Shape::Struct(Vec::new())),
        TyKind::Tuple(fields) => Ok(Shape::Struct(shapes(&mut fields.iter())?)),
        TyKind::Closure(_, args) => Ok(Shape::Struct(shapes(
            &mut args.as_closure().upvar_tys().iter(),
        )?)),
        TyKind::Adt(def, args) if def.is_struct() => {
            if def.repr().packed() {
                return Err(format!("packed type `{ty}` is not supported"));
            }
            let mut tys = def
                .non_enum_variant()
                .fields
                .iter()
                .map(|f| tcx.normalize_erasing_regions(typing_env, f.ty(tcx, *args)));
            Ok(Shape::Struct(shapes(&mut tys)?))
        }
        TyKind::Adt(def, args) if def.is_enum() => {
            let (tag, discrs) = enum_tag(tcx, ty)?;
            let mut variants = Vec::new();
            for (variant, &d) in def.variants().iter().zip(&discrs) {
                let mut tys = variant
                    .fields
                    .iter()
                    .map(|f| tcx.normalize_erasing_regions(typing_env, f.ty(tcx, *args)));
                variants.push(VariantShape {
                    discr: d,
                    fields: shapes(&mut tys)?,
                });
            }
            Ok(Shape::Enum { tag, variants })
        }
        // A union with one field that has bytes is that field, as long as the field's
        // scalars are all of its bytes: a copy of a union is a copy of whatever they hold.
        TyKind::Adt(def, args) if def.is_union() => {
            if def.repr().packed() {
                return Err(format!("packed type `{ty}` is not supported"));
            }
            let mut fields = Vec::new();
            let mut sized = 0;
            for field in &def.non_enum_variant().fields {
                let field_ty = tcx.normalize_erasing_regions(typing_env, field.ty(tcx, *args));
                let size = mem::layout_of(tcx, field_ty)?.size.bytes();
                if size == 0 {
                    fields.push(Shape::Struct(Vec::new()));
                    continue;
                }
                let shape = lower_shape(tcx, field_ty)?;
                sized += 1;
                if sized > 1 || shape.plain_bytes() != Some(size) {
                    return Err(unsupported_ty(ty));
                }
                fields.push(shape);
            }
            Ok(Shape::Struct(fields))
        }
        // A pattern type restricts the values of its base type, not its representation.
        TyKind::Pat(base, _) => lower_shape(tcx, *base),
        // A pointer to a slice or a `str`: the address of its first element, then its
        // length. A pointer to a trait object: the address of the value, then that of its
        // vtable.
        TyKind::RawPtr(elem_ty, _) | TyKind::Ref(_, elem_ty, _) if has_metadata(tcx, *elem_ty) => {
            let word = Shape::Scalar(int_scalar_info(IntTy::U32));
            Ok(Shape::Struct(vec![word.clone(), word]))
        }
        _ => lower_scalar_ty(tcx, ty).map(Shape::Scalar),
    }
}

/// The type that holds the discriminant of enum `ty` in SSA values, and the discriminant of
/// each of its variants in that type.
fn enum_tag<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Result<(IntTy, Vec<u64>), String> {
    let Some(def) = ty.ty_adt_def().filter(|def| def.is_enum()) else {
        return Err(format!("discriminant of `{ty}`, which is not an enum"));
    };
    let mut discrs: Vec<i64> = Vec::new();
    for (_, d) in def.discriminants(tcx) {
        let bits = lower_scalar_ty(tcx, d.ty)?.ir_ty.bit_width();
        discrs.push(if d.ty.is_signed() {
            ((d.val as u64) << (64 - bits)) as i64 >> (64 - bits)
        } else {
            i64::try_from(d.val).map_err(|_| format!("discriminant of `{ty:?}` exceeds 63 bits"))?
        });
    }
    let lo = discrs.iter().copied().min().unwrap_or(0);
    let hi = discrs.iter().copied().max().unwrap_or(0);
    let tag = if lo >= 0 {
        [IntTy::U8, IntTy::U16, IntTy::U32]
            .into_iter()
            .find(|t| hi as u64 <= t.mask())
            .unwrap_or(IntTy::U64)
    } else {
        [IntTy::I8, IntTy::I16, IntTy::I32]
            .into_iter()
            .find(|t| {
                let half = (t.mask() >> 1) as i64;
                -half - 1 <= lo && hi <= half
            })
            .unwrap_or(IntTy::I64)
    };
    let discrs = discrs.into_iter().map(|d| d as u64 & tag.mask()).collect();
    Ok((tag, discrs))
}

/// Whether a pointer to a `ty` is two words: the address, then the length or the vtable of
/// what `ty` ends in.
fn has_metadata<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let tail = tcx.struct_tail_for_codegen(ty, ty::TypingEnv::fully_monomorphized());
    matches!(
        tail.kind(),
        TyKind::Slice(_) | TyKind::Str | TyKind::Dynamic(..)
    )
}

/// One scalar of a MIR local: leaf `leaf` of its `Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct LocalSlot {
    local: Local,
    leaf: u32,
}

fn slots_of(first: LocalSlot, count: u32) -> impl Iterator<Item = LocalSlot> {
    (0..count).map(move |i| LocalSlot {
        local: first.local,
        leaf: first.leaf + i,
    })
}

fn bool_scalar_info() -> ScalarInfo {
    ScalarInfo {
        ir_ty: IntTy::U32,
        is_bool: true,
    }
}

fn int_scalar_info(ir_ty: IntTy) -> ScalarInfo {
    ScalarInfo {
        ir_ty,
        is_bool: false,
    }
}

/// Where a MIR place lives.
enum PlaceRef<'tcx> {
    /// The leaves of (part of) a local, starting at `first`.
    Leaves { first: LocalSlot, shape: Shape },
    /// A `ty` in linear memory; `len` is the length when it is a slice.
    Mem {
        addr: MemAddr,
        ty: Ty<'tcx>,
        len: Option<u32>,
    },
}

/// The leaves `place` selects out of a local that is held in SSA values.
fn resolve_leaves<'tcx>(
    place: &Place<'tcx>,
    shapes: &HashMap<Local, Shape>,
) -> Result<(LocalSlot, Shape), String> {
    let unsupported = || format!("unsupported MIR place projection: {place:?}");
    let mut shape = shapes
        .get(&place.local)
        .ok_or_else(|| format!("local {:?} has an unsupported type", place.local))?;
    let mut leaf = 0u32;
    // The fields selected by a `Downcast`, until the `Field` that must follow it.
    let mut variant: Option<&[Shape]> = None;
    for elem in place.projection.iter() {
        match elem {
            ProjectionElem::Field(f, _) => {
                let fields: &[Shape] = match (variant.take(), shape) {
                    (Some(fields), _) => fields,
                    (None, Shape::Struct(fields)) => fields,
                    _ => return Err(unsupported()),
                };
                let f = f.as_usize();
                if f >= fields.len() {
                    return Err(unsupported());
                }
                leaf += fields[..f].iter().map(Shape::leaf_count).sum::<u32>();
                shape = &fields[f];
            }
            ProjectionElem::Downcast(_, v) => {
                let (None, Shape::Enum { variants, .. }) = (variant, shape) else {
                    return Err(unsupported());
                };
                let v = v.as_usize();
                leaf += 1 + variants[..v]
                    .iter()
                    .flat_map(|earlier| earlier.fields.iter())
                    .map(Shape::leaf_count)
                    .sum::<u32>();
                variant = Some(&variants[v].fields);
            }
            _ => return Err(unsupported()),
        }
    }
    if variant.is_some() {
        return Err(unsupported());
    }
    let first = LocalSlot {
        local: place.local,
        leaf,
    };
    Ok((first, shape.clone()))
}

fn is_overflow_binop(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::AddWithOverflow | BinOp::SubWithOverflow | BinOp::MulWithOverflow
    )
}

/// How a function's result travels in the single value a `MiniIR v2` function returns.
#[derive(Clone)]
enum RetAbi {
    /// Nothing to return: a constant zero.
    Unit,
    Single(ScalarInfo),
    /// Several leaves packed into one unsigned value, the first leaf in the low bits.
    Packed(IntTy, Vec<ScalarInfo>),
    /// More than 64 bits of leaves, stored 8 bytes apart at the address the caller passes
    /// right after the stack pointer; the value returned is a zero.
    Indirect(Vec<ScalarInfo>),
    /// A value passed in memory, which the callee builds at the address the caller passes
    /// right after the stack pointer; the value returned is a zero.
    Memory,
}

impl RetAbi {
    fn of_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Result<RetAbi, String> {
        match lower_shape(tcx, ty) {
            Ok(shape) => Ok(RetAbi::of(shape.leaves())),
            Err(_) if mem::passed_in_memory(tcx, ty) => Ok(RetAbi::Memory),
            Err(e) => Err(e),
        }
    }

    /// Whether the caller passes the address the result goes to.
    fn takes_address(&self) -> bool {
        matches!(self, RetAbi::Indirect(_) | RetAbi::Memory)
    }

    fn of(leaves: Vec<ScalarInfo>) -> RetAbi {
        match leaves.len() {
            0 => RetAbi::Unit,
            1 => RetAbi::Single(leaves[0]),
            _ => match leaves.iter().map(RetAbi::leaf_bits).sum::<u32>() {
                0..=32 => RetAbi::Packed(IntTy::U32, leaves),
                33..=64 => RetAbi::Packed(IntTy::U64, leaves),
                _ => RetAbi::Indirect(leaves),
            },
        }
    }

    fn leaf_bits(info: &ScalarInfo) -> u32 {
        if info.is_bool {
            1
        } else {
            info.ir_ty.bit_width()
        }
    }

    fn ir_ty(&self) -> IntTy {
        match self {
            RetAbi::Unit | RetAbi::Indirect(_) | RetAbi::Memory => IntTy::U32,
            RetAbi::Single(info) => info.ir_ty,
            RetAbi::Packed(ty, _) => *ty,
        }
    }
}

struct LoweredFn {
    func: FunctionV2,
    param_tys: Vec<IntTy>,
    ret_ty: IntTy,
    /// Arguments the function finds at its stack pointer instead of in parameters.
    stack_args: usize,
    /// Whether it holds the address of static data.
    uses_data: bool,
    uses_linear_mem: bool,
    stack: frame::StackInfo,
}
fn is_compilable_fn<'tcx>(tcx: TyCtxt<'tcx>, local_def_id: LocalDefId) -> bool {
    let def_id = local_def_id.to_def_id();
    if tcx.def_kind(def_id) != DefKind::Fn {
        return false;
    }
    if tcx.generics_of(def_id).count() > 0 {
        return false;
    }
    // Skip `#[panic_handler]` or diverging functions (`-> !`)
    let sig = tcx.fn_sig(def_id).instantiate_identity().skip_binder();
    if matches!(sig.output().kind(), TyKind::Never) {
        return false;
    }
    true
}

/// `value`, taken from the MIR of `instance`, with the instance's generic arguments applied.
fn mono_in<'tcx, T: TypeFoldable<TyCtxt<'tcx>>>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    value: T,
) -> T {
    instance.instantiate_mir_and_normalize_erasing_regions(
        tcx,
        ty::TypingEnv::fully_monomorphized(),
        ty::EarlyBinder::bind(tcx, value),
    )
}

/// Bound on the functions of one module, against unbounded polymorphic recursion.
const MAX_FUNCTIONS: usize = 4096;

/// Lower every non-generic, non-diverging `fn` in the current crate, and every function
/// instance they reach, to a single `ModuleV2`.
pub fn lower_crate_to_miniir_v2<'tcx>(tcx: TyCtxt<'tcx>) -> Result<LoweredCrate, String> {
    // A refusal that names a type may be recovered from, and rustc insists that a trimmed
    // path is only ever printed in a diagnostic.
    rustc_middle::ty::print::with_no_trimmed_paths!(lower_crate(tcx))
}

fn lower_crate<'tcx>(tcx: TyCtxt<'tcx>) -> Result<LoweredCrate, String> {
    let target = &tcx.sess.target;
    let ptr_bits = tcx.data_layout.pointer_size().bits();
    let endian = tcx.data_layout.endian;
    if target.arch != Arch::RiscV32 || ptr_bits != 32 || endian != Endian::Little {
        return Err(format!(
            "unsupported target `{}` (arch={:?}, pointer_width={}, endian={:?}); \
             rustc_codegen_magnetite requires a 32-bit little-endian RV32I target \
             (pass `--target riscv32i-unknown-none-elf`)",
            target.llvm_target, target.arch, ptr_bits, endian
        ));
    }

    // `(function name, name in diagnostics, instance)`: the crate's own functions first.
    let mut fns: Vec<(String, String, Instance<'tcx>)> = Vec::new();
    for &local_def_id in tcx.mir_keys(()) {
        if is_compilable_fn(tcx, local_def_id) {
            let def_id = local_def_id.to_def_id();
            let name = tcx.item_name(def_id).as_str().to_string();
            fns.push((name.clone(), name, Instance::mono(tcx, def_id)));
        }
    }
    if fns.is_empty() {
        return Err("crate contains no compilable non-generic functions for MiniIR v2".into());
    }
    // Deterministic ordering by function name so generated modules and manifests are reproducible.
    fns.sort_by(|a, b| a.0.cmp(&b.0));
    let own_fns = fns.len();

    let mut funcs: HashMap<Instance<'tcx>, u32> = HashMap::new();
    for (idx, (_, _, instance)) in fns.iter().enumerate() {
        funcs.insert(*instance, idx as u32);
    }
    // Every instance called from a function already in the module joins it, in discovery
    // order, and so does every one whose address is taken.
    let mut plans: Vec<FramePlan<'tcx>> = Vec::new();
    let mut numbers = FnNumbers::default();
    let mut slots: Vec<(AllocId, usize, Instance<'tcx>)> = Vec::new();
    let mut slots_called: HashSet<(Option<DefId>, usize)> = HashSet::new();
    let mut join = |instance: Instance<'tcx>,
                    fns: &mut Vec<(String, String, Instance<'tcx>)>|
     -> Result<(), String> {
        if funcs.contains_key(&instance) {
            return Ok(());
        }
        let shown = rustc_middle::ty::print::with_no_trimmed_paths!(instance.to_string());
        let has_mir = match instance.def {
            InstanceKind::Item(id) => tcx.is_mir_available(id),
            InstanceKind::Intrinsic(_) | InstanceKind::Virtual(..) => false,
            _ => true,
        };
        if !has_mir {
            return Err(format!(
                "the address of `{shown}`, whose MIR is not available"
            ));
        }
        if fns.len() >= MAX_FUNCTIONS {
            return Err(format!("more than {MAX_FUNCTIONS} function instances"));
        }
        funcs.insert(instance, fns.len() as u32);
        fns.push((tcx.symbol_name(instance).name.to_string(), shown, instance));
        Ok(())
    };
    loop {
        while plans.len() < fns.len() {
            let instance = fns[plans.len()].2;
            let plan = FramePlan::new(tcx, instance, tcx.instance_mir(instance.def));
            for &callee in &plan.callees {
                join(callee, &mut fns)?;
            }
            for &taken in &plan.indirect.taken {
                numbers.add(taken);
                join(taken, &mut fns)?;
            }
            for &(vtable, of) in &plan.indirect.vtables {
                numbers.add_vtable(vtable, of);
            }
            slots.extend(&plan.indirect.slots);
            slots_called.extend(&plan.indirect.called);
            plans.push(plan);
        }
        // So does the function in every vtable slot that a call reads.
        let mut unread = Vec::new();
        for (vtable, slot, instance) in slots {
            let table = numbers.vtable_mut(vtable);
            if slots_called.contains(&(table.of, slot)) {
                table.slots.insert(slot, instance);
                join(instance, &mut fns)?;
            } else {
                unread.push((vtable, slot, instance));
            }
        }
        slots = unread;
        if plans.len() == fns.len() {
            break;
        }
    }

    // A function takes the stack pointer when it has a frame, calls a function that does,
    // or has more arguments than parameters can carry.
    let mut takes_sp: Vec<bool> = Vec::with_capacity(plans.len());
    for (plan, (_, _, instance)) in plans.iter().zip(&fns) {
        let body = tcx.instance_mir(instance.def);
        let ty_of = |local: Local| mono_in(tcx, *instance, body.local_decls[local].ty);
        let args = arg_leaf_tys(tcx, body.args_iter().map(ty_of));
        let fixed =
            u32::from(RetAbi::of_ty(tcx, ty_of(RETURN_PLACE)).is_ok_and(|a| a.takes_address()));
        let in_memory = param_leaf_count(fixed, &args) < args.len();
        takes_sp.push(plan.frame_size > 0 || in_memory || plan.indirect.calls);
    }
    // A function called through a pointer takes what the dispatcher that calls it does.
    let in_vtables = numbers
        .vtables
        .iter()
        .flat_map(|table| table.slots.values());
    for instance in numbers.order.iter().chain(in_vtables) {
        takes_sp[funcs[instance] as usize] = true;
    }
    loop {
        let mut changed = false;
        for (idx, plan) in plans.iter().enumerate() {
            if !takes_sp[idx] && plan.callees.iter().any(|c| takes_sp[funcs[c] as usize]) {
                takes_sp[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // The functions other crates can name keep their signatures and indices: one that takes
    // the stack pointer is lowered under another name, and a wrapper passing the top of the
    // stack takes its place.
    let visible = tcx.effective_visibilities(());
    let visible_flags: Vec<bool> = (0..own_fns)
        .map(|idx| {
            fns[idx]
                .2
                .def_id()
                .as_local()
                .is_some_and(|id| visible.is_reachable(id))
        })
        .collect();
    let has_visible = visible_flags.iter().any(|&v| v);
    let is_entry = |idx: usize| if has_visible { visible_flags[idx] } else { idx == 0 };
    let mut plan_of: Vec<usize> = (0..fns.len()).collect();
    let mut wrapped: Vec<Option<u32>> = vec![None; fns.len()];
    for idx in 0..own_fns {
        if takes_sp[idx] && is_entry(idx) {
            let (name, shown, instance) = fns[idx].clone();
            let inner = fns.len() as u32;
            fns.push((format!("{name}.stack"), shown, instance));
            funcs.insert(instance, inner);
            takes_sp.push(true);
            plan_of.push(idx);
            wrapped[idx] = Some(inner);
        }
    }

    let parse_size = |var: &str| -> Result<Option<u32>, String> {
        match std::env::var(var) {
            Ok(v) => v
                .parse::<u32>()
                .map(Some)
                .map_err(|e| format!("invalid {var} `{v}`: {e}")),
            Err(_) => Ok(None),
        }
    };
    let caller_mem = parse_size("MAGNETITE_MEM_SIZE")?;
    // The stack sits above the memory the caller of the module addresses.
    let stack_base = caller_mem
        .unwrap_or(DEFAULT_LINEAR_MEM_SIZE)
        .next_multiple_of(8);
    let stack_size = parse_size("MAGNETITE_STACK_SIZE")?.unwrap_or(DEFAULT_STACK_SIZE);
    let stack_top = stack_base
        .checked_add(stack_size.next_multiple_of(8))
        .ok_or("linear memory and stack exceed 4 GiB")?;
    let uses_stack = takes_sp.iter().any(|&t| t);
    let module_ctx = ModuleCtx {
        funcs,
        takes_sp,
        stack_base,
        data: RefCell::new(StaticData::new(stack_top)),
        numbers,
        dispatchers: RefCell::new(HashMap::new()),
    };

    // Helper indices start after every lowered function, so `funcs` and `entry_func: 0`
    // stay unchanged.
    let mut helpers = ArithHelpers::new(fns.len() as u32);
    let mut lowered: Vec<Option<LoweredFn>> = Vec::with_capacity(fns.len());
    for (idx, (name, shown, instance)) in fns.iter().enumerate() {
        if wrapped.get(idx).is_some_and(Option::is_some) {
            lowered.push(None);
            continue;
        }
        let plan = &plans[plan_of[idx]];
        let takes_sp = module_ctx.takes_sp[idx];
        let lowered_fn = lower_function_mir(
            tcx,
            name,
            *instance,
            &module_ctx,
            plan,
            takes_sp,
            &mut helpers,
        )
        .map_err(|e| format!("in function `{shown}`: {e}"))?;
        lowered.push(Some(lowered_fn));
    }
    let (mut helper_functions, helper_names, helper_params, helper_rets) = helpers.finish();
    let data = module_ctx.data.into_inner();
    let public: HashSet<String> = (0..own_fns)
        .filter(|idx| is_entry(*idx))
        .map(|idx| fns[idx].0.clone())
        .collect();

    // Which functions reach static data, through the calls they make.
    let callees_of = |f: &LoweredFn| -> Vec<usize> {
        let instrs = f.func.blocks.iter().flat_map(|b| &b.instrs);
        instrs
            .filter_map(|i| match i {
                InstrV2::Call { callee, .. } => Some(*callee as usize),
                _ => None,
            })
            .collect()
    };
    let mut reaches_data: Vec<bool> =
        lowered.iter().map(|f| f.as_ref().is_some_and(|f| f.uses_data)).collect();
    loop {
        let mut changed = false;
        for idx in 0..lowered.len() {
            let Some(f) = &lowered[idx] else { continue };
            let reaches = |c: usize| reaches_data.get(c).copied().unwrap_or(false);
            if !reaches_data[idx] && callees_of(f).into_iter().any(reaches) {
                reaches_data[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // After the functions of `fns` and the helpers: the function that writes the data, then
    // the bodies of the public functions that call it first.
    let data_init = (!data.is_empty()).then(|| (fns.len() + helper_functions.len()) as u32);
    let mut moved: Vec<(String, LoweredFn)> = Vec::new();
    for idx in 0..own_fns {
        let (inner, stack) = match wrapped[idx] {
            Some(inner) => (inner as usize, Some(stack_top)),
            None if reaches_data[idx] && is_entry(idx) => {
                // Calls inside the module go to the body, not through the wrapper.
                let body_idx = fns.len() + helper_functions.len() + 1 + moved.len();
                let inside = lowered.iter_mut().flatten().map(|f| &mut f.func);
                let in_moved = moved.iter_mut().map(|(_, f)| &mut f.func);
                for f in inside.chain(in_moved).chain(&mut helper_functions) {
                    for instr in f.blocks.iter_mut().flat_map(|b| &mut b.instrs) {
                        if let InstrV2::Call { callee, .. } = instr {
                            if *callee as usize == idx {
                                *callee = body_idx as u32;
                            }
                        }
                    }
                }
                let mut body = lowered[idx].take().expect("lowered above");
                let name = format!("{}.body", fns[idx].0);
                body.func.name = name.as_bytes().to_vec();
                let wrapper = entry_wrapper(&fns[idx].0, body_idx as u32, &body, None, data_init);
                moved.push((name, body));
                lowered[idx] = Some(wrapper);
                continue;
            }
            None => continue,
        };
        let inner_fn = lowered[inner].as_ref().expect("lowered above");
        if inner_fn.stack_args > 0 {
            return Err(format!(
                "public function `{}` takes more argument words than the {MAX_PARAM_WORDS} \
                 a call from outside the module can pass",
                fns[idx].1
            ));
        }
        let init = data_init.filter(|_| reaches_data[inner]);
        lowered[idx] = Some(entry_wrapper(
            &fns[idx].0,
            inner as u32,
            inner_fn,
            stack,
            init,
        ));
    }

    let mut functions = Vec::with_capacity(fns.len());
    let mut func_names = Vec::with_capacity(fns.len());
    let mut func_param_types = Vec::with_capacity(fns.len());
    let mut func_ret_types = Vec::with_capacity(fns.len());
    let mut can_read_data: Vec<bool> = Vec::with_capacity(fns.len());
    let mut uses_linear_mem = !data.is_empty();
    let named = fns.iter().map(|(name, _, _)| name.clone());
    let mut stack: Vec<frame::StackInfo> = Vec::with_capacity(fns.len());
    let mut push = |name: String, lowered_fn: LoweredFn| {
        uses_linear_mem |= lowered_fn.uses_linear_mem;
        functions.push(lowered_fn.func);
        stack.push(lowered_fn.stack);
        func_names.push(name);
        func_param_types.push(lowered_fn.param_tys);
        func_ret_types.push(lowered_fn.ret_ty);
    };
    for (idx, (lowered_fn, name)) in lowered.into_iter().zip(named).enumerate() {
        let origin = wrapped
            .get(idx)
            .copied()
            .flatten()
            .map_or(idx, |inner| inner as usize);
        can_read_data.push(reaches_data[origin]);
        push(name, lowered_fn.expect("every function lowered"));
    }
    // Of the generated functions, those that call through a pointer take the stack
    // pointer first, for the function they call.
    let passes_sp = |name: &String| {
        let kind = name.strip_prefix("magnetite.internal.");
        kind.is_some_and(|kind| kind.starts_with("call.") || kind.starts_with("method."))
    };
    for (helper, name) in helper_functions.iter().zip(&helper_names) {
        let root = passes_sp(name).then(|| helper.blocks[0].params[0]);
        stack.push(frame::StackInfo {
            root,
            ..Default::default()
        });
    }
    can_read_data.extend(std::iter::repeat_n(false, helper_functions.len()));
    functions.extend(helper_functions);
    func_names.extend(helper_names);
    func_param_types.extend(helper_params);
    func_ret_types.extend(helper_rets);
    if data_init.is_some() {
        let init = data.init_fn();
        func_names.push(String::from_utf8_lossy(&init.name).into_owned());
        func_param_types.push(Vec::new());
        func_ret_types.push(init.ret_ty);
        functions.push(init);
        stack.push(frame::StackInfo::default());
        can_read_data.push(false);
    }
    for (name, body) in moved {
        functions.push(body.func);
        stack.push(body.stack);
        func_names.push(name);
        func_param_types.push(body.param_tys);
        func_ret_types.push(body.ret_ty);
        can_read_data.push(true);
    }

    // A function seen from outside the module stays, whatever becomes of the calls of it.
    let kept_of = |names: &[String]| {
        let mut kept: Vec<bool> = names.iter().map(|name| public.contains(name)).collect();
        if !kept.contains(&true) {
            kept[0] = true;
        }
        kept
    };
    let helpers_of = |names: &[String]| -> Vec<Option<helper::Helper>> {
        let named = |name: &String| crate::arith_helpers::named(name.as_bytes());
        names.iter().map(named).collect()
    };
    let no_data = StaticData::new(0);
    // The arithmetic helpers stay calls until the constants that reach them are known: a
    // call one settles is then no call (`helper`), and the others take the body in after.
    for helpers_too in [false, true] {
        let helpers = helpers_of(&func_names);
        let may: Vec<bool> = helpers.iter().map(|h| h.is_some() == helpers_too).collect();
        let kept = kept_of(&func_names);
        let policy = inline::Policy::Sized;
        let dropped = inline::inline_calls(&mut functions, &mut stack, &kept, &may, policy);
        inline::drop_functions(
            &dropped,
            &mut functions,
            &mut stack,
            &mut func_names,
            &mut func_param_types,
            &mut func_ret_types,
        );
        let mut gone = dropped.iter();
        can_read_data.retain(|_| !*gone.next().unwrap());
        if !helpers_too {
            // What counts a loop's rounds may be in the frame until the frame pass has it
            // in a value, and an array stays in the frame until the loop over it is
            // written out.
            for _ in 0..UNROLL_ROUNDS {
                let mut written = false;
                let helpers = helpers_of(&func_names);
                for ((f, info), &reads_data) in
                    functions.iter_mut().zip(&mut stack).zip(&can_read_data)
                {
                    let fn_data = if reads_data { &data } else { &no_data };
                    // A loop is written out where one way leads into it: the branches
                    // before it that can only go one way go first.
                    let sps: Vec<u32> = info.root.iter().chain(&info.taken).copied().collect();
                    prune::drop_unread_with_stack(f, info);
                    for _ in 0..KNOWN_ROUNDS {
                        if !known::settle(f, &helpers, &sps, fn_data) {
                            break;
                        }
                        prune::drop_unread_with_stack(f, info);
                        inline::join_blocks(f, info);
                    }
                    written |= unroll::write_out_loops(f, info);
                }
                frame::keep_frames_in_values(&mut functions, &stack);
                if !written {
                    break;
                }
            }
        }
        let helpers = helpers_of(&func_names);
        for (f, &reads_data) in functions.iter_mut().zip(&can_read_data) {
            let fn_data = if reads_data { &data } else { &no_data };
            prune::drop_unread(f);
            // A branch that went leaves less to know against in the blocks after it.
            for _ in 0..KNOWN_ROUNDS {
                if !known::settle(f, &helpers, &[], fn_data) {
                    break;
                }
                prune::drop_unread(f);
                inline::join_blocks(f, &mut frame::StackInfo::default());
            }
            // `frame` knows the sum that indexes an array as the lowering wrote it, and
            // `local` moves constants out from under one: no `frame` comes after this.
            local::share(f);
            prune::drop_unread(f);
        }
    }
    for f in &mut functions {
        if carry::hand_on(f) {
            prune::drop_unread(f);
        }
        // A condition the last round stopped testing may have been all that read another.
        while branch::test_values(f) {
            prune::drop_unread(f);
        }
    }
    let traps = |f: &FunctionV2| f.blocks.iter().any(|b| matches!(b.term, TermV2::Trap));
    let uses_trap = functions.iter().any(traps);

    let any_entry_returns_ptr = (0..own_fns).filter(|&idx| is_entry(idx)).any(|idx| {
        let instance = fns[idx].2;
        let ret_ty = mono_in(
            tcx,
            instance,
            tcx.instance_mir(instance.def).local_decls[RETURN_PLACE].ty,
        );
        ty_contains_ptr(tcx, ret_ty)
    });

    // Memory the caller gave may be read by the caller, and a returned pointer may expose
    // static data outside the module.
    if caller_mem.is_none() && !data.is_empty() && !any_entry_returns_ptr {
        prune::drop_stores_never_loaded(&mut functions, (data.base(), data.end()));
    }

    // A module whose code reads and writes no memory is given none, and its functions then
    // neither take nor keep the memory's base.
    let accesses = |i: &InstrV2| matches!(i, InstrV2::Load { .. } | InstrV2::Store { .. });
    let touches_mem = functions
        .iter()
        .flat_map(|f| &f.blocks)
        .any(|b| b.instrs.iter().any(accesses));
    let mem_size = if !touches_mem && caller_mem.is_none() {
        0
    } else if !data.is_empty() {
        data.end()
    } else if uses_stack {
        stack_top
    } else if let Some(size) = caller_mem {
        size
    } else if uses_linear_mem {
        DEFAULT_LINEAR_MEM_SIZE
    } else {
        0
    };

    let feature_flags = if uses_trap {
        MINI_IR_V2_FEATURE_TRAP
    } else {
        0
    };

    let module = ModuleV2 {
        version: MINI_IR_V2_VERSION,
        feature_flags,
        mem_size,
        entry_func: 0,
        functions,
    };

    if !validate_v2_module(&module) {
        return Err(
            "internal error: lowered MiniIR v2 module failed validate_v2_module".into(),
        );
    }

    Ok(LoweredCrate {
        module,
        func_names,
        func_param_types,
        func_ret_types,
    })
}

/// The function called `name` from outside the module: it calls function `inner`, which
/// takes the stack pointer first, with the top of the stack.
fn entry_wrapper(
    name: &str,
    inner: u32,
    inner_fn: &LoweredFn,
    stack_top: Option<u32>,
    data_init: Option<u32>,
) -> LoweredFn {
    let param_tys: Vec<IntTy> = inner_fn.param_tys[usize::from(stack_top.is_some())..].to_vec();
    let n = param_tys.len() as u32;
    let mut value_types = param_tys.clone();
    let mut instrs = Vec::new();
    let mut value = |ty: IntTy| {
        value_types.push(ty);
        value_types.len() as u32 - 1
    };
    if let Some(callee) = data_init {
        instrs.push(InstrV2::Call {
            dst: value(IntTy::U32),
            callee,
            args: Vec::new(),
        });
    }
    let mut args = Vec::new();
    let mut stack = frame::StackInfo::default();
    if let Some(top) = stack_top {
        let dst = value(IntTy::U32);
        instrs.push(InstrV2::Const {
            dst,
            ty: IntTy::U32,
            val: u64::from(top),
        });
        args.push(dst);
        stack.root = Some(dst);
    }
    args.extend(0..n);
    let result = value(inner_fn.ret_ty);
    instrs.push(InstrV2::Call {
        dst: result,
        callee: inner,
        args,
    });
    let block = BlockV2 {
        params: (0..n).collect(),
        instrs,
        term: TermV2::Return { val: result },
    };
    LoweredFn {
        func: FunctionV2 {
            name: name.as_bytes().to_vec(),
            value_types,
            param_count: n,
            ret_ty: inner_fn.ret_ty,
            blocks: vec![block],
        },
        param_tys,
        ret_ty: inner_fn.ret_ty,
        stack_args: 0,
        uses_data: false,
        uses_linear_mem: true,
        stack,
    }
}

/// What a MIR `Call` terminator invokes.
enum Callee<'tcx> {
    /// A function of the module.
    Function(Instance<'tcx>),
    /// A compiler intrinsic lowered in place by `eval_intrinsic`.
    Intrinsic(String),
    /// A `core` method lowered in place by `eval_core_call`.
    Core(RecognizedIntrinsic),
    /// An entry to the panic machinery, which never returns: a trap.
    Panic,
    /// The function a function pointer holds the number of.
    Pointer,
    /// The function in slot `slot` of the vtable of the first argument, a trait object of
    /// trait `of`.
    Virtual { of: Option<DefId>, slot: usize },
}

/// Intrinsics `eval_intrinsic` lowers in place.
const INLINE_INTRINSICS: &[&str] = &[
    "abort",
    "align_of_val",
    "assume",
    "bitreverse",
    "black_box",
    "bswap",
    "ctlz",
    "ctlz_nonzero",
    "ctpop",
    "cttz",
    "cttz_nonzero",
    "integer_max",
    "integer_min",
    "copy",
    "ptr_offset_from",
    "ptr_offset_from_unsigned",
    "rotate_left",
    "rotate_right",
    "saturating_add",
    "saturating_sub",
    "size_of_val",
    "typed_swap_nonoverlapping",
    "unreachable",
];

fn classify_callee<'tcx>(
    tcx: TyCtxt<'tcx>,
    func_ty: Ty<'tcx>,
    diverges: bool,
) -> Result<Callee<'tcx>, String> {
    let (def_id, args) = match *func_ty.kind() {
        TyKind::FnDef(def_id, args) => (def_id, args),
        TyKind::FnPtr(..) => return Ok(Callee::Pointer),
        _ => return Err(format!("unsupported call of a `{func_ty}`")),
    };
    let path = rustc_middle::ty::print::with_no_trimmed_paths!(tcx.def_path_str(def_id));
    if !def_id.is_local() {
        if let Some(intr) = recognize_core_call(tcx, def_id) {
            return Ok(Callee::Core(intr));
        }
    }
    let typing_env = ty::TypingEnv::fully_monomorphized();
    let unresolvable = || format!("unresolvable call to `{path}`");
    let args = args.no_bound_vars().ok_or_else(unresolvable)?;
    let Ok(Some(instance)) = Instance::try_resolve(tcx, typing_env, def_id, args) else {
        return Err(unresolvable());
    };
    match instance.def {
        InstanceKind::Intrinsic(intrinsic_id) => {
            let Some(intrinsic) = tcx.intrinsic(intrinsic_id) else {
                return Err(format!("unsupported intrinsic `{path}`"));
            };
            let ty::Intrinsic::Rustc(symbol) = intrinsic.name else {
                return Err(format!("unsupported intrinsic `{path}`"));
            };
            let name = symbol.as_str();
            if name == "const_eval_select" {
                // `const_eval_select(args, at_compile_time, at_run_time)` is a call of the
                // run-time function. Both function items are zero-sized, so the scalars of
                // the call's operands are exactly those of the `args` tuple.
                let TyKind::FnDef(rt_id, rt_args) = *instance.args.type_at(2).kind() else {
                    return Err("`const_eval_select` of a non-function".into());
                };
                let rt_args = rt_args.no_bound_vars().ok_or_else(unresolvable)?;
                return match Instance::try_resolve(tcx, typing_env, rt_id, rt_args) {
                    Ok(Some(rt)) => Ok(Callee::Function(rt)),
                    _ => Err(unresolvable()),
                };
            }
            if let Some(required) = ValidityRequirement::from_rustc_intrinsic(symbol) {
                // A check of the type alone: nothing where it holds, a panic where not.
                let ty = typing_env.as_query_input(instance.args.type_at(0));
                return match tcx.check_validity_requirement((required, ty)) {
                    Ok(true) => Ok(Callee::Intrinsic("assume".to_string())),
                    Ok(false) => Ok(Callee::Panic),
                    Err(_) => Err(format!("unsupported intrinsic `{name}`")),
                };
            }
            if INLINE_INTRINSICS.contains(&name) {
                Ok(Callee::Intrinsic(name.to_string()))
            } else if !intrinsic.must_be_overridden {
                // The intrinsic's fallback body in `core`.
                Ok(Callee::Function(Instance::new_raw(intrinsic_id, instance.args)))
            } else {
                Err(format!("unsupported intrinsic `{name}`"))
            }
        }
        InstanceKind::Virtual(_, slot) => match indirect::dyn_trait(instance.args.type_at(0)) {
            Some(of) => Ok(Callee::Virtual { of, slot }),
            None => Err(format!(
                "dynamic dispatch to `{path}` on what is no trait object"
            )),
        },
        InstanceKind::Item(item_id) => {
            let krate = tcx.crate_name(item_id.krate);
            if diverges && matches!(krate.as_str(), "core" | "alloc" | "std") {
                Ok(Callee::Panic)
            } else if tcx.is_mir_available(item_id) {
                Ok(Callee::Function(instance))
            } else {
                Err(format!("unsupported external call to `{path}`"))
            }
        }
        // Compiler-generated shims have MIR of their own.
        _ => Ok(Callee::Function(instance)),
    }
}

/// Recognize standard `core::num` wrapping methods and `core::ptr` read/write/offset calls
/// that may appear uninlined in MIR at `-C opt-level=0`.
#[derive(Clone, Copy, Debug)]
enum RecognizedIntrinsic {
    WrappingAdd,
    WrappingSub,
    WrappingMul,
    WrappingShl,
    WrappingShr,
    WrappingNeg,
    PtrRead,
    PtrWrite,
    PtrWrappingAdd,
    PtrWrappingSub,
}

fn ty_contains_ptr<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    fn visit<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, seen: &mut HashSet<Ty<'tcx>>) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        let typing_env = ty::TypingEnv::fully_monomorphized();
        match *ty.kind() {
            TyKind::RawPtr(..) | TyKind::Ref(..) => true,
            TyKind::Array(elem, _) | TyKind::Slice(elem) | TyKind::Pat(elem, _) => {
                visit(tcx, elem, seen)
            }
            TyKind::Tuple(fields) => fields.iter().any(|f| visit(tcx, f, seen)),
            TyKind::Closure(_, args) => args
                .as_closure()
                .upvar_tys()
                .iter()
                .any(|f| visit(tcx, f, seen)),
            TyKind::Adt(def, args) => def.all_fields().any(|f| {
                visit(
                    tcx,
                    tcx.normalize_erasing_regions(typing_env, f.ty(tcx, args)),
                    seen,
                )
            }),
            _ => false,
        }
    }
    visit(tcx, ty, &mut HashSet::new())
}

fn recognize_core_call<'tcx>(tcx: TyCtxt<'tcx>, def_id: DefId) -> Option<RecognizedIntrinsic> {
    if !matches!(tcx.crate_name(def_id.krate).as_str(), "core" | "std") {
        return None;
    }
    let path = rustc_middle::ty::print::with_no_trimmed_paths!(tcx.def_path_str(def_id));
    if path == "core::intrinsics::arith_offset" || path == "core::intrinsics::offset" {
        return Some(RecognizedIntrinsic::PtrWrappingAdd);
    }
    let is_ptr = path.contains("ptr::") || path.contains("*const") || path.contains("*mut");
    let is_num = path.contains("num::") || path.contains("<impl ");
    if path.ends_with("::wrapping_add") {
        if is_ptr {
            return Some(RecognizedIntrinsic::PtrWrappingAdd);
        }
        return is_num.then_some(RecognizedIntrinsic::WrappingAdd);
    }
    if path.ends_with("::wrapping_sub") {
        if is_ptr {
            return Some(RecognizedIntrinsic::PtrWrappingSub);
        }
        return is_num.then_some(RecognizedIntrinsic::WrappingSub);
    }
    if path.ends_with("::wrapping_mul") {
        return is_num.then_some(RecognizedIntrinsic::WrappingMul);
    }
    if path.ends_with("::wrapping_shl") {
        return is_num.then_some(RecognizedIntrinsic::WrappingShl);
    }
    if path.ends_with("::wrapping_shr") {
        return is_num.then_some(RecognizedIntrinsic::WrappingShr);
    }
    if path.ends_with("::wrapping_neg") {
        return is_num.then_some(RecognizedIntrinsic::WrappingNeg);
    }
    if path == "core::ptr::read"
        || path == "std::ptr::read"
        || path.ends_with("::const_ptr::<impl *const T>::read")
        || path.ends_with("::mut_ptr::<impl *mut T>::read")
        || (is_ptr && path.ends_with(">::read"))
    {
        return Some(RecognizedIntrinsic::PtrRead);
    }
    if path == "core::ptr::write"
        || path == "std::ptr::write"
        || path.ends_with("::mut_ptr::<impl *mut T>::write")
        || (is_ptr && path.ends_with(">::write"))
    {
        return Some(RecognizedIntrinsic::PtrWrite);
    }
    None
}

/// The non-cleanup blocks reachable from the start block, breadth first, taking no edge out
/// of a block in `stop`.
fn collect_reachable_blocks<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    stop: &BTreeSet<BasicBlock>,
) -> Vec<BasicBlock> {
    let mut visited: BTreeSet<BasicBlock> = BTreeSet::new();
    let mut order: Vec<BasicBlock> = Vec::new();
    let mut queue: VecDeque<BasicBlock> = VecDeque::new();
    visited.insert(START_BLOCK);
    queue.push_back(START_BLOCK);
    while let Some(bb) = queue.pop_front() {
        order.push(bb);
        if stop.contains(&bb) {
            continue;
        }
        for succ in non_cleanup_successors(tcx, body, bb) {
            if visited.insert(succ) {
                queue.push_back(succ);
            }
        }
    }
    order
}

/// The successor a `SwitchInt` on a runtime check always takes: whether the check is on is
/// a constant of the compilation session.
fn runtime_check_target<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, bb: BasicBlock) -> Option<BasicBlock> {
    let data = &body.basic_blocks[bb];
    let TerminatorKind::SwitchInt { discr, targets } = &data.terminator().kind else {
        return None;
    };
    let check = match discr {
        Operand::RuntimeChecks(check) => *check,
        Operand::Copy(place) | Operand::Move(place) => {
            let local = place.as_local()?;
            // The block's last assignment to the local decides what it holds.
            let assigned = data.statements.iter().rev().find_map(|stmt| match &stmt.kind {
                StatementKind::Assign(assign) if assign.0.local == local => Some(assign.as_ref()),
                _ => None,
            })?;
            match assigned {
                (to, Rvalue::Use(Operand::RuntimeChecks(check), _)) if to.as_local().is_some() => *check,
                _ => return None,
            }
        }
        Operand::Constant(_) => return None,
    };
    Some(targets.target_for_value(u128::from(check.value(tcx.sess))))
}

fn non_cleanup_successors<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    bb: BasicBlock,
) -> Vec<BasicBlock> {
    let term = body.basic_blocks[bb].terminator();
    let mut succs = Vec::new();
    if let Some(target) = runtime_check_target(tcx, body, bb) {
        return vec![target];
    }
    match &term.kind {
        TerminatorKind::Goto { target, .. } => succs.push(*target),
        TerminatorKind::SwitchInt { targets, .. } => {
            for (_, tgt) in targets.iter() {
                succs.push(tgt);
            }
            succs.push(targets.otherwise());
        }
        TerminatorKind::Call { target, .. } => {
            if let Some(t) = target {
                succs.push(*t);
            }
        }
        TerminatorKind::Drop { target, .. } => succs.push(*target),
        TerminatorKind::Assert { target, .. } => succs.push(*target),
        TerminatorKind::Return
        | TerminatorKind::Unreachable
        | TerminatorKind::UnwindResume
        | TerminatorKind::UnwindTerminate(_) => {}
        _ => {}
    }
    succs.retain(|&b| !body.basic_blocks[b].is_cleanup);
    succs
}

/// Whether `func_ty` is a function of the standard library.
fn is_std_fn<'tcx>(tcx: TyCtxt<'tcx>, func_ty: Ty<'tcx>) -> bool {
    match *func_ty.kind() {
        TyKind::FnDef(def_id, _) => {
            !def_id.is_local()
                && matches!(tcx.crate_name(def_id.krate).as_str(), "core" | "alloc" | "std")
        }
        _ => false,
    }
}

/// The blocks of `body` to lower, in order, and those among them from which every path ends
/// in a panic or in undefined behavior. Such a block is lowered to a bare trap and nothing
/// past it is lowered at all, so the code that only builds a panic message need not be
/// supported.
fn plan_blocks<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    body: &Body<'tcx>,
) -> (Vec<BasicBlock>, BTreeSet<BasicBlock>) {
    let all = collect_reachable_blocks(tcx, body, &BTreeSet::new());
    let mut doomed: BTreeSet<BasicBlock> = BTreeSet::new();
    loop {
        let mut changed = false;
        for &bb in all.iter().rev() {
            if doomed.contains(&bb) {
                continue;
            }
            let term = body.basic_blocks[bb].terminator();
            let ends_in_trap = match &term.kind {
                TerminatorKind::Unreachable => true,
                TerminatorKind::Call { func, target, .. } => {
                    let func_ty = mono_in(tcx, instance, func.ty(body, tcx));
                    match target {
                        None => matches!(classify_callee(tcx, func_ty, true), Ok(Callee::Panic)),
                        // Only the standard library is relied on to return from a call on
                        // the way to a panic.
                        Some(next) => doomed.contains(next) && is_std_fn(tcx, func_ty),
                    }
                }
                TerminatorKind::Goto { .. }
                | TerminatorKind::SwitchInt { .. }
                | TerminatorKind::Assert { .. }
                | TerminatorKind::Drop { .. } => {
                    let succs = non_cleanup_successors(tcx, body, bb);
                    !succs.is_empty() && succs.iter().all(|s| doomed.contains(s))
                }
                _ => false,
            };
            if ends_in_trap {
                doomed.insert(bb);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (collect_reachable_blocks(tcx, body, &doomed), doomed)
}

/// What the functions of a module know about each other.
struct ModuleCtx<'tcx> {
    funcs: HashMap<Instance<'tcx>, u32>,
    /// By function index: whether its first parameter is the stack pointer.
    takes_sp: Vec<bool>,
    /// The lowest address of the stack.
    stack_base: u32,
    /// The constants the functions lowered so far keep in linear memory.
    data: RefCell<StaticData>,
    /// The functions whose address is taken, and the vtables.
    numbers: FnNumbers<'tcx>,
    /// The function index of each dispatcher built so far, by name.
    dispatchers: RefCell<HashMap<String, u32>>,
}

struct FnLowerCtx<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    body: &'tcx Body<'tcx>,
    instance: Instance<'tcx>,
    module: &'a ModuleCtx<'tcx>,
    plan: &'a FramePlan<'tcx>,
    helpers: &'a mut ArithHelpers,
    shapes: HashMap<Local, Shape>,
    /// `Shape::leaves` of every local in `shapes`.
    leaves: HashMap<Local, Vec<ScalarInfo>>,
    /// Why each remaining local has no shape.
    unsupported: HashMap<Local, String>,
    value_types: Vec<IntTy>,
    /// By value: the constant it is, when a `Const` instruction defines it.
    consts: Vec<Option<u64>>,
    /// Holds the stack pointer the function was called with.
    sp_slot: LocalSlot,
    /// Holds the address the function stores a `RetAbi::Indirect` result at.
    ret_slot: LocalSlot,
    ret_abi: RetAbi,
    /// During the dry run that finds what a block reads: the slots read so far that the
    /// block had not assigned.
    dry: Option<BTreeSet<LocalSlot>>,
    /// The slots the block being lowered has assigned.
    defs: BTreeSet<LocalSlot>,
    bb_to_ir: HashMap<BasicBlock, u32>,
    /// By `MiniIR v2` block: the slots its parameters carry.
    block_param_slots: Vec<Vec<LocalSlot>>,
    /// Blocks with no MIR block of their own, numbered from `extra_base`.
    extra_blocks: Vec<BlockV2>,
    extra_base: u32,
    trap_block_idx: Option<u32>,
    uses_data: bool,
    uses_linear_mem: bool,
    /// The sums that index an array of known length.
    indexed: Vec<frame::Indexed>,
}

impl<'a, 'tcx> FnLowerCtx<'a, 'tcx> {
    fn mono<T: TypeFoldable<TyCtxt<'tcx>>>(&self, value: T) -> T {
        mono_in(self.tcx, self.instance, value)
    }

    fn alloc_val(&mut self, ty: IntTy) -> u32 {
        let id = self.value_types.len() as u32;
        self.value_types.push(ty);
        self.consts.push(None);
        id
    }

    fn emit_const(&mut self, instrs: &mut Vec<InstrV2>, ty: IntTy, val: u64) -> u32 {
        let dst = self.alloc_val(ty);
        let val = val & ty.mask();
        instrs.push(InstrV2::Const { dst, ty, val });
        self.consts[dst as usize] = Some(val);
        dst
    }

    fn emit_cast(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        src: u32,
        src_ty: IntTy,
        dst_ty: IntTy,
        signed_ext: bool,
    ) -> u32 {
        if src_ty == dst_ty {
            return src;
        }
        let op = if src_ty.bit_width() == dst_ty.bit_width() {
            CastOp::Bitcast
        } else if src_ty.bit_width() < dst_ty.bit_width() {
            if signed_ext {
                CastOp::SExt
            } else {
                CastOp::ZExt
            }
        } else {
            CastOp::Trunc
        };
        let dst = self.alloc_val(dst_ty);
        instrs.push(InstrV2::Cast {
            dst,
            op,
            src_ty,
            dst_ty,
            src,
        });
        dst
    }

    fn emit_binary(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        op: BinOpV2,
        op_ty: IntTy,
        lhs: u32,
        rhs: u32,
    ) -> u32 {
        let dst = self.alloc_val(op.result_ty(op_ty));
        instrs.push(InstrV2::Binary {
            dst,
            op,
            op_ty,
            lhs,
            rhs,
        });
        dst
    }

    /// Emit a call to a generated unsigned helper, reinterpreting both operands at
    /// the unsigned type of the same width first.
    fn emit_unsigned_arith(
        &mut self,
        kind: ArithKind,
        op_ty: IntTy,
        lhs: u32,
        rhs: u32,
        instrs: &mut Vec<InstrV2>,
    ) -> u32 {
        let unsigned_ty = unsigned_for(op_ty);
        let lhs = self.emit_cast(instrs, lhs, op_ty, unsigned_ty, false);
        let rhs = self.emit_cast(instrs, rhs, op_ty, unsigned_ty, false);
        let callee = self.helpers.get_or_insert(kind, op_ty.bit_width());
        let dst = self.alloc_val(unsigned_ty);
        instrs.push(InstrV2::Call {
            dst,
            callee,
            args: vec![lhs, rhs],
        });
        dst
    }

    fn emit_mul(
        &mut self,
        op_ty: IntTy,
        lhs: u32,
        rhs: u32,
        instrs: &mut Vec<InstrV2>,
    ) -> u32 {
        for (val, known) in [(lhs, rhs), (rhs, lhs)] {
            if let Some(factor) = self.consts[known as usize] {
                if let Some(product) = self.emit_mul_const(op_ty, val, factor, instrs) {
                    return product;
                }
            }
        }
        // Multiplication modulo 2^N has identical bit patterns for signed and
        // unsigned operands, so one unsigned helper serves both.
        let result = self.emit_unsigned_arith(ArithKind::Mul, op_ty, lhs, rhs, instrs);
        self.emit_cast(instrs, result, unsigned_for(op_ty), op_ty, false)
    }

    /// `val << by`, which is zero from the width of `ty` on.
    fn emit_shl_const(&mut self, instrs: &mut Vec<InstrV2>, ty: IntTy, val: u32, by: u32) -> u32 {
        if by >= ty.bit_width() {
            return self.emit_const(instrs, ty, 0);
        }
        self.emit_binary_const(instrs, BinOpV2::Shl, ty, val, u64::from(by))
    }

    /// `val * factor` as shifts, additions and subtractions, where few are needed.
    fn emit_mul_const(
        &mut self,
        op_ty: IntTy,
        val: u32,
        factor: u64,
        instrs: &mut Vec<InstrV2>,
    ) -> Option<u32> {
        let ty = unsigned_for(op_ty);
        let factor = factor & ty.mask();
        if factor == 0 {
            return Some(self.emit_const(instrs, op_ty, 0));
        }
        let steps = const_arith::mul_chain(factor, ty.bit_width());
        if ty.is_64() && const_arith::mul_cost(&steps) > MAX_WIDE_MUL_STEPS {
            return None;
        }
        let val = self.emit_cast(instrs, val, op_ty, ty, false);
        let mut product = val;
        for step in steps {
            product = match step {
                MulStep::Shl(k) => self.emit_shl_const(instrs, ty, product, k),
                MulStep::AddX => self.emit_binary(instrs, BinOpV2::Add, ty, product, val),
                MulStep::SubX => self.emit_binary(instrs, BinOpV2::Sub, ty, product, val),
                MulStep::AddShl(k) => {
                    let shifted = self.emit_shl_const(instrs, ty, product, k);
                    self.emit_binary(instrs, BinOpV2::Add, ty, product, shifted)
                }
                MulStep::ShlSub(k) => {
                    let shifted = self.emit_shl_const(instrs, ty, product, k);
                    self.emit_binary(instrs, BinOpV2::Sub, ty, shifted, product)
                }
                MulStep::XSub => self.emit_binary(instrs, BinOpV2::Sub, ty, val, product),
                MulStep::Neg => {
                    let zero = self.emit_const(instrs, ty, 0);
                    self.emit_binary(instrs, BinOpV2::Sub, ty, zero, product)
                }
            };
        }
        Some(self.emit_cast(instrs, product, ty, op_ty, false))
    }

    /// `lhs / divisor` or `lhs % divisor` of the unsigned `ty` without a division, where
    /// `const_arith` has a program for it.
    fn emit_div_rem_const(
        &mut self,
        remainder: bool,
        ty: IntTy,
        lhs: u32,
        divisor: u64,
        instrs: &mut Vec<InstrV2>,
    ) -> Option<u32> {
        if ty.is_64() || divisor == 0 {
            return None;
        }
        let program = const_arith::div_program(divisor as u32, ty.bit_width(), remainder)?;
        let word = IntTy::U32;
        let mut values = vec![self.emit_cast(instrs, lhs, ty, word, false)];
        for op in &program.ops {
            use const_arith::Op;
            let mut binary = |this: &mut Self, op, a: usize, b: usize| {
                this.emit_binary(instrs, op, word, values[a], values[b])
            };
            let value = match *op {
                Op::Add(a, b) => binary(self, BinOpV2::Add, a, b),
                Op::Sub(a, b) => binary(self, BinOpV2::Sub, a, b),
                Op::And(a, b) => binary(self, BinOpV2::And, a, b),
                Op::GeU(a, b) => binary(self, BinOpV2::GeU, a, b),
                Op::Const(c) => self.emit_const(instrs, word, u64::from(c)),
                Op::Shl(a, k) => self.emit_shl_const(instrs, word, values[a], k),
                Op::Shr(a, k) => {
                    self.emit_binary_const(instrs, BinOpV2::ShrU, word, values[a], u64::from(k))
                }
            };
            values.push(value);
        }
        Some(self.emit_cast(instrs, values[program.result], word, ty, false))
    }

    /// `lhs / 2^shift` or `lhs % 2^shift`, for a `2^shift` that `op_ty` holds as a positive
    /// value.
    fn emit_div_rem_pow2(
        &mut self,
        remainder: bool,
        op_ty: IntTy,
        lhs: u32,
        shift: u64,
        instrs: &mut Vec<InstrV2>,
    ) -> u32 {
        let low_bits = (1u64 << shift) - 1;
        if shift == 0 {
            return match remainder {
                true => self.emit_const(instrs, op_ty, 0),
                false => lhs,
            };
        }
        if !op_ty.is_signed() {
            return if remainder {
                self.emit_binary_const(instrs, BinOpV2::And, op_ty, lhs, low_bits)
            } else {
                self.emit_binary_const(instrs, BinOpV2::ShrU, op_ty, lhs, shift)
            };
        }
        // Truncation rounds toward zero and a shift rounds down: a negative dividend is
        // first raised by `2^shift - 1`.
        let bits = u64::from(op_ty.bit_width());
        let sign = self.emit_binary_const(instrs, BinOpV2::ShrS, op_ty, lhs, bits - 1);
        let raise = self.emit_binary_const(instrs, BinOpV2::ShrU, op_ty, sign, bits - shift);
        let raised = self.emit_binary(instrs, BinOpV2::Add, op_ty, lhs, raise);
        if remainder {
            let whole = self.emit_binary_const(instrs, BinOpV2::And, op_ty, raised, !low_bits);
            self.emit_binary(instrs, BinOpV2::Sub, op_ty, lhs, whole)
        } else {
            self.emit_binary_const(instrs, BinOpV2::ShrS, op_ty, raised, shift)
        }
    }

    fn emit_div_rem(
        &mut self,
        remainder: bool,
        op_ty: IntTy,
        lhs: u32,
        rhs: u32,
        instrs: &mut Vec<InstrV2>,
    ) -> u32 {
        if let Some(divisor) = self.consts[rhs as usize].filter(|d| d.is_power_of_two()) {
            // The top bit alone is the least value of a signed type, not a power of two.
            let shift = u64::from(divisor.trailing_zeros());
            if !op_ty.is_signed() || shift + 1 < u64::from(op_ty.bit_width()) {
                return self.emit_div_rem_pow2(remainder, op_ty, lhs, shift, instrs);
            }
        }
        let kind = if remainder {
            ArithKind::URem
        } else {
            ArithKind::UDiv
        };
        let known = self.consts[rhs as usize];
        if !op_ty.is_signed() {
            let inline =
                known.and_then(|d| self.emit_div_rem_const(remainder, op_ty, lhs, d, instrs));
            return match inline {
                Some(result) => result,
                None => self.emit_unsigned_arith(kind, op_ty, lhs, rhs, instrs),
            };
        }
        // `neg_x` is either zero or all-one bits at `op_ty`.
        let top_shift = self.emit_const(instrs, op_ty, op_ty.bit_width() as u64 - 1);
        let neg_lhs = self.emit_binary(instrs, BinOpV2::ShrS, op_ty, lhs, top_shift);
        if let Some(divisor) = known.filter(|_| !op_ty.is_64()) {
            // The same on magnitudes, with the sign put back: the quotient is negative
            // where the signs differ, and the remainder where the dividend is.
            let unsigned_ty = unsigned_for(op_ty);
            let negative = divisor >> (op_ty.bit_width() - 1) != 0;
            let magnitude = match negative {
                true => divisor.wrapping_neg() & op_ty.mask(),
                false => divisor,
            };
            let abs_lhs = self.emit_binary(instrs, BinOpV2::Xor, op_ty, lhs, neg_lhs);
            let abs_lhs = self.emit_binary(instrs, BinOpV2::Sub, op_ty, abs_lhs, neg_lhs);
            let abs_lhs = self.emit_cast(instrs, abs_lhs, op_ty, unsigned_ty, false);
            let inline =
                self.emit_div_rem_const(remainder, unsigned_ty, abs_lhs, magnitude, instrs);
            if let Some(result) = inline {
                let result = self.emit_cast(instrs, result, unsigned_ty, op_ty, false);
                let mask = match negative && !remainder {
                    true => self.emit_binary_const(instrs, BinOpV2::Xor, op_ty, neg_lhs, u64::MAX),
                    false => neg_lhs,
                };
                let flipped = self.emit_binary(instrs, BinOpV2::Xor, op_ty, result, mask);
                return self.emit_binary(instrs, BinOpV2::Sub, op_ty, flipped, mask);
            }
        }
        let neg_rhs = self.emit_binary(instrs, BinOpV2::ShrS, op_ty, rhs, top_shift);
        // `abs(x) = (x ^ neg_x) - neg_x`, including `INT_MIN`.
        let abs_lhs = self.emit_binary(instrs, BinOpV2::Xor, op_ty, lhs, neg_lhs);
        let abs_lhs = self.emit_binary(instrs, BinOpV2::Sub, op_ty, abs_lhs, neg_lhs);
        let abs_rhs = self.emit_binary(instrs, BinOpV2::Xor, op_ty, rhs, neg_rhs);
        let abs_rhs = self.emit_binary(instrs, BinOpV2::Sub, op_ty, abs_rhs, neg_rhs);
        let unsigned_result = self.emit_unsigned_arith(kind, op_ty, abs_lhs, abs_rhs, instrs);
        let signed_result =
            self.emit_cast(instrs, unsigned_result, unsigned_for(op_ty), op_ty, false);
        // Truncating division truncates toward zero, so the quotient is negative iff
        // the operand signs differ; the remainder sign follows the dividend.
        let mask = if remainder {
            neg_lhs
        } else {
            self.emit_binary(instrs, BinOpV2::Xor, op_ty, neg_lhs, neg_rhs)
        };
        let flipped = self.emit_binary(instrs, BinOpV2::Xor, op_ty, signed_result, mask);
        self.emit_binary(instrs, BinOpV2::Sub, op_ty, flipped, mask)
    }

    fn emit_binary_const(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        op: BinOpV2,
        op_ty: IntTy,
        lhs: u32,
        rhs: u64,
    ) -> u32 {
        let rhs = self.emit_const(instrs, op_ty, rhs);
        self.emit_binary(instrs, op, op_ty, lhs, rhs)
    }

    /// Convert a value of scalar `info` to `to`, sign-extending signed integers.
    fn coerce(&mut self, instrs: &mut Vec<InstrV2>, val: u32, info: ScalarInfo, to: IntTy) -> u32 {
        let signed_ext = !info.is_bool && info.ir_ty.is_signed();
        self.emit_cast(instrs, val, info.ir_ty, to, signed_ext)
    }

    fn slot_info(&self, slot: LocalSlot) -> Result<ScalarInfo, String> {
        if let Some(why) = self.unsupported.get(&slot.local) {
            return Err(format!("local {:?}: {why}", slot.local));
        }
        self.leaves
            .get(&slot.local)
            .and_then(|leaves| leaves.get(slot.leaf as usize))
            .copied()
            .ok_or_else(|| format!("internal error: local {:?} has no leaf {}", slot.local, slot.leaf))
    }

    fn read_slot(
        &mut self,
        slot: LocalSlot,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(u32, ScalarInfo), String> {
        let info = self.slot_info(slot)?;
        if slot.local != self.sp_slot.local {
            self.note_read(slot.local)?;
        }
        let val = match env.get(&slot) {
            Some(&v) => v,
            None => {
                if let Some(read) = &mut self.dry {
                    read.insert(slot);
                } else if slot == self.sp_slot {
                    return Err("internal error: no stack pointer in this function".into());
                }
                // A local read before it is assigned holds an arbitrary value.
                self.emit_const(instrs, info.ir_ty, 0)
            }
        };
        Ok((val, info))
    }

    fn eval_place_leaves(
        &mut self,
        place: &Place<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        match self.place(place, env, instrs)? {
            PlaceRef::Leaves { first, shape } => slots_of(first, shape.leaf_count())
                .map(|slot| self.read_slot(slot, env, instrs))
                .collect(),
            PlaceRef::Mem { addr, ty, .. } => self.load_ty(instrs, addr, ty),
        }
    }

    fn zero_leaves(
        &mut self,
        shapes: &[Shape],
        instrs: &mut Vec<InstrV2>,
        out: &mut Vec<(u32, ScalarInfo)>,
    ) {
        for info in shapes.iter().flat_map(Shape::leaves) {
            out.push((self.emit_const(instrs, info.ir_ty, 0), info));
        }
    }

    /// The leaves of constant `val` of type `ty`, whose shape is `shape`.
    /// The address of allocation `id` in the module's static data.
    fn static_address(&mut self, id: mir::interpret::AllocId) -> Result<u32, String> {
        self.uses_data = true;
        self.module
            .data
            .borrow_mut()
            .address(self.tcx, &self.module.numbers, id)
    }

    /// What a pointer to allocation `id` holds: its address in the static data, or the
    /// number of a function or of a vtable.
    fn pointer_to(&mut self, id: mir::interpret::AllocId) -> Result<u32, String> {
        match self.module.numbers.number_of(self.tcx, id) {
            Some(number) => number,
            None => self.static_address(id),
        }
    }

    /// `len` bytes of allocation `id` from `offset`, as they are in linear memory.
    fn static_bytes(
        &mut self,
        id: mir::interpret::AllocId,
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>, String> {
        let (bytes, pointers) = self.module.data.borrow_mut().alloc_bytes(
            self.tcx,
            &self.module.numbers,
            id,
            offset,
            len,
        )?;
        self.uses_data |= pointers;
        Ok(bytes)
    }

    fn const_leaves(
        &mut self,
        val: ConstValue,
        ty: Ty<'tcx>,
        shape: &Shape,
        instrs: &mut Vec<InstrV2>,
        out: &mut Vec<(u32, ScalarInfo)>,
    ) -> Result<(), String> {
        let unreadable = || format!("could not evaluate MIR constant of type `{ty:?}`");
        if shape.leaf_count() == 0 {
            return Ok(());
        }
        if matches!(
            ty.kind(),
            TyKind::Ref(..) | TyKind::RawPtr(..) | TyKind::FnPtr(..)
        ) {
            // A pointer into an allocation, which joins the module's static data, or to a
            // function or a vtable, which is its number; or the pointer's own words, read
            // from the allocation that holds them.
            let words: Vec<u64> = match val {
                ConstValue::Scalar(mir::interpret::Scalar::Ptr(ptr, _)) => {
                    let (prov, offset) = ptr.prov_and_relative_offset();
                    let base = self.pointer_to(prov.alloc_id())?;
                    vec![u64::from(base) + offset.bytes()]
                }
                ConstValue::Slice { alloc_id, meta } => {
                    vec![u64::from(self.static_address(alloc_id)?), meta]
                }
                ConstValue::Indirect { alloc_id, offset } => {
                    let len = 4 * u64::from(shape.leaf_count());
                    self.static_bytes(alloc_id, offset.bytes(), len)?
                        .chunks(4)
                        .map(|w| u64::from(u32::from_le_bytes(w.try_into().unwrap())))
                        .collect()
                }
                // An address that is a plain integer.
                _ => Vec::new(),
            };
            if !words.is_empty() {
                for (word, info) in words.into_iter().zip(shape.leaves()) {
                    out.push((self.emit_const(instrs, info.ir_ty, word), info));
                }
                return Ok(());
            }
        }
        if let Shape::Scalar(info) = shape {
            let bits = mir::Const::Val(val, ty)
                .try_eval_bits(self.tcx, ty::TypingEnv::fully_monomorphized())
                .ok_or_else(unreadable)?;
            out.push((self.emit_const(instrs, info.ir_ty, bits as u64), *info));
            return Ok(());
        }
        if ty.is_union() {
            // Whatever the bytes are, the scalars are where the layout puts them.
            let size = mem::layout_of(self.tcx, ty)?.size;
            let bytes = self.value_bytes(val, size).ok_or_else(unreadable)?;
            return self.leaves_from_bytes(ty, &bytes, instrs, out);
        }
        let parts = self
            .tcx
            .try_destructure_mir_constant_for_user_output(val, ty)
            .ok_or_else(unreadable)?;
        let (active, fields): (usize, &[Shape]) = match shape {
            Shape::Struct(fields) => (0, fields),
            Shape::Enum { tag, variants } => {
                let v = parts.variant.ok_or_else(unreadable)?.as_usize();
                let discr = variants.get(v).ok_or_else(unreadable)?.discr;
                out.push((self.emit_const(instrs, *tag, discr), int_scalar_info(*tag)));
                for earlier in &variants[..v] {
                    self.zero_leaves(&earlier.fields, instrs, out);
                }
                (v, &variants[v].fields)
            }
            Shape::Scalar(_) => unreachable!(),
        };
        if parts.fields.len() != fields.len() {
            return Err(unreadable());
        }
        for (&(field_val, field_ty), field_shape) in parts.fields.iter().zip(fields) {
            self.const_leaves(field_val, field_ty, field_shape, instrs, out)?;
        }
        if let Shape::Enum { variants, .. } = shape {
            for later in &variants[active + 1..] {
                self.zero_leaves(&later.fields, instrs, out);
            }
        }
        Ok(())
    }

    fn eval_operand_leaves(
        &mut self,
        op: &Operand<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        match op {
            Operand::Copy(place) | Operand::Move(place) => {
                self.eval_place_leaves(place, env, instrs)
            }
            Operand::Constant(c) => {
                let konst = self.mono(c.const_);
                let ty = konst.ty();
                let typing_env = ty::TypingEnv::fully_monomorphized();
                let shape = lower_shape(self.tcx, ty)?;
                let mut out = Vec::new();
                let bits = match shape {
                    Shape::Scalar(_) => konst.try_eval_bits(self.tcx, typing_env),
                    _ => None,
                };
                if let (Shape::Scalar(info), Some(bits)) = (&shape, bits) {
                    out.push((self.emit_const(instrs, info.ir_ty, bits as u64), *info));
                } else if shape.leaf_count() > 0 {
                    let val = konst
                        .eval(self.tcx, typing_env, c.span)
                        .map_err(|_| format!("could not evaluate MIR constant `{c:?}`"))?;
                    self.const_leaves(val, ty, &shape, instrs, &mut out)?;
                }
                Ok(out)
            }
            Operand::RuntimeChecks(rc) => {
                let enabled = rc.value(self.tcx.sess);
                let v = self.emit_const(instrs, IntTy::U32, if enabled { 1 } else { 0 });
                Ok(vec![(v, bool_scalar_info())])
            }
        }
    }

    fn eval_operand(
        &mut self,
        op: &Operand<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(u32, ScalarInfo), String> {
        match self.eval_operand_leaves(op, env, instrs)?[..] {
            [scalar] => Ok(scalar),
            _ => Err(format!("operand `{op:?}` is not a scalar")),
        }
    }

    /// Assign `vals`, the leaves of a value, to `place`.
    fn assign_place(
        &mut self,
        place: &Place<'tcx>,
        vals: Vec<(u32, ScalarInfo)>,
        env: &mut HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(), String> {
        match self.place_mut(place, env, instrs)? {
            PlaceRef::Leaves { first, shape } => {
                self.assign_leaves(place, first, &shape, vals, env, instrs)
            }
            PlaceRef::Mem { addr, ty, .. } => self.store_ty(instrs, addr, ty, vals),
        }
    }

    /// Assign `vals` to the leaves of `shape` starting at `first`, which are `place`.
    fn assign_leaves(
        &mut self,
        place: &Place<'tcx>,
        first: LocalSlot,
        shape: &Shape,
        vals: Vec<(u32, ScalarInfo)>,
        env: &mut HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(), String> {
        let infos = shape.leaves();
        if vals.len() != infos.len() {
            return Err(format!(
                "{} scalars assigned to `{place:?}`, which holds {}",
                vals.len(),
                infos.len()
            ));
        }
        let slots = slots_of(first, infos.len() as u32);
        for (slot, ((val, info), dst)) in slots.zip(vals.into_iter().zip(infos)) {
            let val = self.coerce(instrs, val, info, dst.ir_ty);
            env.insert(slot, val);
            self.defs.insert(slot);
        }
        Ok(())
    }

    /// Pack the leaves of a result into the value the function returns.
    fn pack_ret(&mut self, abi: &RetAbi, vals: &[u32], instrs: &mut Vec<InstrV2>) -> u32 {
        match abi {
            RetAbi::Unit | RetAbi::Indirect(_) | RetAbi::Memory => {
                self.emit_const(instrs, IntTy::U32, 0)
            }
            RetAbi::Single(_) => vals[0],
            RetAbi::Packed(ty, leaves) => {
                let mut packed = None;
                let mut shift = 0u32;
                for (&val, info) in vals.iter().zip(leaves) {
                    let unsigned = unsigned_for(info.ir_ty);
                    let x = self.emit_cast(instrs, val, info.ir_ty, unsigned, false);
                    let mut x = self.emit_cast(instrs, x, unsigned, *ty, false);
                    if info.is_bool {
                        // The `bool` of a variant an enum is not in may hold, once loaded
                        // from memory, the bytes of the variant it is in.
                        x = self.emit_binary_const(instrs, BinOpV2::And, *ty, x, 1);
                    }
                    if shift > 0 {
                        x = self.emit_binary_const(instrs, BinOpV2::Shl, *ty, x, u64::from(shift));
                    }
                    packed = Some(match packed {
                        None => x,
                        Some(acc) => self.emit_binary(instrs, BinOpV2::Or, *ty, acc, x),
                    });
                    shift += RetAbi::leaf_bits(info);
                }
                packed.expect("a packed result has leaves")
            }
        }
    }

    /// The leaves of the result that a call returned as `packed`.
    fn unpack_ret(
        &mut self,
        abi: &RetAbi,
        packed: u32,
        instrs: &mut Vec<InstrV2>,
    ) -> Vec<(u32, ScalarInfo)> {
        match abi {
            RetAbi::Unit | RetAbi::Indirect(_) | RetAbi::Memory => Vec::new(),
            RetAbi::Single(info) => vec![(packed, *info)],
            RetAbi::Packed(ty, leaves) => {
                let mut out = Vec::with_capacity(leaves.len());
                let mut shift = 0u32;
                for info in leaves {
                    let x = if shift > 0 {
                        self.emit_binary_const(instrs, BinOpV2::ShrU, *ty, packed, u64::from(shift))
                    } else {
                        packed
                    };
                    let val = if info.is_bool {
                        let x = self.emit_cast(instrs, x, *ty, IntTy::U32, false);
                        self.emit_binary_const(instrs, BinOpV2::And, IntTy::U32, x, 1)
                    } else {
                        let unsigned = unsigned_for(info.ir_ty);
                        let x = self.emit_cast(instrs, x, *ty, unsigned, false);
                        self.emit_cast(instrs, x, unsigned, info.ir_ty, false)
                    };
                    out.push((val, *info));
                    shift += RetAbi::leaf_bits(info);
                }
                out
            }
        }
    }

    /// `lhs * rhs` at `op_ty`, and whether the whole product does not fit it.
    fn emit_mul_overflow(
        &mut self,
        op_ty: IntTy,
        lhs: u32,
        rhs: u32,
        instrs: &mut Vec<InstrV2>,
    ) -> (u32, u32) {
        let signed = op_ty.is_signed();
        let bits = op_ty.bit_width();
        let known = [(lhs, rhs), (rhs, lhs)]
            .into_iter()
            .find_map(|(val, factor)| Some((val, self.consts[factor as usize]?)));
        if let Some((val, factor)) = known {
            // The product by a known factor fits for a range of the other one.
            let res = self.emit_mul(op_ty, lhs, rhs, instrs);
            let (least, most) = const_arith::fitting_factors(bits, signed, factor);
            let (below, above) = match signed {
                true => (BinOpV2::LtS, BinOpV2::GtS),
                false => (BinOpV2::LtU, BinOpV2::GtU),
            };
            let below = self.emit_binary_const(instrs, below, op_ty, val, least);
            let above = self.emit_binary_const(instrs, above, op_ty, val, most);
            return (
                res,
                self.emit_binary(instrs, BinOpV2::Or, IntTy::U32, below, above),
            );
        }
        // Twice the width holds the whole product, which fits the width where narrowing
        // it and widening it again gives it back.
        let wide_ty = match (bits, signed) {
            (8 | 16, false) => Some(IntTy::U32),
            (8 | 16, true) => Some(IntTy::I32),
            _ => None,
        };
        if let Some(wide_ty) = wide_ty {
            let product = match signed {
                true => {
                    // The helper takes a step per bit of the smaller factor as an unsigned
                    // value, and a negative one is none: the magnitudes are multiplied.
                    let mut magnitude = |this: &mut Self, val: u32| {
                        let val = this.emit_cast(instrs, val, op_ty, wide_ty, true);
                        let sign = this.emit_binary_const(instrs, BinOpV2::ShrS, wide_ty, val, 31);
                        let flipped = this.emit_binary(instrs, BinOpV2::Xor, wide_ty, val, sign);
                        (
                            this.emit_binary(instrs, BinOpV2::Sub, wide_ty, flipped, sign),
                            sign,
                        )
                    };
                    let ((lhs, lhs_sign), (rhs, rhs_sign)) =
                        (magnitude(self, lhs), magnitude(self, rhs));
                    let product = self.emit_mul(wide_ty, lhs, rhs, instrs);
                    let sign = self.emit_binary(instrs, BinOpV2::Xor, wide_ty, lhs_sign, rhs_sign);
                    let flipped = self.emit_binary(instrs, BinOpV2::Xor, wide_ty, product, sign);
                    self.emit_binary(instrs, BinOpV2::Sub, wide_ty, flipped, sign)
                }
                false => {
                    let lhs = self.emit_cast(instrs, lhs, op_ty, wide_ty, false);
                    let rhs = self.emit_cast(instrs, rhs, op_ty, wide_ty, false);
                    self.emit_mul(wide_ty, lhs, rhs, instrs)
                }
            };
            let res = self.emit_cast(instrs, product, wide_ty, op_ty, false);
            let back = self.emit_cast(instrs, res, op_ty, wide_ty, signed);
            let ovf = self.emit_binary(instrs, BinOpV2::Ne, wide_ty, product, back);
            return (res, ovf);
        }
        if bits == 32 {
            return self.emit_mul_overflow_32(op_ty, lhs, rhs, instrs);
        }
        // The product divided by one factor is the other, unless it wrapped.
        let res = self.emit_mul(op_ty, lhs, rhs, instrs);
        let zero = self.emit_const(instrs, op_ty, 0);
        let a_is_zero = self.emit_binary(instrs, BinOpV2::Eq, op_ty, lhs, zero);
        let a_is_nz = self.emit_binary(instrs, BinOpV2::Ne, op_ty, lhs, zero);
        let a_is_zero_ty = self.emit_cast(instrs, a_is_zero, IntTy::U32, op_ty, false);
        let safe_a = self.emit_binary(instrs, BinOpV2::Or, op_ty, lhs, a_is_zero_ty);
        let q = self.emit_div_rem(false, op_ty, res, safe_a, instrs);
        let q_ne_b = self.emit_binary(instrs, BinOpV2::Ne, op_ty, q, rhs);
        let div_ovf = self.emit_binary(instrs, BinOpV2::And, IntTy::U32, a_is_nz, q_ne_b);
        if !signed {
            return (res, div_ovf);
        }
        let neg_one = self.emit_const(instrs, op_ty, op_ty.mask());
        let int_min = self.emit_const(instrs, op_ty, op_ty.sign_bit());
        let a_is_neg1 = self.emit_binary(instrs, BinOpV2::Eq, op_ty, lhs, neg_one);
        let b_is_min = self.emit_binary(instrs, BinOpV2::Eq, op_ty, rhs, int_min);
        let neg1_min = self.emit_binary(instrs, BinOpV2::And, IntTy::U32, a_is_neg1, b_is_min);
        (
            res,
            self.emit_binary(instrs, BinOpV2::Or, IntTy::U32, neg1_min, div_ovf),
        )
    }

    /// `emit_mul_overflow` of 32-bit factors neither of which is known, by the helper that
    /// follows the product past 32 bits.
    fn emit_mul_overflow_32(
        &mut self,
        op_ty: IntTy,
        lhs: u32,
        rhs: u32,
        instrs: &mut Vec<InstrV2>,
    ) -> (u32, u32) {
        let word = IntTy::U32;
        // A signed product is that of the magnitudes, with the sign put back.
        let mut magnitude = |this: &mut Self, val: u32| {
            if !op_ty.is_signed() {
                return (val, None);
            }
            let sign = this.emit_binary_const(instrs, BinOpV2::ShrS, op_ty, val, 31);
            let flipped = this.emit_binary(instrs, BinOpV2::Xor, op_ty, val, sign);
            let abs = this.emit_binary(instrs, BinOpV2::Sub, op_ty, flipped, sign);
            (this.emit_cast(instrs, abs, op_ty, word, false), Some(sign))
        };
        let ((lhs, lhs_sign), (rhs, rhs_sign)) = (magnitude(self, lhs), magnitude(self, rhs));
        let callee = self.helpers.get_or_insert(ArithKind::MulOverflow, 32);
        let packed = self.alloc_val(IntTy::U64);
        instrs.push(InstrV2::Call {
            dst: packed,
            callee,
            args: vec![lhs, rhs],
        });
        let product = self.emit_cast(instrs, packed, IntTy::U64, word, false);
        let high = self.emit_binary_const(instrs, BinOpV2::ShrU, IntTy::U64, packed, 32);
        let past = self.emit_cast(instrs, high, IntTy::U64, word, false);
        let (Some(lhs_sign), Some(rhs_sign)) = (lhs_sign, rhs_sign) else {
            return (product, past);
        };
        let sign = self.emit_binary(instrs, BinOpV2::Xor, op_ty, lhs_sign, rhs_sign);
        // The least value has a magnitude one above that of the greatest.
        let negative = self.emit_cast(instrs, sign, op_ty, word, false);
        let negative = self.emit_binary_const(instrs, BinOpV2::And, word, negative, 1);
        let limit = self.emit_const(instrs, word, op_ty.sign_bit() - 1);
        let limit = self.emit_binary(instrs, BinOpV2::Add, word, limit, negative);
        let above = self.emit_binary(instrs, BinOpV2::GtU, word, product, limit);
        let ovf = self.emit_binary(instrs, BinOpV2::Or, word, past, above);
        let product = self.emit_cast(instrs, product, word, op_ty, false);
        let flipped = self.emit_binary(instrs, BinOpV2::Xor, op_ty, product, sign);
        (
            self.emit_binary(instrs, BinOpV2::Sub, op_ty, flipped, sign),
            ovf,
        )
    }

    fn eval_binop_with_overflow(
        &mut self,
        op: BinOp,
        lhs_op: &Operand<'tcx>,
        rhs_op: &Operand<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(u32, u32, ScalarInfo), String> {
        let (lhs, linfo) = self.eval_operand(lhs_op, env, instrs)?;
        let (rhs, rinfo) = self.eval_operand(rhs_op, env, instrs)?;
        let op_ty = linfo.ir_ty;
        let rhs = if rinfo.ir_ty != op_ty {
            self.emit_cast(
                instrs,
                rhs,
                rinfo.ir_ty,
                op_ty,
                !rinfo.is_bool && rinfo.ir_ty.is_signed(),
            )
        } else {
            rhs
        };
        let signed = op_ty.is_signed();
        let (res, ovf) = match op {
            BinOp::AddWithOverflow => {
                let res = self.emit_binary(instrs, BinOpV2::Add, op_ty, lhs, rhs);
                let ovf = if signed {
                    let lx = self.emit_binary(instrs, BinOpV2::Xor, op_ty, lhs, res);
                    let rx = self.emit_binary(instrs, BinOpV2::Xor, op_ty, rhs, res);
                    let both = self.emit_binary(instrs, BinOpV2::And, op_ty, lx, rx);
                    let sh = self.emit_const(instrs, op_ty, op_ty.bit_width() as u64 - 1);
                    let bit = self.emit_binary(instrs, BinOpV2::ShrU, op_ty, both, sh);
                    self.emit_cast(instrs, bit, op_ty, IntTy::U32, false)
                } else {
                    self.emit_binary(instrs, BinOpV2::LtU, op_ty, res, lhs)
                };
                (res, ovf)
            }
            BinOp::SubWithOverflow => {
                let res = self.emit_binary(instrs, BinOpV2::Sub, op_ty, lhs, rhs);
                let ovf = if signed {
                    let ab = self.emit_binary(instrs, BinOpV2::Xor, op_ty, lhs, rhs);
                    let ar = self.emit_binary(instrs, BinOpV2::Xor, op_ty, lhs, res);
                    let both = self.emit_binary(instrs, BinOpV2::And, op_ty, ab, ar);
                    let sh = self.emit_const(instrs, op_ty, op_ty.bit_width() as u64 - 1);
                    let bit = self.emit_binary(instrs, BinOpV2::ShrU, op_ty, both, sh);
                    self.emit_cast(instrs, bit, op_ty, IntTy::U32, false)
                } else {
                    self.emit_binary(instrs, BinOpV2::LtU, op_ty, lhs, rhs)
                };
                (res, ovf)
            }
            BinOp::MulWithOverflow => self.emit_mul_overflow(op_ty, lhs, rhs, instrs),
            other => {
                return Err(format!(
                    "internal error: `{other:?}` is not a checked-overflow binary op"
                ));
            }
        };
        Ok((res, ovf, linfo))
    }

    fn eval_binop(
        &mut self,
        op: BinOp,
        lhs_op: &Operand<'tcx>,
        rhs_op: &Operand<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(u32, ScalarInfo), String> {
        let (lhs, linfo) = self.eval_operand(lhs_op, env, instrs)?;
        let (rhs, rinfo) = self.eval_operand(rhs_op, env, instrs)?;

        if matches!(op, BinOp::Offset) {
            let size = self.pointee_size(lhs_op)?;
            let signed = rinfo.ir_ty.is_signed();
            let count = self.emit_cast(instrs, rhs, rinfo.ir_ty, IntTy::U32, signed);
            let scaled = self.mul_const(instrs, count, size);
            let dst = self.emit_binary(instrs, BinOpV2::Add, IntTy::U32, lhs, scaled);
            return Ok((dst, linfo));
        }

        // `Mul`/`MulUnchecked` and `Div`/`Rem` are lowered into generated MiniIR v2
        // helper functions, so they pass through both verified gates unchanged.
        if matches!(op, BinOp::Mul | BinOp::MulUnchecked) {
            let op_ty = linfo.ir_ty;
            let rhs = if rinfo.ir_ty != op_ty {
                self.emit_cast(
                    instrs,
                    rhs,
                    rinfo.ir_ty,
                    op_ty,
                    !rinfo.is_bool && rinfo.ir_ty.is_signed(),
                )
            } else {
                rhs
            };
            let dst = self.emit_mul(op_ty, lhs, rhs, instrs);
            return Ok((dst, linfo));
        }
        if matches!(op, BinOp::Div | BinOp::Rem) {
            let op_ty = linfo.ir_ty;
            let rhs = if rinfo.ir_ty != op_ty {
                self.emit_cast(
                    instrs,
                    rhs,
                    rinfo.ir_ty,
                    op_ty,
                    !rinfo.is_bool && rinfo.ir_ty.is_signed(),
                )
            } else {
                rhs
            };
            let dst = self.emit_div_rem(op == BinOp::Rem, op_ty, lhs, rhs, instrs);
            return Ok((dst, linfo));
        }

        let op_ty = linfo.ir_ty;
        let signed = op_ty.is_signed();
        let (ir_op, rhs_val) = match op {
            BinOp::Add | BinOp::AddUnchecked => (BinOpV2::Add, rhs),
            BinOp::Sub | BinOp::SubUnchecked => (BinOpV2::Sub, rhs),
            BinOp::BitAnd => (BinOpV2::And, rhs),
            BinOp::BitOr => (BinOpV2::Or, rhs),
            BinOp::BitXor => (BinOpV2::Xor, rhs),
            BinOp::Shl | BinOp::ShlUnchecked => {
                // Rust allows heterogeneous shift count types; MiniIR v2 requires rhs_ty == op_ty.
                let r_cast = self.emit_cast(instrs, rhs, rinfo.ir_ty, op_ty, false);
                (BinOpV2::Shl, r_cast)
            }
            BinOp::Shr | BinOp::ShrUnchecked => {
                let r_cast = self.emit_cast(instrs, rhs, rinfo.ir_ty, op_ty, false);
                (if signed { BinOpV2::ShrS } else { BinOpV2::ShrU }, r_cast)
            }
            BinOp::Eq => (BinOpV2::Eq, rhs),
            BinOp::Ne => (BinOpV2::Ne, rhs),
            BinOp::Lt => (if signed { BinOpV2::LtS } else { BinOpV2::LtU }, rhs),
            BinOp::Le => (if signed { BinOpV2::LeS } else { BinOpV2::LeU }, rhs),
            BinOp::Gt => (if signed { BinOpV2::GtS } else { BinOpV2::GtU }, rhs),
            BinOp::Ge => (if signed { BinOpV2::GeS } else { BinOpV2::GeU }, rhs),
            other => {
                return Err(format!(
                    "unsupported MIR binary op `{other:?}` (compile with -C overflow-checks=off or use wrapping ops)"
                ));
            }
        };

        let rhs_coerced = if rinfo.ir_ty != op_ty && !matches!(ir_op, BinOpV2::Shl | BinOpV2::ShrU | BinOpV2::ShrS) {
            self.emit_cast(instrs, rhs_val, rinfo.ir_ty, op_ty, rinfo.ir_ty.is_signed())
        } else {
            rhs_val
        };

        let res_ty = ir_op.result_ty(op_ty);
        let dst = self.alloc_val(res_ty);
        instrs.push(InstrV2::Binary {
            dst,
            op: ir_op,
            op_ty,
            lhs,
            rhs: rhs_coerced,
        });
        let res_info = if ir_op.is_comparison() {
            bool_scalar_info()
        } else {
            linfo
        };
        Ok((dst, res_info))
    }

    fn eval_rvalue(
        &mut self,
        rv: &Rvalue<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(u32, ScalarInfo), String> {
        match rv {
            Rvalue::BinaryOp(op, pair) => {
                let (lhs, rhs) = pair.as_ref();
                self.eval_binop(*op, lhs, rhs, env, instrs)
            }
            Rvalue::UnaryOp(UnOp::Not, op) => {
                let (v, info) = self.eval_operand(op, env, instrs)?;
                let mask_val = if info.is_bool { 1 } else { info.ir_ty.mask() };
                Ok((self.emit_binary_const(instrs, BinOpV2::Xor, info.ir_ty, v, mask_val), info))
            }
            Rvalue::UnaryOp(UnOp::Neg, op) => {
                let (v, info) = self.eval_operand(op, env, instrs)?;
                let z = self.emit_const(instrs, info.ir_ty, 0);
                Ok((self.emit_binary(instrs, BinOpV2::Sub, info.ir_ty, z, v), info))
            }
            Rvalue::Cast(
                CastKind::IntToInt
                | CastKind::PointerExposeProvenance
                | CastKind::PointerWithExposedProvenance
                | CastKind::Subtype,
                op,
                dst_ty,
            ) => {
                let (v, src_info) = self.eval_operand(op, env, instrs)?;
                let dst_info = lower_scalar_ty(self.tcx, self.mono(*dst_ty))?;
                Ok((self.coerce(instrs, v, src_info, dst_info.ir_ty), dst_info))
            }
            other => Err(format!("unsupported MIR rvalue `{other:?}`")),
        }
    }

    /// The leaves of `rv`, assigned to a place of shape `dst`.
    fn eval_rvalue_leaves(
        &mut self,
        rv: &Rvalue<'tcx>,
        dst: &Shape,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        match rv {
            Rvalue::Use(op, _) => self.eval_operand_leaves(op, env, instrs),
            Rvalue::CopyForDeref(place) => self.eval_place_leaves(place, env, instrs),
            Rvalue::BinaryOp(op, pair) if is_overflow_binop(*op) => {
                let (lhs, rhs) = pair.as_ref();
                let (res, ovf, info) = self.eval_binop_with_overflow(*op, lhs, rhs, env, instrs)?;
                Ok(vec![(res, info), (ovf, bool_scalar_info())])
            }
            Rvalue::BinaryOp(BinOp::Cmp, pair) => {
                // `Ordering`: -1, 0 or 1 in its tag.
                let Shape::Enum { tag, .. } = dst else {
                    return Err(format!("unsupported MIR rvalue `{rv:?}`"));
                };
                let (lhs, rhs) = pair.as_ref();
                let (lhs, info) = self.eval_operand(lhs, env, instrs)?;
                let (rhs, _) = self.eval_operand(rhs, env, instrs)?;
                let (gt, lt) = if info.ir_ty.is_signed() {
                    (BinOpV2::GtS, BinOpV2::LtS)
                } else {
                    (BinOpV2::GtU, BinOpV2::LtU)
                };
                let gt = self.emit_binary(instrs, gt, info.ir_ty, lhs, rhs);
                let lt = self.emit_binary(instrs, lt, info.ir_ty, lhs, rhs);
                let diff = self.emit_binary(instrs, BinOpV2::Sub, IntTy::U32, gt, lt);
                let ord = self.emit_cast(instrs, diff, IntTy::U32, *tag, false);
                Ok(vec![(ord, int_scalar_info(*tag))])
            }
            Rvalue::Aggregate(kind, operands) => {
                let mut fields = Vec::new();
                for op in operands.iter() {
                    fields.extend(self.eval_operand_leaves(op, env, instrs)?);
                }
                match (&**kind, dst) {
                    (AggregateKind::Tuple | AggregateKind::Closure(..), Shape::Struct(_))
                    | (AggregateKind::Adt(_, _, _, _, None), Shape::Struct(_))
                    | (AggregateKind::RawPtr(..), _) => Ok(fields),
                    // A union: the field it is built from, and nothing in the others.
                    (AggregateKind::Adt(_, _, _, _, Some(active)), Shape::Struct(shapes)) => {
                        let mut out = Vec::new();
                        for (i, shape) in shapes.iter().enumerate() {
                            if i != active.as_usize() {
                                self.zero_leaves(std::slice::from_ref(shape), instrs, &mut out);
                            } else if fields.len() == shape.leaf_count() as usize {
                                out.append(&mut fields);
                            } else {
                                return Err(format!("unsupported MIR rvalue `{rv:?}`"));
                            }
                        }
                        Ok(out)
                    }
                    (AggregateKind::Adt(_, variant, _, _, None), Shape::Enum { tag, variants }) => {
                        let v = variant.as_usize();
                        let tag_val = self.emit_const(instrs, *tag, variants[v].discr);
                        let mut out = vec![(tag_val, int_scalar_info(*tag))];
                        for earlier in &variants[..v] {
                            self.zero_leaves(&earlier.fields, instrs, &mut out);
                        }
                        out.append(&mut fields);
                        for later in &variants[v + 1..] {
                            self.zero_leaves(&later.fields, instrs, &mut out);
                        }
                        Ok(out)
                    }
                    _ => Err(format!("unsupported MIR rvalue `{rv:?}`")),
                }
            }
            Rvalue::Ref(_, _, place) | Rvalue::RawPtr(_, place) => {
                let place_ref = if matches!(rv, Rvalue::RawPtr(..)) {
                    self.place_raw(place, env, instrs)?
                } else {
                    self.place(place, env, instrs)?
                };
                let PlaceRef::Mem { addr, ty, len } = place_ref else {
                    return Err(format!("internal error: `{place:?}` has no address"));
                };
                let word = int_scalar_info(IntTy::U32);
                let mut out = vec![(self.emit_addr(instrs, addr), word)];
                if has_metadata(self.tcx, ty) {
                    let len = len.ok_or_else(|| format!("no metadata for `{place:?}`"))?;
                    out.push((len, word));
                }
                Ok(out)
            }
            // The length of a slice; nothing for a pointer to a sized value.
            Rvalue::UnaryOp(UnOp::PtrMetadata, op) => {
                let ptr = self.eval_operand_leaves(op, env, instrs)?;
                Ok(ptr.into_iter().skip(1).collect())
            }
            Rvalue::Cast(CastKind::PointerCoercion(PointerCoercion::Unsize, _), op, to) => {
                let unsupported = || format!("unsupported MIR rvalue `{rv:?}`");
                let word = int_scalar_info(IntTy::U32);
                let from = self.pointee_ty(op)?;
                let to = self.mono(*to).builtin_deref(true).ok_or_else(unsupported)?;
                // What the two end in: the array that becomes a slice, or the type that
                // becomes a trait object.
                let typing_env = ty::TypingEnv::fully_monomorphized();
                let (from, to) = self
                    .tcx
                    .struct_lockstep_tails_for_codegen(from, to, typing_env);
                let mut out = self.eval_operand_leaves(op, env, instrs)?;
                if let (TyKind::Array(_, len), TyKind::Slice(_)) = (from.kind(), to.kind()) {
                    let len = len.try_to_target_usize(self.tcx).ok_or_else(unsupported)?;
                    out.push((self.emit_const(instrs, IntTy::U32, len), word));
                } else if let Some((vtable, _)) = indirect::vtable_for(self.tcx, from, to) {
                    let number = self.module.numbers.vtable_numbers.get(&vtable);
                    let number = number.ok_or("internal error: a vtable was not collected")?;
                    out.push((
                        self.emit_const(instrs, IntTy::U32, u64::from(*number)),
                        word,
                    ));
                } else {
                    // The same trait object under another type has the same vtable.
                    let same = indirect::dyn_trait(from).zip(indirect::dyn_trait(to));
                    if !same.is_some_and(|(from, to)| from == to) {
                        return Err(unsupported());
                    }
                }
                Ok(out)
            }
            Rvalue::Cast(
                CastKind::PointerCoercion(
                    coercion @ (PointerCoercion::ReifyFnPointer(_)
                    | PointerCoercion::ClosureFnPointer(_)),
                    _,
                ),
                op,
                _,
            ) => {
                let from = self.mono(op.ty(self.body, self.tcx));
                let number = indirect::reified(self.tcx, *coercion, from)
                    .and_then(|instance| self.module.numbers.numbers.get(&instance))
                    .ok_or_else(|| format!("unsupported MIR rvalue `{rv:?}`"))?;
                let number = self.emit_const(instrs, IntTy::U32, u64::from(*number));
                Ok(vec![(number, int_scalar_info(IntTy::U32))])
            }
            // A pointer to a function holds its number whatever its type says of it.
            Rvalue::Cast(
                CastKind::PointerCoercion(PointerCoercion::UnsafeFnPointer, _)
                | CastKind::FnPtrToPtr,
                op,
                _,
            ) => self.eval_operand_leaves(op, env, instrs),
            // To a pointer to a sized value, a slice pointer loses its length.
            Rvalue::Cast(CastKind::PtrToPtr, op, _) => {
                let mut out = self.eval_operand_leaves(op, env, instrs)?;
                out.truncate(dst.leaf_count() as usize);
                Ok(out)
            }
            Rvalue::Cast(CastKind::Transmute, op, dst_ty) => {
                let src_ty = self.mono(op.ty(self.body, self.tcx));
                let dst_ty = self.mono(*dst_ty);
                let Ok(src_shape) = lower_shape(self.tcx, src_ty) else {
                    return self.transmute_from_mem(op, dst_ty, env, instrs);
                };
                let vals = self.eval_operand_leaves(op, env, instrs)?;
                if let Ok(out) = self.transmute(instrs, &vals, src_ty, dst_ty) {
                    return Ok(out);
                }
                // A single-field wrapper of a scalar has that scalar's layout.
                let (src, to) = (src_shape.transparent_scalar(), dst.transparent_scalar());
                if let (Some(src), Some(to), [(val, _)]) = (src, to, &vals[..]) {
                    return Ok(vec![(self.coerce(instrs, *val, src, to.ir_ty), to)]);
                }
                self.transmute_through_scratch(vals, src_ty, dst_ty, env, instrs)
                    .map_err(|why| format!("unsupported MIR rvalue `{rv:?}`: {why}"))
            }
            Rvalue::Discriminant(place) => {
                let enum_ty = self.mono(place.ty(self.body, self.tcx).ty);
                let info = lower_scalar_ty(self.tcx, enum_ty.discriminant_ty(self.tcx))?;
                let (val, tag) = match self.place(place, env, instrs)? {
                    PlaceRef::Leaves {
                        first,
                        shape: Shape::Enum { tag, .. },
                    } => (self.read_slot(first, env, instrs)?.0, tag),
                    PlaceRef::Mem { addr, ty, .. } => self.load_tag(instrs, addr, ty)?,
                    _ => return Err(format!("discriminant of non-enum place `{place:?}`")),
                };
                Ok(vec![(self.emit_cast(instrs, val, tag, info.ir_ty, tag.is_signed()), info)])
            }
            _ => Ok(vec![self.eval_rvalue(rv, env, instrs)?]),
        }
    }

    /// Population count of `v`, of type `U32` or `U64`, as a `U32`.
    fn emit_ctpop(&mut self, instrs: &mut Vec<InstrV2>, v: u32, ty: IntTy) -> u32 {
        let every_byte = |byte: u64| byte.wrapping_mul(0x0101_0101_0101_0101) & ty.mask();
        // Sum adjacent bits, then pairs, then nibbles, into per-byte counts.
        let odd = self.emit_binary_const(instrs, BinOpV2::ShrU, ty, v, 1);
        let odd = self.emit_binary_const(instrs, BinOpV2::And, ty, odd, every_byte(0x55));
        let x = self.emit_binary(instrs, BinOpV2::Sub, ty, v, odd);
        let lo = self.emit_binary_const(instrs, BinOpV2::And, ty, x, every_byte(0x33));
        let hi = self.emit_binary_const(instrs, BinOpV2::ShrU, ty, x, 2);
        let hi = self.emit_binary_const(instrs, BinOpV2::And, ty, hi, every_byte(0x33));
        let x = self.emit_binary(instrs, BinOpV2::Add, ty, lo, hi);
        let hi = self.emit_binary_const(instrs, BinOpV2::ShrU, ty, x, 4);
        let x = self.emit_binary(instrs, BinOpV2::Add, ty, x, hi);
        let mut x = self.emit_binary_const(instrs, BinOpV2::And, ty, x, every_byte(0x0F));
        // Fold the byte counts into the low byte: the total is at most 64.
        let mut dist = 8;
        while dist < ty.bit_width() {
            let hi = self.emit_binary_const(instrs, BinOpV2::ShrU, ty, x, u64::from(dist));
            x = self.emit_binary(instrs, BinOpV2::Add, ty, x, hi);
            dist *= 2;
        }
        let x = self.emit_binary_const(instrs, BinOpV2::And, ty, x, 0x7F);
        self.emit_cast(instrs, x, ty, IntTy::U32, false)
    }

    /// Swap adjacent groups of bits of unsigned `v`, from halves down to groups of
    /// `smallest` bits: byte reversal for 8, bit reversal for 1.
    fn emit_swap_groups(
        &mut self,
        instrs: &mut Vec<InstrV2>,
        v: u32,
        ty: IntTy,
        smallest: u32,
    ) -> u32 {
        let width = ty.bit_width();
        let mut x = v;
        let mut group = width / 2;
        while group >= smallest {
            // Ones in every other group, starting with the lowest.
            let mut mask = 0u64;
            let mut pos = 0;
            while pos < width {
                mask |= ((1u64 << group) - 1) << pos;
                pos += 2 * group;
            }
            let lo = self.emit_binary_const(instrs, BinOpV2::And, ty, x, mask);
            let lo = self.emit_binary_const(instrs, BinOpV2::Shl, ty, lo, u64::from(group));
            let hi = self.emit_binary_const(instrs, BinOpV2::ShrU, ty, x, u64::from(group));
            let hi = self.emit_binary_const(instrs, BinOpV2::And, ty, hi, mask);
            x = self.emit_binary(instrs, BinOpV2::Or, ty, lo, hi);
            group /= 2;
        }
        x
    }

    /// Lower a call of compiler intrinsic `name` (one of `INLINE_INTRINSICS`) to the leaves
    /// of its result, or `None` when the call never returns.
    fn eval_intrinsic(
        &mut self,
        name: &str,
        args: &[&Operand<'tcx>],
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Option<Vec<(u32, ScalarInfo)>>, String> {
        match name {
            "abort" | "unreachable" => return Ok(None),
            "assume" => return Ok(Some(Vec::new())),
            "black_box" => return Ok(Some(self.eval_operand_leaves(args[0], env, instrs)?)),
            "copy" => {
                let (src, _) = self.eval_operand(args[0], env, instrs)?;
                let (dst, _) = self.eval_operand(args[1], env, instrs)?;
                let (count, _) = self.eval_operand(args[2], env, instrs)?;
                self.copy_values(instrs, dst, args[0], src, count, true)?;
                return Ok(Some(Vec::new()));
            }
            "size_of_val" | "align_of_val" => {
                let word = int_scalar_info(IntTy::U32);
                let ty = self.pointee_ty(args[0])?;
                let (elem, counted) = match *ty.kind() {
                    TyKind::Slice(elem) => (elem, true),
                    TyKind::Str => (self.tcx.types.u8, true),
                    _ => (ty, false),
                };
                let layout = mem::layout_of(self.tcx, elem)?;
                if !layout.is_sized() && name == "align_of_val" {
                    let tail = self
                        .tcx
                        .struct_tail_for_codegen(ty, ty::TypingEnv::fully_monomorphized());
                    if !matches!(tail.kind(), TyKind::Slice(_) | TyKind::Str) {
                        return Err(format!("align_of_val on unsized type `{ty}` is not supported"));
                    }
                }
                if !layout.is_sized() && name == "size_of_val" {
                    // What ends in a slice: as long as the slice makes it.
                    let [_, (len, _)] = self.eval_operand_leaves(args[0], env, instrs)?[..] else {
                        return Err(format!("no length for `{:?}`", args[0]));
                    };
                    let size = self.unsized_size(instrs, ty, len)?;
                    return Ok(Some(vec![(size, word)]));
                }
                let result = if name == "align_of_val" {
                    self.emit_const(instrs, IntTy::U32, layout.align.bytes())
                } else if counted {
                    let [_, (len, _)] = self.eval_operand_leaves(args[0], env, instrs)?[..] else {
                        return Err(format!("no length for `{:?}`", args[0]));
                    };
                    self.mul_const(instrs, len, layout.size.bytes())
                } else {
                    self.emit_const(instrs, IntTy::U32, layout.size.bytes())
                };
                return Ok(Some(vec![(result, word)]));
            }
            "typed_swap_nonoverlapping" => {
                let ty = self.pointee_ty(args[0])?;
                let (a, _) = self.eval_operand(args[0], env, instrs)?;
                let (b, _) = self.eval_operand(args[1], env, instrs)?;
                let a = MemAddr { base: a, offset: 0 };
                let b = MemAddr { base: b, offset: 0 };
                let first = self.load_ty(instrs, a, ty)?;
                let second = self.load_ty(instrs, b, ty)?;
                self.store_ty(instrs, a, ty, second)?;
                self.store_ty(instrs, b, ty, first)?;
                return Ok(Some(Vec::new()));
            }
            _ => {}
        }
        let (a, info) = self.eval_operand(args[0], env, instrs)?;
        let ty = info.ir_ty;
        let unsigned = unsigned_for(ty);
        let top_bit = u64::from(ty.bit_width()) - 1;
        let result = match name {
            "rotate_left" | "rotate_right" => {
                // Shift counts are taken modulo the width, so the two shifts of a rotation
                // by zero both leave the value unchanged.
                let (count, count_info) = self.eval_operand(args[1], env, instrs)?;
                let (count, rest) = if let Operand::Constant(c) = args[1] {
                    let width = u128::from(ty.bit_width());
                    let n = self
                        .mono(c.const_)
                        .try_eval_bits(self.tcx, ty::TypingEnv::fully_monomorphized())
                        .ok_or_else(|| format!("could not evaluate MIR constant `{c:?}`"))?
                        % width;
                    let rest = (width - n) % width;
                    (
                        self.emit_const(instrs, ty, n as u64),
                        self.emit_const(instrs, ty, rest as u64),
                    )
                } else {
                    let count = self.emit_cast(instrs, count, count_info.ir_ty, ty, false);
                    let zero = self.emit_const(instrs, ty, 0);
                    (count, self.emit_binary(instrs, BinOpV2::Sub, ty, zero, count))
                };
                let (left, right) = if name == "rotate_left" {
                    (count, rest)
                } else {
                    (rest, count)
                };
                let hi = self.emit_binary(instrs, BinOpV2::Shl, ty, a, left);
                let lo = self.emit_binary(instrs, BinOpV2::ShrU, ty, a, right);
                (self.emit_binary(instrs, BinOpV2::Or, ty, hi, lo), info)
            }
            "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" => {
                let x = self.emit_cast(instrs, a, ty, unsigned, false);
                // Reduce to a population count: of the bits below the lowest set bit, or of
                // the bits above the highest.
                let counted = match name {
                    "ctpop" => x,
                    "cttz" | "cttz_nonzero" => {
                        let inv =
                            self.emit_binary_const(instrs, BinOpV2::Xor, unsigned, x, unsigned.mask());
                        let below = self.emit_binary_const(instrs, BinOpV2::Sub, unsigned, x, 1);
                        self.emit_binary(instrs, BinOpV2::And, unsigned, inv, below)
                    }
                    _ => {
                        let mut smeared = x;
                        let mut dist = 1;
                        while dist < unsigned.bit_width() {
                            let down = self.emit_binary_const(
                                instrs,
                                BinOpV2::ShrU,
                                unsigned,
                                smeared,
                                u64::from(dist),
                            );
                            smeared = self.emit_binary(instrs, BinOpV2::Or, unsigned, smeared, down);
                            dist *= 2;
                        }
                        self.emit_binary_const(instrs, BinOpV2::Xor, unsigned, smeared, unsigned.mask())
                    }
                };
                let count_ty = if unsigned.is_64() { IntTy::U64 } else { IntTy::U32 };
                let counted = self.emit_cast(instrs, counted, unsigned, count_ty, false);
                (self.emit_ctpop(instrs, counted, count_ty), int_scalar_info(IntTy::U32))
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned" => {
                let size = self.pointee_size(args[0])?;
                if size == 0 {
                    return Err(format!("`{name}` between pointers to a zero-sized type"));
                }
                let (b, _) = self.eval_operand(args[1], env, instrs)?;
                let count_ty = if name == "ptr_offset_from" {
                    IntTy::I32
                } else {
                    IntTy::U32
                };
                let bytes = self.emit_binary(instrs, BinOpV2::Sub, IntTy::U32, a, b);
                let bytes = self.emit_cast(instrs, bytes, IntTy::U32, count_ty, false);
                let count = if size == 1 {
                    bytes
                } else if size.is_power_of_two() {
                    // The distance is a multiple of the size.
                    let shr = if count_ty.is_signed() { BinOpV2::ShrS } else { BinOpV2::ShrU };
                    let by = u64::from(size.trailing_zeros());
                    self.emit_binary_const(instrs, shr, count_ty, bytes, by)
                } else {
                    let size = self.emit_const(instrs, count_ty, size);
                    self.emit_div_rem(false, count_ty, bytes, size, instrs)
                };
                (count, int_scalar_info(count_ty))
            }
            "bswap" | "bitreverse" => {
                let x = self.emit_cast(instrs, a, ty, unsigned, false);
                let smallest = if name == "bswap" { 8 } else { 1 };
                let x = self.emit_swap_groups(instrs, x, unsigned, smallest);
                (self.emit_cast(instrs, x, unsigned, ty, false), info)
            }
            "saturating_add" | "saturating_sub" => {
                let add = name == "saturating_add";
                let (b, _) = self.eval_operand(args[1], env, instrs)?;
                let op = if add { BinOpV2::Add } else { BinOpV2::Sub };
                let r = self.emit_binary(instrs, op, ty, a, b);
                let saturated = if ty.is_signed() {
                    // Overflow iff the operand signs allow it and the result's sign is wrong.
                    let (p, q) = if add { (r, b) } else { (b, a) };
                    let x1 = self.emit_binary(instrs, BinOpV2::Xor, ty, a, p);
                    let x2 = self.emit_binary(instrs, BinOpV2::Xor, ty, q, r);
                    let both = self.emit_binary(instrs, BinOpV2::And, ty, x1, x2);
                    let ovf = self.emit_binary_const(instrs, BinOpV2::ShrU, ty, both, top_bit);
                    let zero = self.emit_const(instrs, ty, 0);
                    let mask = self.emit_binary(instrs, BinOpV2::Sub, ty, zero, ovf);
                    // `MAX` when `a` is non-negative, `MIN` otherwise.
                    let sign = self.emit_binary_const(instrs, BinOpV2::ShrS, ty, a, top_bit);
                    let limit =
                        self.emit_binary_const(instrs, BinOpV2::Xor, ty, sign, ty.mask() >> 1);
                    let diff = self.emit_binary(instrs, BinOpV2::Xor, ty, r, limit);
                    let diff = self.emit_binary(instrs, BinOpV2::And, ty, diff, mask);
                    self.emit_binary(instrs, BinOpV2::Xor, ty, r, diff)
                } else if add {
                    let carry = self.emit_binary(instrs, BinOpV2::LtU, ty, r, a);
                    let carry = self.emit_cast(instrs, carry, IntTy::U32, ty, false);
                    let zero = self.emit_const(instrs, ty, 0);
                    let ones = self.emit_binary(instrs, BinOpV2::Sub, ty, zero, carry);
                    self.emit_binary(instrs, BinOpV2::Or, ty, r, ones)
                } else {
                    let borrow = self.emit_binary(instrs, BinOpV2::LtU, ty, a, b);
                    let borrow = self.emit_cast(instrs, borrow, IntTy::U32, ty, false);
                    let keep = self.emit_binary_const(instrs, BinOpV2::Sub, ty, borrow, 1);
                    self.emit_binary(instrs, BinOpV2::And, ty, r, keep)
                };
                (saturated, info)
            }
            "integer_min" | "integer_max" => {
                let (b, _) = self.eval_operand(args[1], env, instrs)?;
                let lt = if ty.is_signed() { BinOpV2::LtS } else { BinOpV2::LtU };
                let lt = self.emit_binary(instrs, lt, ty, a, b);
                let lt = self.emit_cast(instrs, lt, IntTy::U32, ty, false);
                let zero = self.emit_const(instrs, ty, 0);
                let mask = self.emit_binary(instrs, BinOpV2::Sub, ty, zero, lt);
                let diff = self.emit_binary(instrs, BinOpV2::Xor, ty, a, b);
                let diff = self.emit_binary(instrs, BinOpV2::And, ty, diff, mask);
                // `diff` is `a ^ b` when `a < b`, zero otherwise.
                let from = if name == "integer_min" { b } else { a };
                (self.emit_binary(instrs, BinOpV2::Xor, ty, from, diff), info)
            }
            other => return Err(format!("internal error: intrinsic `{other}` is not lowered")),
        };
        Ok(Some(vec![result]))
    }

    /// Lower a call of a recognized `core` method to the leaves of its result.
    fn eval_core_call(
        &mut self,
        intr: RecognizedIntrinsic,
        args: &[&Operand<'tcx>],
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        let binop = match intr {
            RecognizedIntrinsic::WrappingAdd => Some(BinOp::Add),
            RecognizedIntrinsic::WrappingSub => Some(BinOp::Sub),
            RecognizedIntrinsic::WrappingMul => Some(BinOp::MulUnchecked),
            RecognizedIntrinsic::WrappingShl => Some(BinOp::Shl),
            RecognizedIntrinsic::WrappingShr => Some(BinOp::Shr),
            RecognizedIntrinsic::PtrWrappingAdd => Some(BinOp::Offset),
            _ => None,
        };
        if let Some(op) = binop {
            return Ok(vec![self.eval_binop(op, args[0], args[1], env, instrs)?]);
        }
        let (first, first_info) = self.eval_operand(args[0], env, instrs)?;
        match intr {
            RecognizedIntrinsic::WrappingNeg => {
                let ty = first_info.ir_ty;
                let z = self.emit_const(instrs, ty, 0);
                Ok(vec![(self.emit_binary(instrs, BinOpV2::Sub, ty, z, first), first_info)])
            }
            RecognizedIntrinsic::PtrRead => {
                let ty = self.pointee_ty(args[0])?;
                let addr = MemAddr {
                    base: first,
                    offset: 0,
                };
                self.load_ty(instrs, addr, ty)
            }
            RecognizedIntrinsic::PtrWrite => {
                let ty = self.pointee_ty(args[0])?;
                let vals = self.eval_operand_leaves(args[1], env, instrs)?;
                let addr = MemAddr {
                    base: first,
                    offset: 0,
                };
                self.store_ty(instrs, addr, ty, vals)?;
                Ok(Vec::new())
            }
            RecognizedIntrinsic::PtrWrappingSub => {
                let size = self.pointee_size(args[0])?;
                let (cnt, cinfo) = self.eval_operand(args[1], env, instrs)?;
                let cnt = self.emit_cast(instrs, cnt, cinfo.ir_ty, IntTy::U32, false);
                let scaled = self.mul_const(instrs, cnt, size);
                let dst = self.emit_binary(instrs, BinOpV2::Sub, IntTy::U32, first, scaled);
                Ok(vec![(dst, first_info)])
            }
            _ => unreachable!("binary operations returned above"),
        }
    }
}

impl<'a, 'tcx> FnLowerCtx<'a, 'tcx> {
    /// The function's trap block, made on first use.
    fn trap_block(&mut self) -> u32 {
        if self.dry.is_some() {
            return 0;
        }
        if let Some(idx) = self.trap_block_idx {
            return idx;
        }
        let idx = self.extra_base + self.extra_blocks.len() as u32;
        self.extra_blocks.push(BlockV2 {
            params: Vec::new(),
            instrs: Vec::new(),
            term: TermV2::Trap,
        });
        self.trap_block_idx = Some(idx);
        idx
    }

    /// The edge to MIR block `target`: its `MiniIR v2` block and the arguments it takes.
    fn edge(
        &mut self,
        target: BasicBlock,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<(u32, Vec<u32>), String> {
        if self.dry.is_some() {
            return Ok((0, Vec::new()));
        }
        let target_ir = *self
            .bb_to_ir
            .get(&target)
            .ok_or_else(|| format!("edge to non-reachable or cleanup block {target:?}"))?;
        let slots = self.block_param_slots[target_ir as usize].clone();
        let mut args = Vec::with_capacity(slots.len());
        for slot in slots {
            args.push(self.read_slot(slot, env, instrs)?.0);
        }
        Ok((target_ir, args))
    }

    /// Lower MIR block `bb`, entered with the slots of `env`. The dry run takes no edge: it
    /// only records what the block reads and assigns.
    fn lower_block(
        &mut self,
        bb: BasicBlock,
        mut env: HashMap<LocalSlot, u32>,
    ) -> Result<(Vec<InstrV2>, TermV2), String> {
        let (tcx, body) = (self.tcx, self.body);
        let bb_data = &body.basic_blocks[bb];
        let mut instrs: Vec<InstrV2> = Vec::new();

        for (i, stmt) in bb_data.statements.iter().enumerate() {
            if self.plan.dead.contains(&(bb, i)) {
                continue;
            }
            match &stmt.kind {
                StatementKind::Assign(assign) => {
                    let (place, rv) = assign.as_ref();
                    let in_frame = self.plan.mem_locals.get(&place.local);
                    let whole = place.projection.is_empty();
                    if whole && in_frame.is_some_and(|local| local.in_data.is_some()) {
                        // The constant it is assigned is where it lives.
                        continue;
                    }
                    match self.place_mut(place, &env, &mut instrs)? {
                        // A zero-sized value has nothing to compute.
                        PlaceRef::Leaves { shape, .. } if shape.leaf_count() == 0 => {}
                        PlaceRef::Leaves { first, shape } => {
                            let vals = self.eval_rvalue_leaves(rv, &shape, &env, &mut instrs)?;
                            self.assign_leaves(place, first, &shape, vals, &mut env, &mut instrs)?;
                        }
                        PlaceRef::Mem { addr, ty, .. } => {
                            self.assign_mem(addr, ty, rv, &env, &mut instrs)?;
                        }
                    }
                }
                StatementKind::SetDiscriminant {
                    place,
                    variant_index,
                } => {
                    let enum_ty = self.mono(place.ty(body, tcx).ty);
                    let (tag, discrs) = enum_tag(tcx, enum_ty)?;
                    let discr = discrs[variant_index.as_usize()];
                    match self.place_mut(place, &env, &mut instrs)? {
                        PlaceRef::Leaves { first, .. } => {
                            let tag_val = self.emit_const(&mut instrs, tag, discr);
                            env.insert(first, tag_val);
                            self.defs.insert(first);
                        }
                        PlaceRef::Mem { addr, ty, .. } => {
                            self.store_tag(&mut instrs, addr, ty, discr)?;
                        }
                    }
                }
                StatementKind::Intrinsic(intrinsic) => match &**intrinsic {
                    // An optimization hint with no effect.
                    NonDivergingIntrinsic::Assume(_) => {}
                    NonDivergingIntrinsic::CopyNonOverlapping(copy) => {
                        let (src, _) = self.eval_operand(&copy.src, &env, &mut instrs)?;
                        let (dst, _) = self.eval_operand(&copy.dst, &env, &mut instrs)?;
                        let (count, _) = self.eval_operand(&copy.count, &env, &mut instrs)?;
                        self.copy_values(&mut instrs, dst, &copy.src, src, count, false)?;
                    }
                },
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop
                | StatementKind::FakeRead(_)
                | StatementKind::PlaceMention(_)
                | StatementKind::Coverage(_)
                | StatementKind::ConstEvalCounter
                | StatementKind::AscribeUserType(..) => {}
                other => {
                    return Err(format!("unsupported MIR statement `{other:?}`"));
                }
            }
        }

        let term = bb_data.terminator();
        let ir_term = match &term.kind {
            TerminatorKind::Return => {
                let abi = self.ret_abi.clone();
                let leaves = match abi {
                    RetAbi::Memory => Vec::new(),
                    _ => self.local_leaves(RETURN_PLACE, &env, &mut instrs)?,
                };
                let vals: Vec<u32> = leaves.iter().map(|&(val, _)| val).collect();
                if let RetAbi::Indirect(_) = abi {
                    let (base, _) = self.read_slot(self.ret_slot, &env, &mut instrs)?;
                    self.store_leaf_slots(&mut instrs, MemAddr { base, offset: 0 }, &leaves);
                }
                TermV2::Return {
                    val: self.pack_ret(&abi, &vals, &mut instrs),
                }
            }
            // Reaching it is undefined behavior, which a trap refines.
            TerminatorKind::Unreachable => TermV2::Trap,
            TerminatorKind::Goto { target, .. } => {
                let (tgt_ir, args) = self.edge(*target, &env, &mut instrs)?;
                TermV2::Jump {
                    target: tgt_ir,
                    args,
                }
            }
            // A function of another crate that takes its overflow checks from the crate
            // that uses it brings them along: they are made only where this crate asks.
            TerminatorKind::Assert { msg, target, .. }
                if !tcx.sess.overflow_checks() && msg.is_optional_overflow_check() =>
            {
                let (target, args) = self.edge(*target, &env, &mut instrs)?;
                TermV2::Jump { target, args }
            }
            TerminatorKind::Assert {
                cond,
                expected,
                msg: _,
                target,
                unwind: _,
            } => {
                let (cond_val, _) = self.eval_operand(cond, &env, &mut instrs)?;
                let (tgt_ir, tgt_args) = self.edge(*target, &env, &mut instrs)?;
                let trap_ir = self.trap_block();
                if *expected {
                    TermV2::BrIf {
                        cond: cond_val,
                        then_target: tgt_ir,
                        then_args: tgt_args,
                        else_target: trap_ir,
                        else_args: Vec::new(),
                    }
                } else {
                    TermV2::BrIf {
                        cond: cond_val,
                        then_target: trap_ir,
                        then_args: Vec::new(),
                        else_target: tgt_ir,
                        else_args: tgt_args,
                    }
                }
            }
            TerminatorKind::Drop { place, target, .. } => {
                let place_ty = self.mono(place.ty(body, tcx).ty);
                let typing_env = ty::TypingEnv::fully_monomorphized();
                let tail = tcx.struct_tail_for_codegen(place_ty, typing_env);
                if matches!(tail.kind(), TyKind::Dynamic(..)) {
                    return Err(format!("dropping a trait object `{place_ty}` is not supported"));
                }
                if place_ty.needs_drop(tcx, typing_env) {
                    // The drop glue takes the address of the value, and what a pointer to
                    // one holds besides.
                    let glue = Instance::resolve_drop_glue(tcx, place_ty);
                    let callee = *self.module.funcs.get(&glue).ok_or_else(|| {
                        format!("internal error: the drop glue of `{place_ty}` was not collected")
                    })?;
                    let PlaceRef::Mem { addr, ty, len } = self.place(place, &env, &mut instrs)?
                    else {
                        return Err(format!("internal error: `{place:?}` is not in memory"));
                    };
                    let mut args = Vec::new();
                    if self.module.takes_sp[callee as usize] {
                        args.push(self.callee_sp(&env, &mut instrs)?);
                    }
                    args.push(self.emit_addr(&mut instrs, addr));
                    if has_metadata(tcx, ty) {
                        args.push(len.ok_or_else(|| format!("no metadata for `{place:?}`"))?);
                    }
                    let dst = self.alloc_val(IntTy::U32);
                    instrs.push(InstrV2::Call { dst, callee, args });
                }
                let (tgt_ir, args) = self.edge(*target, &env, &mut instrs)?;
                TermV2::Jump {
                    target: tgt_ir,
                    args,
                }
            }
            TerminatorKind::SwitchInt { .. } if runtime_check_target(tcx, body, bb).is_some() => {
                let always = runtime_check_target(tcx, body, bb).expect("checked by the guard");
                let (target, args) = self.edge(always, &env, &mut instrs)?;
                TermV2::Jump { target, args }
            }
            TerminatorKind::SwitchInt { discr, targets } => {
                let (discr_val, discr_info) = self.eval_operand(discr, &env, &mut instrs)?;
                let arms: Vec<(u128, BasicBlock)> = targets.iter().collect();
                let otherwise_bb = targets.otherwise();

                if arms.is_empty() {
                    let (target, args) = self.edge(otherwise_bb, &env, &mut instrs)?;
                    TermV2::Jump { target, args }
                } else if arms.len() == 1 && arms[0].0 == 0 {
                    // Fast path for `if cond` (`SwitchInt(cond) [0: else_bb, otherwise: then_bb]`)
                    let (else_ir, else_args) =
                        self.edge(arms[0].1, &env, &mut instrs)?;
                    let (then_ir, then_args) =
                        self.edge(otherwise_bb, &env, &mut instrs)?;
                    TermV2::BrIf {
                        cond: discr_val,
                        then_target: then_ir,
                        then_args,
                        else_target: else_ir,
                        else_args,
                    }
                } else if arms.len() == 1 {
                    let c = self.emit_const(&mut instrs, discr_info.ir_ty, arms[0].0 as u64);
                    let eq = self.alloc_val(IntTy::U32);
                    instrs.push(InstrV2::Binary {
                        dst: eq,
                        op: BinOpV2::Eq,
                        op_ty: discr_info.ir_ty,
                        lhs: discr_val,
                        rhs: c,
                    });
                    let (then_ir, then_args) =
                        self.edge(arms[0].1, &env, &mut instrs)?;
                    let (else_ir, else_args) =
                        self.edge(otherwise_bb, &env, &mut instrs)?;
                    TermV2::BrIf {
                        cond: eq,
                        then_target: then_ir,
                        then_args,
                        else_target: else_ir,
                        else_args,
                    }
                } else {
                    if self.dry.is_some() {
                        return Ok((instrs, TermV2::Trap));
                    }
                    // Multi-arm `SwitchInt`: chain synthetic dispatch blocks carrying all live locals + discr.
                    let mut live_union: BTreeSet<LocalSlot> = BTreeSet::new();
                    for &(_, tgt) in &arms {
                        if let Some(&ir_t) = self.bb_to_ir.get(&tgt) {
                            live_union.extend(self.block_param_slots[ir_t as usize].iter().copied());
                        }
                    }
                    if let Some(&ir_o) = self.bb_to_ir.get(&otherwise_bb) {
                        live_union.extend(self.block_param_slots[ir_o as usize].iter().copied());
                    }
                    let carried_slots: Vec<LocalSlot> = live_union.into_iter().collect();

                    // Pre-allocate synthetic block indices for arms[1..arms.len()]
                    let base_syn_idx = self.extra_base + self.extra_blocks.len() as u32;
                    let num_syn = arms.len().saturating_sub(1);
                    let mut syn_params_slots: Vec<Vec<LocalSlot>> = Vec::with_capacity(num_syn);
                    let mut syn_discr_ids: Vec<u32> = Vec::with_capacity(num_syn);
                    let mut syn_local_ids: Vec<Vec<u32>> = Vec::with_capacity(num_syn);
                    for _ in 0..num_syn {
                        let d_id = self.alloc_val(discr_info.ir_ty);
                        let mut l_ids = Vec::with_capacity(carried_slots.len());
                        for &s in &carried_slots {
                            l_ids.push(self.alloc_val(self.slot_info(s)?.ir_ty));
                        }
                        syn_params_slots.push(carried_slots.clone());
                        syn_discr_ids.push(d_id);
                        syn_local_ids.push(l_ids);
                    }

                    // Populate synthetic blocks for arms[1..]
                    for k in 0..num_syn {
                        let arm_val = arms[k + 1].0;
                        let arm_bb = arms[k + 1].1;
                        let mut s_env: HashMap<LocalSlot, u32> = HashMap::new();
                        for (&s, &id) in syn_params_slots[k]
                            .iter()
                            .zip(syn_local_ids[k].iter())
                        {
                            s_env.insert(s, id);
                        }
                        let mut s_instrs = Vec::new();
                        let c = self.emit_const(&mut s_instrs, discr_info.ir_ty, arm_val as u64);
                        let eq = self.alloc_val(IntTy::U32);
                        s_instrs.push(InstrV2::Binary {
                            dst: eq,
                            op: BinOpV2::Eq,
                            op_ty: discr_info.ir_ty,
                            lhs: syn_discr_ids[k],
                            rhs: c,
                        });
                        let (then_ir, then_args) =
                            self.edge(arm_bb, &s_env, &mut s_instrs)?;
                        let (else_ir, else_args) = if k + 1 < num_syn {
                            let mut a = vec![syn_discr_ids[k]];
                            a.extend_from_slice(&syn_local_ids[k]);
                            (base_syn_idx + (k as u32) + 1, a)
                        } else {
                            self.edge(otherwise_bb, &s_env, &mut s_instrs)?
                        };
                        let mut params = vec![syn_discr_ids[k]];
                        params.extend_from_slice(&syn_local_ids[k]);
                        self.extra_blocks.push(BlockV2 {
                            params,
                            instrs: s_instrs,
                            term: TermV2::BrIf {
                                cond: eq,
                                then_target: then_ir,
                                then_args,
                                else_target: else_ir,
                                else_args,
                            },
                        });
                    }

                    // First arm in the current block
                    let c0 = self.emit_const(&mut instrs, discr_info.ir_ty, arms[0].0 as u64);
                    let eq0 = self.alloc_val(IntTy::U32);
                    instrs.push(InstrV2::Binary {
                        dst: eq0,
                        op: BinOpV2::Eq,
                        op_ty: discr_info.ir_ty,
                        lhs: discr_val,
                        rhs: c0,
                    });
                    let (then_ir, then_args) =
                        self.edge(arms[0].1, &env, &mut instrs)?;
                    let (else_ir, else_args) = if num_syn > 0 {
                        let mut a = vec![discr_val];
                        for &s in &carried_slots {
                            let (v, _) = self.read_slot(s, &env, &mut instrs)?;
                            a.push(v);
                        }
                        (base_syn_idx, a)
                    } else {
                        self.edge(otherwise_bb, &env, &mut instrs)?
                    };
                    TermV2::BrIf {
                        cond: eq0,
                        then_target: then_ir,
                        then_args,
                        else_target: else_ir,
                        else_args,
                    }
                }
            }
            TerminatorKind::Call {
                func,
                args,
                destination,
                target,
                ..
            } => {
                let func_ty = self.mono(func.ty(body, tcx));
                let ops: Vec<&Operand<'tcx>> = args.iter().map(|a| &a.node).collect();
                let to = match classify_callee(tcx, func_ty, target.is_none())? {
                    Callee::Function(callee) => {
                        let callee_idx = *self.module.funcs.get(&callee).ok_or_else(|| {
                            "internal error: callee instance was not collected".to_string()
                        })?;
                        Ok(CallTarget::Direct(callee_idx))
                    }
                    Callee::Pointer => {
                        let (number, _) = self.eval_operand(func, &env, &mut instrs)?;
                        Ok(CallTarget::Number {
                            number,
                            method: None,
                        })
                    }
                    Callee::Virtual { of, slot } => {
                        let receiver = ops.first().ok_or("a call through the vtable of nothing")?;
                        let leaves = self.eval_operand_leaves(receiver, &env, &mut instrs)?;
                        let [_, (number, _)] = leaves[..] else {
                            return Err(format!("`{receiver:?}` is no pointer to a trait object"));
                        };
                        Ok(CallTarget::Number {
                            number,
                            method: Some((of, slot)),
                        })
                    }
                    other => Err(other),
                };
                let mut built_in_place = false;
                // The leaves of the call's result, or `None` when it never returns.
                let returned = match to {
                    Ok(to) => {
                        let spread = spreads_last_arg(tcx, func_ty);
                        let vals =
                            self.emit_call(to, &ops, spread, destination, &env, &mut instrs)?;
                        built_in_place = vals.is_none();
                        Some(vals.unwrap_or_default())
                    }
                    Err(Callee::Intrinsic(name)) => {
                        self.eval_intrinsic(&name, &ops, &env, &mut instrs)?
                    }
                    Err(Callee::Core(intr)) => {
                        Some(self.eval_core_call(intr, &ops, &env, &mut instrs)?)
                    }
                    Err(_) => None,
                };
                match (returned, target) {
                    (Some(vals), Some(target_bb)) => {
                        if !built_in_place {
                            self.assign_place(destination, vals, &mut env, &mut instrs)?;
                        }
                        let (tgt_ir, edge_args) =
                            self.edge(*target_bb, &env, &mut instrs)?;
                        TermV2::Jump {
                            target: tgt_ir,
                            args: edge_args,
                        }
                    }
                    _ => TermV2::Trap,
                }
            }
            other => {
                return Err(format!("unsupported MIR terminator `{other:?}`"));
            }
        };

        Ok((instrs, ir_term))
    }
}

/// What a call calls.
#[derive(Clone, Copy)]
enum CallTarget {
    /// A function of the module, by its index.
    Direct(u32),
    /// The function with the number in value `number`; or with `method`, the function in
    /// that slot of the vtable with that number, one of the vtables of that trait. The
    /// vtable is that of the first argument, a pointer to a trait object, which the
    /// function takes as the address of the value alone.
    Number {
        number: u32,
        method: Option<(Option<DefId>, usize)>,
    },
}

impl<'a, 'tcx> FnLowerCtx<'a, 'tcx> {
    /// The values a call passes for the arguments `ops`: the address of one passed in
    /// memory, the scalars of any other. With `spread`, the fields of the last one, a
    /// tuple, are arguments of their own.
    fn call_arg_vals(
        &mut self,
        ops: &[&Operand<'tcx>],
        spread: bool,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Vec<(u32, ScalarInfo)>, String> {
        let word = int_scalar_info(IntTy::U32);
        let mut scratch = 0;
        let mut vals: Vec<(u32, ScalarInfo)> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let ty = self.mono(op.ty(self.body, self.tcx));
            if !mem::passed_in_memory(self.tcx, ty) {
                vals.extend(self.eval_operand_leaves(op, env, instrs)?);
                continue;
            }
            let at = self.operand_addr(op, &mut scratch, env, instrs)?;
            let fields = match ty.kind() {
                TyKind::Tuple(fields) if spread && i + 1 == ops.len() => fields,
                _ => {
                    vals.push((at, word));
                    continue;
                }
            };
            let layout = mem::layout_of(self.tcx, ty)?;
            for (f, field_ty) in fields.iter().enumerate() {
                let field = MemAddr {
                    base: at,
                    offset: 0,
                }
                .at(layout.fields.offset(f).bytes());
                if mem::passed_in_memory(self.tcx, field_ty) {
                    vals.push((self.emit_addr(instrs, field), word));
                } else {
                    vals.extend(self.load_ty(instrs, field, field_ty)?);
                }
            }
        }
        Ok(vals)
    }

    /// The index of the function a call of `shape` through a pointer goes to, built at the
    /// first such call: a pointer to a function, or with `method` to a vtable.
    fn dispatcher(
        &mut self,
        shape: CallShape,
        method: Option<(Option<DefId>, usize)>,
    ) -> Result<u32, String> {
        let numbers = &self.module.numbers;
        let fits =
            |instance: &Instance<'tcx>| callee_shape(self.tcx, *instance).as_ref() == Some(&shape);
        let mut candidates = Vec::new();
        let name = match method {
            None => {
                for instance in numbers.order.iter().filter(|i| fits(i)) {
                    let (number, callee) = (numbers.numbers[instance], self.module.funcs[instance]);
                    candidates.push(Candidate { number, callee });
                }
                shape.name("call")
            }
            Some((of, slot)) => {
                let tables = numbers
                    .vtables
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.of == of);
                for (i, table) in tables.clone() {
                    if let Some(instance) = table.slots.get(&slot).filter(|i| fits(i)) {
                        let (number, callee) = (i as u32 + 1, self.module.funcs[instance]);
                        candidates.push(Candidate { number, callee });
                    }
                }
                // Named after the first vtable of the trait.
                let first = tables.map(|(i, _)| i + 1).next().unwrap_or(0);
                shape.name(&format!("method.{first}.{slot}"))
            }
        };
        if let Some(&index) = self.module.dispatchers.borrow().get(&name) {
            return Ok(index);
        }
        let function = shape.dispatcher(&name, candidates);
        let index = self.helpers.add(function, name.clone(), shape.param_tys());
        self.module.dispatchers.borrow_mut().insert(name, index);
        Ok(index)
    }

    /// Call `to` with the arguments `ops`: the leaves of the result, or `None` when the
    /// callee built it at `destination`.
    fn emit_call(
        &mut self,
        to: CallTarget,
        ops: &[&Operand<'tcx>],
        spread: bool,
        destination: &Place<'tcx>,
        env: &HashMap<LocalSlot, u32>,
        instrs: &mut Vec<InstrV2>,
    ) -> Result<Option<Vec<(u32, ScalarInfo)>>, String> {
        let takes_sp = match to {
            CallTarget::Direct(callee) => self.module.takes_sp[callee as usize],
            CallTarget::Number { .. } => true,
        };
        let mut call_args = Vec::new();
        if takes_sp {
            call_args.push(self.callee_sp(env, instrs)?);
        }
        let ret_ty = self.mono(destination.ty(self.body, self.tcx).ty);
        let abi = RetAbi::of_ty(self.tcx, ret_ty)?;
        let mut built_in_place = false;
        let mut copy_ret_to: Option<(MemAddr, MemAddr, u64, u64)> = None;
        let ret_area = match abi {
            RetAbi::Indirect(_) => {
                let area = self.ret_area(env, instrs)?;
                call_args.push(self.emit_addr(instrs, area));
                Some(area)
            }
            // The callee builds the result where it is assigned, unless it may alias an
            // argument or caller-visible memory.
            RetAbi::Memory => {
                let PlaceRef::Mem { addr, .. } = self.place_mut(destination, env, instrs)? else {
                    return Err(format!(
                        "internal error: `{destination:?}` is not in memory"
                    ));
                };
                let layout = mem::layout_of(self.tcx, ret_ty)?;
                let (size, align) = (layout.size.bytes(), layout.align.bytes());
                if size > 0
                    && mem::mem_ret_may_alias(self.body, &self.plan.address_taken, destination, ops)
                {
                    let area = self.ret_area(env, instrs)?;
                    call_args.push(self.emit_addr(instrs, area));
                    copy_ret_to = Some((addr, area, size, align));
                } else {
                    call_args.push(self.emit_addr(instrs, addr));
                }
                built_in_place = true;
                None
            }
            _ => None,
        };
        let mut arg_vals = self.call_arg_vals(ops, spread, env, instrs)?;
        let callee = match to {
            CallTarget::Direct(callee) => callee,
            CallTarget::Number { number, method } => {
                if method.is_some() {
                    arg_vals.remove(1);
                }
                let shape = CallShape {
                    ret_addr: abi.takes_address(),
                    ret_ty: abi.ir_ty(),
                    args: arg_vals.iter().map(|(_, info)| info.ir_ty).collect(),
                };
                arg_vals.push((number, int_scalar_info(IntTy::U32)));
                // Whatever the functions it may reach keep in static data.
                self.uses_data = true;
                self.dispatcher(shape, method)?
            }
        };
        let arg_tys: Vec<IntTy> = arg_vals.iter().map(|(_, i)| i.ir_ty).collect();
        let in_params = param_leaf_count(call_args.len() as u32, &arg_tys);
        if in_params < arg_vals.len() {
            // The bottom of this frame is where the callee's stack pointer is.
            let out = self.frame_slot(0, env, instrs)?;
            self.store_leaf_slots(instrs, out, &arg_vals[in_params..]);
        }
        call_args.extend(arg_vals[..in_params].iter().map(|&(v, _)| v));
        let dst = self.alloc_val(abi.ir_ty());
        instrs.push(InstrV2::Call {
            dst,
            callee,
            args: call_args,
        });
        if built_in_place {
            if let Some((dst_addr, area, size, align)) = copy_ret_to {
                self.copy_mem(instrs, dst_addr, area, size, align)?;
            }
            return Ok(None);
        }
        Ok(Some(match (&abi, ret_area) {
            (RetAbi::Indirect(infos), Some(area)) => self.load_leaf_slots(instrs, area, infos),
            _ => self.unpack_ret(&abi, dst, instrs),
        }))
    }
}

fn lower_function_mir<'a, 'tcx>(
    tcx: TyCtxt<'tcx>,
    name: &str,
    instance: Instance<'tcx>,
    module: &'a ModuleCtx<'tcx>,
    plan: &'a FramePlan<'tcx>,
    takes_sp: bool,
    helpers: &'a mut ArithHelpers,
) -> Result<LoweredFn, String> {
    if plan.frame_overflow {
        return Err("stack frame exceeds 2 GiB".into());
    }
    let body = tcx.instance_mir(instance.def);
    if let Some(spread) = body.spread_arg {
        // Its fields are the arguments, each on its own.
        if mem::passed_in_memory(tcx, mono_in(tcx, instance, body.local_decls[spread].ty)) {
            return Err("arguments holding an array, taken as one tuple".into());
        }
    }
    let mut shapes: HashMap<Local, Shape> = HashMap::new();
    let mut unsupported: HashMap<Local, String> = HashMap::new();
    for (local, decl) in body.local_decls.iter_enumerated() {
        match lower_shape(tcx, mono_in(tcx, instance, decl.ty)) {
            Ok(shape) => {
                shapes.insert(local, shape);
            }
            // Only the signature must be supported unconditionally; a local of another
            // type is an error where it is used, unless it lives in the frame.
            Err(e) if local.as_usize() <= body.arg_count
                && !mem::passed_in_memory(tcx, mono_in(tcx, instance, decl.ty)) =>
            {
                return Err(format!("signature local {local:?}: {e}"));
            }
            Err(e) => {
                if !plan.mem_locals.contains_key(&local) {
                    unsupported.insert(local, e);
                }
            }
        }
    }
    // The stack pointer, the address a result in memory goes to and the addresses of the
    // arguments passed in memory are carried between blocks like the scalars of one more
    // local.
    let sp_slot = LocalSlot {
        local: Local::from_usize(body.local_decls.len()),
        leaf: 0,
    };
    let ret_slot = LocalSlot {
        local: sp_slot.local,
        leaf: 1,
    };
    let arg_slot = |arg: Local| LocalSlot {
        local: sp_slot.local,
        leaf: 1 + arg.as_u32(),
    };
    let word = Shape::Scalar(int_scalar_info(IntTy::U32));
    shapes.insert(sp_slot.local, Shape::Struct(vec![word; 2 + body.arg_count]));
    let leaves: HashMap<Local, Vec<ScalarInfo>> =
        shapes.iter().map(|(&l, s)| (l, s.leaves())).collect();

    let ret_abi = RetAbi::of_ty(tcx, mono_in(tcx, instance, body.local_decls[RETURN_PLACE].ty))
        .map_err(|e| format!("signature local {RETURN_PLACE:?}: {e}"))?;
    // The stack pointer, then one `MiniIR v2` parameter per scalar of every MIR argument.
    let mut param_slots: Vec<LocalSlot> = Vec::new();
    if takes_sp {
        param_slots.push(sp_slot);
    }
    if ret_abi.takes_address() {
        param_slots.push(ret_slot);
    }
    let mut arg_slots: Vec<LocalSlot> = Vec::new();
    for i in 1..=body.arg_count {
        let local = Local::from_usize(i);
        match leaves.get(&local) {
            Some(scalars) => {
                arg_slots.extend(slots_of(LocalSlot { local, leaf: 0 }, scalars.len() as u32));
            }
            None => arg_slots.push(arg_slot(local)),
        }
    }
    let arg_tys: Vec<IntTy> = arg_slots
        .iter()
        .map(|s| leaves[&s.local][s.leaf as usize].ir_ty)
        .collect();
    // The arguments parameters cannot carry are at the stack pointer.
    let stack_slots = arg_slots.split_off(param_leaf_count(param_slots.len() as u32, &arg_tys));
    param_slots.extend(arg_slots);
    if !stack_slots.is_empty() && !takes_sp {
        return Err("internal error: arguments on the stack without a stack pointer".into());
    }
    let param_tys: Vec<IntTy> = param_slots
        .iter()
        .map(|s| leaves[&s.local][s.leaf as usize].ir_ty)
        .collect();

    let reachable = &plan.reachable;
    let doomed = &plan.doomed;
    // A function with a frame starts in a block of its own that checks the frame fits; so
    // does one that has arguments to load from the stack.
    let first_ir = u32::from(plan.frame_size > 0 || !stack_slots.is_empty());
    let mut ctx = FnLowerCtx {
        tcx,
        body,
        instance,
        module,
        plan,
        helpers,
        shapes,
        leaves,
        unsupported,
        value_types: Vec::new(),
        consts: Vec::new(),
        sp_slot,
        ret_slot,
        ret_abi,
        dry: None,
        defs: BTreeSet::new(),
        bb_to_ir: HashMap::new(),
        block_param_slots: Vec::new(),
        extra_blocks: Vec::new(),
        extra_base: first_ir + reachable.len() as u32,
        trap_block_idx: None,
        uses_data: false,
        uses_linear_mem: false,
        indexed: Vec::new(),
    };

    // 1. What each block reads before assigning it, and what it assigns: a dry run of the
    //    lowering itself, so the two cannot disagree.
    let mut use_before_def: HashMap<BasicBlock, BTreeSet<LocalSlot>> = HashMap::new();
    let mut block_defs: HashMap<BasicBlock, BTreeSet<LocalSlot>> = HashMap::new();
    for &bb in reachable {
        if !doomed.contains(&bb) {
            ctx.dry = Some(BTreeSet::new());
            ctx.lower_block(bb, HashMap::new())?;
            ctx.value_types.clear();
            ctx.consts.clear();
            ctx.indexed.clear();
        }
        use_before_def.insert(bb, ctx.dry.take().unwrap_or_default());
        block_defs.insert(bb, std::mem::take(&mut ctx.defs));
    }

    // 2. Standard backward liveness analysis on the reachable MIR CFG
    let mut live_in: BTreeMap<BasicBlock, BTreeSet<LocalSlot>> = BTreeMap::new();
    for &bb in reachable {
        live_in.insert(bb, use_before_def[&bb].clone());
    }
    loop {
        let mut changed = false;
        for &bb in reachable.iter().rev() {
            if doomed.contains(&bb) {
                continue;
            }
            let mut out = BTreeSet::new();
            for succ in non_cleanup_successors(tcx, body, bb) {
                if let Some(s_in) = live_in.get(&succ) {
                    out.extend(s_in.iter().copied());
                }
            }
            let defs = &block_defs[&bb];
            let mut new_in = use_before_def[&bb].clone();
            for &l in &out {
                if !defs.contains(&l) {
                    new_in.insert(l);
                }
            }
            if new_in != live_in[&bb] {
                live_in.insert(bb, new_in);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 3. Allocate closed-scope SSA block parameter IDs for every block
    let mut block_param_ids: Vec<Vec<u32>> = Vec::new();
    let mut add_block = |ctx: &mut FnLowerCtx<'_, 'tcx>, slots: Vec<LocalSlot>| -> Result<(), String> {
        let mut ids = Vec::with_capacity(slots.len());
        for &s in &slots {
            let info = ctx.slot_info(s)?;
            ids.push(ctx.alloc_val(info.ir_ty));
        }
        ctx.block_param_slots.push(slots);
        block_param_ids.push(ids);
        Ok(())
    };
    if first_ir == 1 {
        add_block(&mut ctx, param_slots.clone())?;
    }
    for (idx, &bb) in reachable.iter().enumerate() {
        ctx.bb_to_ir.insert(bb, idx as u32 + first_ir);
        let slots = if idx == 0 && first_ir == 0 {
            param_slots.clone()
        } else {
            live_in[&bb].iter().copied().collect()
        };
        add_block(&mut ctx, slots)?;
    }

    let mut blocks: Vec<BlockV2> = Vec::with_capacity(block_param_ids.len());
    if first_ir == 1 {
        let ids = block_param_ids[0].clone();
        let env: HashMap<LocalSlot, u32> = param_slots.iter().copied().zip(ids.iter().copied()).collect();
        let mut instrs = Vec::new();
        let sp = ctx.read_sp(&env, &mut instrs)?;
        let room =
            ctx.emit_binary_const(&mut instrs, BinOpV2::Sub, IntTy::U32, sp, u64::from(module.stack_base));
        let frame = u64::from(plan.frame_size);
        let overflow = ctx.emit_binary_const(&mut instrs, BinOpV2::LtU, IntTy::U32, room, frame);
        // Arguments that live in the frame move there once it is known to fit.
        let mut frame_args = (1..=body.arg_count)
            .map(Local::from_usize)
            .filter(|l| plan.mem_locals.get(l).is_some_and(|m| m.offset.is_some()))
            .peekable();
        let (next, next_args) = if frame_args.peek().is_none() && stack_slots.is_empty() {
            ctx.edge(START_BLOCK, &env, &mut instrs)?
        } else {
            let mut init_ids = Vec::with_capacity(param_slots.len());
            for &s in &param_slots {
                let info = ctx.slot_info(s)?;
                init_ids.push(ctx.alloc_val(info.ir_ty));
            }
            let mut init_env: HashMap<LocalSlot, u32> =
                param_slots.iter().copied().zip(init_ids.iter().copied()).collect();
            let mut init = Vec::new();
            if !stack_slots.is_empty() {
                let base = ctx.read_sp(&init_env, &mut init)?;
                let infos = stack_slots
                    .iter()
                    .map(|&slot| ctx.slot_info(slot))
                    .collect::<Result<Vec<_>, _>>()?;
                let loaded = ctx.load_leaf_slots(&mut init, MemAddr { base, offset: 0 }, &infos);
                init_env.extend(stack_slots.iter().copied().zip(loaded.iter().map(|&(v, _)| v)));
            }
            for local in frame_args {
                let in_frame = plan.mem_locals[&local];
                let addr = ctx.frame_addr(in_frame, &init_env, &mut init)?;
                let Some(count) = ctx.leaves.get(&local).map(|l| l.len() as u32) else {
                    // The caller keeps the bytes it passed the address of.
                    let (base, _) = ctx.read_slot(arg_slot(local), &init_env, &mut init)?;
                    let layout = mem::layout_of(tcx, in_frame.ty)?;
                    let (size, align) = (layout.size.bytes(), layout.align.bytes());
                    ctx.copy_mem(&mut init, addr, MemAddr { base, offset: 0 }, size, align)?;
                    continue;
                };
                let mut vals = Vec::with_capacity(count as usize);
                for slot in slots_of(LocalSlot { local, leaf: 0 }, count) {
                    vals.push(ctx.read_slot(slot, &init_env, &mut init)?);
                }
                ctx.store_ty(&mut init, addr, in_frame.ty, vals)?;
            }
            let (target, args) = ctx.edge(START_BLOCK, &init_env, &mut init)?;
            let idx = ctx.extra_base + ctx.extra_blocks.len() as u32;
            ctx.extra_blocks.push(BlockV2 {
                params: init_ids,
                instrs: init,
                term: TermV2::Jump { target, args },
            });
            (idx, ids.clone())
        };
        let term = if plan.frame_size == 0 {
            TermV2::Jump {
                target: next,
                args: next_args,
            }
        } else {
            let trap = ctx.trap_block();
            TermV2::BrIf {
                cond: overflow,
                then_target: trap,
                then_args: Vec::new(),
                else_target: next,
                else_args: next_args,
            }
        };
        blocks.push(BlockV2 {
            params: ids,
            instrs,
            term,
        });
    }

    // 4. Lower every reachable MIR block
    for &bb in reachable {
        let ir_idx = ctx.bb_to_ir[&bb] as usize;
        let params = block_param_ids[ir_idx].clone();
        let (instrs, term) = if doomed.contains(&bb) {
            (Vec::new(), TermV2::Trap)
        } else {
            let env: HashMap<LocalSlot, u32> = ctx.block_param_slots[ir_idx]
                .iter()
                .copied()
                .zip(params.iter().copied())
                .collect();
            ctx.lower_block(bb, env)?
        };
        blocks.push(BlockV2 {
            params,
            instrs,
            term,
        });
    }
    blocks.append(&mut ctx.extra_blocks);

    let func = FunctionV2 {
        name: name.as_bytes().to_vec(),
        value_types: ctx.value_types,
        param_count: param_tys.len() as u32,
        ret_ty: ctx.ret_abi.ir_ty(),
        blocks,
    };

    // The stack pointer is the first parameter, and the frame is below it.
    let root = takes_sp.then(|| func.blocks[0].params[0]);
    let below = |offset: u32| offset as i32 - plan.frame_size as i32;
    let slot = |&(at, size): &(u32, u32)| root.map(|sp| (sp, below(at), below(at + size)));
    let stack = frame::StackInfo {
        root,
        taken: Vec::new(),
        slots: plan.slots.iter().filter_map(slot).collect(),
        indexed: ctx.indexed,
    };

    Ok(LoweredFn {
        ret_ty: func.ret_ty,
        func,
        param_tys,
        stack_args: stack_slots.len(),
        uses_data: ctx.uses_data,
        uses_linear_mem: ctx.uses_linear_mem,
        stack,
    })
}
