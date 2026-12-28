//! Constants that live in linear memory: string literals, promoted constants and statics
//! that cannot change.
//!
//! `MiniIR v2` has no initialized data, so the module writes its own: `init_fn` stores every
//! word, and each public function that can reach the data calls it first. Memory need not be
//! zeroed, nor kept between two calls into the module, for that to be right; it is also why
//! a static that can change is refused.

use std::collections::HashMap;

use magnetite_ir_v2::{BlockV2, FunctionV2, InstrV2, IntTy, MemWidth, TermV2};
use rustc_middle::mir::interpret::{AllocId, Allocation, GlobalAlloc};
use rustc_middle::ty::{self, TyCtxt};

use super::indirect::FnNumbers;

/// Stores one block of `init_fn` holds; the validators walk a block as a whole.
const WORDS_PER_BLOCK: usize = 256;

/// The module's static data, and where each allocation sits in it.
pub(super) struct StaticData {
    /// Address of the first byte, a multiple of 8.
    base: u32,
    bytes: Vec<u8>,
    placed: HashMap<AllocId, u32>,
}

fn allocation<'tcx>(tcx: TyCtxt<'tcx>, id: AllocId) -> Result<&'tcx Allocation, String> {
    let alloc = match tcx.global_alloc(id) {
        GlobalAlloc::Memory(alloc) => alloc,
        GlobalAlloc::Static(def_id) => {
            let typing_env = ty::TypingEnv::fully_monomorphized();
            let ty = tcx.type_of(def_id).instantiate_identity();
            let frozen = tcx
                .normalize_erasing_regions(typing_env, ty)
                .is_freeze(tcx, typing_env);
            if tcx.is_mutable_static(def_id) || !frozen {
                return Err(format!(
                    "static `{}` can change, which needs memory kept between calls",
                    tcx.def_path_str(def_id)
                ));
            }
            tcx.eval_static_initializer(def_id)
                .map_err(|_| format!("could not evaluate static `{}`", tcx.def_path_str(def_id)))?
        }
        GlobalAlloc::Function { .. } | GlobalAlloc::VTable(..) => {
            return Err("a function or a vtable read as bytes".into());
        }
        GlobalAlloc::TypeId { .. } => return Err("a type id in static data".into()),
    };
    let alloc = alloc.inner();
    if alloc.mutability.is_mut() {
        return Err("static data that can change, which needs memory kept between calls".into());
    }
    Ok(alloc)
}

impl StaticData {
    pub fn new(above: u32) -> Self {
        StaticData {
            base: above.next_multiple_of(8),
            bytes: Vec::new(),
            placed: HashMap::new(),
        }
    }

    /// Data of `bytes` at `base`.
    #[cfg(test)]
    pub fn holding(base: u32, bytes: &[u8]) -> Self {
        StaticData {
            base,
            bytes: bytes.to_vec(),
            placed: HashMap::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn base(&self) -> u32 {
        self.base
    }

    /// The first address past the data, a multiple of 8.
    pub fn end(&self) -> u32 {
        let len = u32::try_from(self.bytes.len().next_multiple_of(8))
            .expect("static data size exceeds 4 GiB");
        self.base
            .checked_add(len)
            .expect("static data extends past 4 GiB")
    }

    /// What a load of `width` at `addr` finds, before it is extended: the data holds all
    /// its bytes, which nothing but `init_fn` writes.
    pub fn read(&self, addr: u32, width: MemWidth) -> Option<u64> {
        let len = width.bits() as usize / 8;
        let start = addr.checked_sub(self.base)? as usize;
        let bytes = self.bytes.get(start..start.checked_add(len)?)?;
        let mut le = [0u8; 8];
        le[..len].copy_from_slice(bytes);
        (addr % (len as u32) == 0).then_some(u64::from_le_bytes(le))
    }

    /// `len` bytes of allocation `id` from `offset`, each pointer among them replaced by the
    /// address of what it points to, or by the number of the function or vtable it points
    /// to; and whether there was one.
    pub fn alloc_bytes<'tcx>(
        &mut self,
        tcx: TyCtxt<'tcx>,
        numbers: &FnNumbers<'tcx>,
        id: AllocId,
        offset: u64,
        len: u64,
    ) -> Result<(Vec<u8>, bool), String> {
        let alloc = allocation(tcx, id)?;
        let (start, end) = (offset as usize, (offset + len) as usize);
        if end > alloc.len() {
            return Err("a constant that reaches past its allocation".into());
        }
        let mut bytes = alloc
            .inspect_with_uninit_and_ptr_outside_interpreter(start..end)
            .to_vec();
        let mut pointers = false;
        for &(at, prov) in alloc.provenance().ptrs().iter() {
            let at = at.bytes() as usize;
            if at + 4 <= start || at >= end {
                continue;
            }
            if at < start || at + 4 > end {
                return Err("a constant that holds part of a pointer".into());
            }
            let field = at - start..at - start + 4;
            let addend = u32::from_le_bytes(bytes[field.clone()].try_into().unwrap());
            let target = match numbers.number_of(tcx, prov.alloc_id()) {
                Some(number) => number?,
                None => self.address(tcx, numbers, prov.alloc_id())?,
            };
            bytes[field].copy_from_slice(&target.wrapping_add(addend).to_le_bytes());
            pointers = true;
        }
        Ok((bytes, pointers))
    }

    /// The address of allocation `id`, which joins the data with all it points to.
    pub fn address<'tcx>(
        &mut self,
        tcx: TyCtxt<'tcx>,
        numbers: &FnNumbers<'tcx>,
        id: AllocId,
    ) -> Result<u32, String> {
        if let Some(&at) = self.placed.get(&id) {
            return Ok(at);
        }
        let alloc = allocation(tcx, id)?;
        let align = alloc.align.bytes().max(4) as usize;
        if align > 8 {
            return Err(format!("static data aligned to {align} bytes"));
        }
        let start = self.bytes.len().next_multiple_of(align);
        let len = alloc.len();
        let end = start
            .checked_add(len)
            .ok_or_else(|| "static data exceeds addressable memory".to_string())?;
        let end_aligned = end.next_multiple_of(8);
        let start_u32 =
            u32::try_from(start).map_err(|_| "static data exceeds 4 GiB".to_string())?;
        let end_u32 =
            u32::try_from(end_aligned).map_err(|_| "static data exceeds 4 GiB".to_string())?;
        let at = self
            .base
            .checked_add(start_u32)
            .ok_or_else(|| "static data extends past 4 GiB".to_string())?;
        if self.base.checked_add(end_u32).is_none() {
            return Err("static data extends past 4 GiB".into());
        }
        self.bytes.resize(end, 0);
        // Before its pointers are followed: allocations may point at each other.
        self.placed.insert(id, at);
        let (bytes, _) = self.alloc_bytes(tcx, numbers, id, 0, len as u64)?;
        self.bytes[start..end].copy_from_slice(&bytes);
        Ok(at)
    }

    /// `init() -> 0`: stores every word of the data.
    pub fn init_fn(&self) -> FunctionV2 {
        let mut words: Vec<u32> = Vec::with_capacity(self.bytes.len().div_ceil(4));
        for chunk in self.bytes.chunks(4) {
            let mut le = [0u8; 4];
            le[..chunk.len()].copy_from_slice(chunk);
            words.push(u32::from_le_bytes(le));
        }
        let mut value_types = Vec::new();
        let mut konst = |instrs: &mut Vec<InstrV2>, val: u32| {
            let dst = value_types.len() as u32;
            value_types.push(IntTy::U32);
            instrs.push(InstrV2::Const {
                dst,
                ty: IntTy::U32,
                val: u64::from(val),
            });
            dst
        };
        let block_count = words.len().div_ceil(WORDS_PER_BLOCK).max(1);
        let mut blocks = Vec::with_capacity(block_count);
        for b in 0..block_count {
            let first = b * WORDS_PER_BLOCK;
            let mut instrs = Vec::new();
            for (i, &word) in words.iter().enumerate().skip(first).take(WORDS_PER_BLOCK) {
                let val = konst(&mut instrs, word);
                let byte_off = u32::try_from(i)
                    .ok()
                    .and_then(|idx| idx.checked_mul(4))
                    .and_then(|off| self.base.checked_add(off))
                    .expect("static data extends past 4 GiB");
                let addr = konst(&mut instrs, byte_off);
                instrs.push(InstrV2::Store {
                    width: MemWidth::Word,
                    addr,
                    val,
                });
            }
            let term = if b + 1 == block_count {
                TermV2::Return {
                    val: konst(&mut instrs, 0),
                }
            } else {
                TermV2::Jump {
                    target: b as u32 + 1,
                    args: Vec::new(),
                }
            };
            blocks.push(BlockV2 {
                params: Vec::new(),
                instrs,
                term,
            });
        }
        FunctionV2 {
            name: b"magnetite.internal.data".to_vec(),
            value_types,
            param_count: 0,
            ret_ty: IntTy::U32,
            blocks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_checks_address_alignment_not_just_offset() {
        let data = StaticData::holding(3, &[1, 2, 3, 4]);
        assert_eq!(data.read(3, MemWidth::Word), None);
        assert_eq!(data.read(5, MemWidth::Half), None);
        assert_eq!(data.read(4, MemWidth::Half), Some(0x0302));
        assert_eq!(data.read(3, MemWidth::Byte), Some(1));
    }
}
