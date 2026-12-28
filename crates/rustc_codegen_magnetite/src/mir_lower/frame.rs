//! Bytes of the frame kept in values.
//!
//! A local whose address is taken lives in the frame, and so does an argument passed on
//! the stack. Once the bodies of small functions have replaced their calls, most of those
//! addresses go nowhere but to loads and stores next to them. This pass follows the stack
//! pointer through a function, finds each run of bytes of the frame that the function only
//! reads and writes whole, at addresses it works out from the stack pointer and constants,
//! and keeps that run in a value: a store becomes the value, a load a use of it, and a
//! block that reads the bytes before it writes them takes the value as a parameter.
//!
//! The bytes that stay in memory are those something else can reach. The frame is made of
//! slots, each one local, argument area or scratch area, and an address can reach only the
//! slot it was first formed in. A slot stays in memory once an address into it is stored,
//! passed to a call, added to a value that is not a constant, or otherwise leaves the
//! pass's sight. So do the bytes a callee finds at its stack pointer, as far above it as
//! the callee and the functions it calls read.

use std::collections::{BTreeSet, HashMap, HashSet};

use magnetite_ir_v2::{
    eval_binop_v2, eval_cast_v2, BinOpV2, CastOp, FunctionV2, InstrV2, IntTy, MemWidth, TermV2,
};

/// What the lowering knows of a function's stack that its instructions do not say.
#[derive(Clone, Default)]
pub(super) struct StackInfo {
    /// The value that is the function's stack pointer where it starts: its first
    /// parameter, or the constant a function called from outside the module starts from.
    pub root: Option<u32>,
    /// The values that were the stack pointers of the functions whose bodies are in this
    /// one now.
    pub taken: Vec<u32>,
    /// The slots: a stack pointer, and the bytes from it at which one begins and ends.
    pub slots: Vec<(u32, i32, i32)>,
    /// The sums that index an array of a length the lowering knows.
    pub indexed: Vec<Indexed>,
}

/// A sum of an address and an index scaled to the elements of an array, which the bounds
/// check before it keeps in the array.
#[derive(Clone, Copy, Debug)]
pub(super) struct Indexed {
    pub sum: u32,
    /// The address the index is added to.
    pub base: u32,
    /// The bytes from `base` at which the array begins and ends.
    pub array: (i32, i32),
    /// The bytes of an element.
    pub stride: i32,
}

impl StackInfo {
    /// The same with `map` applied to every value it names but the root.
    pub fn rename(&mut self, map: &impl Fn(u32) -> u32) {
        self.taken.iter_mut().for_each(|v| *v = map(*v));
        self.slots.iter_mut().for_each(|slot| slot.0 = map(slot.0));
        for indexed in &mut self.indexed {
            (indexed.sum, indexed.base) = (map(indexed.sum), map(indexed.base));
        }
    }

    /// Adds what is known of `callee`, whose values are now `map` of them in this function.
    pub fn take_in(&mut self, callee: &StackInfo, map: &impl Fn(u32) -> u32) {
        self.taken
            .extend(callee.root.iter().chain(&callee.taken).map(|v| map(*v)));
        let slots = callee.slots.iter();
        self.slots
            .extend(slots.map(|&(sp, from, to)| (map(sp), from, to)));
        let indexed = callee.indexed.iter().map(|&indexed| Indexed {
            sum: map(indexed.sum),
            base: map(indexed.base),
            ..indexed
        });
        self.indexed.extend(indexed);
    }
}

/// Whether the first parameter of `f` is its stack pointer.
pub(super) fn takes_sp(f: &FunctionV2, info: &StackInfo) -> bool {
    info.root.is_some() && f.blocks[0].params.first() == info.root.as_ref()
}

/// What the pass knows of a value. Offsets are bytes from the stack pointer the function
/// starts with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Known {
    /// Nothing reaches the block that defines it yet.
    Unseen,
    Const(u64),
    /// A stack pointer: the function's own, or the one it gives a callee.
    Sp(i32),
    /// An address in the frame, and the offset at which it was formed from a stack pointer:
    /// the slot there is the one it can reach.
    At {
        formed: i32,
        offset: i32,
    },
    /// A stack pointer plus this offset and a value that is not a constant: an element of
    /// an array in the frame, before the offset of the array is added.
    Indexed(i32),
    /// An address in an array of the frame: `at` plus an index that is not a constant,
    /// which is in the bytes of `element` for the index nought and in those of `array`
    /// for any index.
    Within {
        at: i32,
        element: (i32, i32),
        array: (i32, i32),
    },
    Other,
}

impl Known {
    fn meet(self, other: Known) -> Known {
        match (self, other) {
            (Known::Unseen, known) | (known, Known::Unseen) => known,
            (a, b) if a == b => a,
            _ => Known::Other,
        }
    }

    /// The offset at which a stack address was formed.
    fn formed(self) -> Option<i32> {
        match self {
            Known::Sp(offset) => Some(offset),
            Known::At { formed, .. } => Some(formed),
            _ => None,
        }
    }

    /// The offset a stack address points at.
    fn offset(self) -> Option<i32> {
        match self {
            Known::Sp(offset) | Known::At { offset, .. } => Some(offset),
            _ => None,
        }
    }
}

/// A load or store of frame bytes at an address the function works out itself.
#[derive(Clone, Copy)]
struct Access {
    block: usize,
    instr: usize,
    offset: i32,
    width: MemWidth,
    store: bool,
}

/// A call of a function that takes the stack pointer `sp`.
#[derive(Clone, Copy)]
struct SpCall {
    block: usize,
    instr: usize,
    sp: i32,
    callee: usize,
}

/// What one function does with its stack.
#[derive(Default)]
struct Survey {
    /// Whether the pass lost track: nothing of the frame can be kept in values.
    lost: bool,
    /// Bytes above the stack pointer it starts with that it reads or writes itself.
    above: i32,
    /// Whether an address above that stack pointer leaves its sight.
    above_escapes: bool,
    /// The slots an address into which leaves its sight.
    escaped: Vec<(i32, i32)>,
    accesses: Vec<Access>,
    sp_calls: Vec<SpCall>,
    /// The functions it calls that take no stack pointer.
    plain_calls: Vec<usize>,
}

fn targets(term: &TermV2) -> Vec<(u32, &[u32])> {
    match term {
        TermV2::Jump { target, args } => vec![(*target, args)],
        TermV2::BrIf {
            then_target,
            then_args,
            else_target,
            else_args,
            ..
        } => vec![(*then_target, then_args), (*else_target, else_args)],
        TermV2::Return { .. } | TermV2::Trap => Vec::new(),
    }
}

/// What is known of every value of `f`, and which of its blocks its first block reaches.
fn known_values(
    f: &FunctionV2,
    info: &StackInfo,
    sp_callee: &impl Fn(u32) -> bool,
) -> (Vec<Known>, Vec<bool>) {
    // The values that are stack pointers where an addition forms them.
    let mut pointers: HashSet<u32> = info.taken.iter().copied().collect();
    for instr in f.blocks.iter().flat_map(|b| &b.instrs) {
        if let InstrV2::Call { callee, args, .. } = instr {
            if sp_callee(*callee) {
                pointers.extend(args.first());
            }
        }
    }
    let mut arrays: HashMap<(u32, u32), Indexed> = HashMap::new();
    for indexed in &info.indexed {
        arrays
            .entry((indexed.sum, indexed.base))
            .or_insert(*indexed);
    }
    let mut known = vec![Known::Unseen; f.value_types.len()];
    for (index, &param) in f.blocks[0].params.iter().enumerate() {
        let is_root = index == 0 && info.root == Some(param);
        known[param as usize] = if is_root { Known::Sp(0) } else { Known::Other };
    }
    let mut pending = vec![0usize];
    let mut reached = vec![false; f.blocks.len()];
    reached[0] = true;
    while let Some(at) = pending.pop() {
        let block = &f.blocks[at];
        for instr in &block.instrs {
            let (dst, value) = match *instr {
                InstrV2::Const { dst, val, .. } => {
                    let is_root = info.root == Some(dst);
                    (
                        dst,
                        if is_root {
                            Known::Sp(0)
                        } else {
                            Known::Const(val)
                        },
                    )
                }
                InstrV2::Copy { dst, src } => (dst, known[src as usize]),
                InstrV2::Binary {
                    dst,
                    op,
                    op_ty,
                    lhs,
                    rhs,
                } => {
                    let (a, b) = (known[lhs as usize], known[rhs as usize]);
                    let moved = |address: Known, by: u64| {
                        let by = by as u32 as i32;
                        let by = if op == BinOpV2::Sub {
                            by.wrapping_neg()
                        } else {
                            by
                        };
                        match address {
                            Known::Sp(from) if pointers.contains(&dst) => {
                                Known::Sp(from.wrapping_add(by))
                            }
                            Known::Sp(from) => {
                                let offset = from.wrapping_add(by);
                                Known::At {
                                    formed: offset,
                                    offset,
                                }
                            }
                            Known::At { formed, offset } => Known::At {
                                formed,
                                offset: offset.wrapping_add(by),
                            },
                            Known::Within { at, element, array } => Known::Within {
                                at: at.wrapping_add(by),
                                element,
                                array,
                            },
                            _ => Known::Other,
                        }
                    };
                    // An index added to an address the frame holds an array at: in the
                    // frame itself, or in an element of an array there.
                    let element = |address: u32, index: Known| {
                        let indexed = arrays.get(&(dst, address))?;
                        let base = known[address as usize];
                        let at = match base {
                            Known::Within { at, .. } => at,
                            _ => base.offset()?,
                        };
                        let from = at.checked_add(indexed.array.0)?;
                        let to = at.checked_add(indexed.array.1)?;
                        let element = (from, from.checked_add(indexed.stride)?);
                        let array = match base {
                            Known::Within { element, array, .. } => {
                                (element.0 <= from && to <= element.1).then_some(array)?
                            }
                            _ => (from, to),
                        };
                        let whole = indexed.stride > 0 && element.1 <= to;
                        let within = Known::Within { at, element, array };
                        // An index that is a constant after all: an address formed at
                        // the array, wherever the stack pointer plus the index is.
                        let fixed = |by: u64| Known::At {
                            formed: from,
                            offset: at.wrapping_add(by as u32 as i32),
                        };
                        match (index, base) {
                            _ if op != BinOpV2::Add || !whole => None,
                            (Known::Other, _) => Some(within),
                            (Known::Const(by), Known::Sp(_) | Known::At { formed: ..0, .. }) => {
                                Some(fixed(by))
                            }
                            _ => None,
                        }
                    };
                    let value = match (op, a, b) {
                        (_, Known::Const(a), Known::Const(b)) => {
                            Known::Const(eval_binop_v2(op, op_ty, a, b))
                        }
                        _ if element(lhs, b).or_else(|| element(rhs, a)).is_some() => {
                            element(lhs, b).or_else(|| element(rhs, a)).unwrap()
                        }
                        (BinOpV2::Add | BinOpV2::Sub, address, Known::Const(by)) => {
                            moved(address, by)
                        }
                        (BinOpV2::Add, Known::Const(by), address) => moved(address, by),
                        (BinOpV2::Add, Known::Sp(sp) | Known::Indexed(sp), Known::Other)
                        | (BinOpV2::Add, Known::Other, Known::Sp(sp) | Known::Indexed(sp)) => {
                            Known::Indexed(sp)
                        }
                        _ => Known::Other,
                    };
                    (dst, value)
                }
                InstrV2::Cast {
                    dst,
                    op,
                    src_ty,
                    dst_ty,
                    src,
                } => {
                    let value = match known[src as usize] {
                        Known::Const(val) => Known::Const(eval_cast_v2(op, src_ty, dst_ty, val)),
                        _ => Known::Other,
                    };
                    (dst, value)
                }
                InstrV2::Load { dst, .. } | InstrV2::Call { dst, .. } => (dst, Known::Other),
                InstrV2::Store { .. } => continue,
            };
            known[dst as usize] = value;
        }
        for (target, args) in targets(&block.term) {
            let params = &f.blocks[target as usize].params;
            let mut changed = false;
            for (&param, &arg) in params.iter().zip(args) {
                let met = known[param as usize].meet(known[arg as usize]);
                changed |= met != known[param as usize];
                known[param as usize] = met;
            }
            let first = !std::mem::replace(&mut reached[target as usize], true);
            if (changed || first) && !pending.contains(&(target as usize)) {
                pending.push(target as usize);
            }
        }
    }
    (known, reached)
}

/// What `f` does with its stack.
fn survey(f: &FunctionV2, info: &StackInfo, sp_callee: &impl Fn(u32) -> bool) -> Survey {
    let (known, reached) = known_values(f, info, sp_callee);
    let mut found = Survey::default();
    // Where each slot is, for those whose stack pointer still exists.
    let mut slots: Vec<(i32, i32)> = Vec::new();
    for &(sp, from, to) in &info.slots {
        match known[sp as usize] {
            Known::Sp(at) => slots.push((at.wrapping_add(from), at.wrapping_add(to))),
            Known::Unseen => {}
            _ => found.lost = true,
        }
    }
    // An address formed at the end of a slot is one past it, and reaches it still.
    let around = |formed: i32| {
        slots
            .iter()
            .copied()
            .filter(move |s| s.0 <= formed && formed <= s.1)
    };
    let escapes = |found: &mut Survey, value: u32, via_call: bool| {
        let formed = match known[value as usize] {
            // Nothing says which slots a stack pointer gets to once it is out of sight.
            Known::Sp(_) | Known::Indexed(_) => {
                found.lost = true;
                found.above_escapes = true;
                return;
            }
            Known::At { formed, offset } => {
                // An address moved out of the slot it was formed in may be anywhere.
                if formed >= 0 {
                    found.lost |= offset < 0;
                } else {
                    let inside = |slot: (i32, i32)| slot.0 <= offset && offset <= slot.1;
                    found.lost |= !around(formed).any(inside);
                }
                formed
            }
            // Its array is in memory from where the address was made; non-call escapes
            // may reach sibling fields in the enclosing slot.
            Known::Within {
                at, element, array, ..
            } => {
                found.lost |= at < element.0 || at > element.1;
                if !via_call {
                    let before = found.escaped.len();
                    found
                        .escaped
                        .extend(slots.iter().copied().filter(|s| s.0 <= array.0 && array.1 <= s.1));
                    found.lost |= found.escaped.len() == before;
                }
                return;
            }
            _ => return,
        };
        if formed >= 0 {
            found.above_escapes = true;
            if formed == 0 {
                found.escaped.extend(around(0));
            }
            return;
        }
        let before = found.escaped.len();
        found.escaped.extend(around(formed));
        found.lost |= found.escaped.len() == before;
    };
    for (block_at, block) in f.blocks.iter().enumerate() {
        // A block nothing reaches says nothing.
        if !reached[block_at] {
            continue;
        }
        for (instr_at, instr) in block.instrs.iter().enumerate() {
            let access = |found: &mut Survey, addr: u32, width: MemWidth, store: bool| {
                let address = known[addr as usize];
                found.lost |= matches!(address, Known::Indexed(_));
                // What is read or written of an element is in the element.
                if let Known::Within { at, element, .. } = address {
                    let Some(end) = at.checked_add(width.bytes() as i32) else {
                        found.lost = true;
                        return;
                    };
                    found.lost |= at < element.0 || end > element.1;
                }
                let (Some(formed), Some(offset)) = (address.formed(), address.offset()) else {
                    return;
                };
                let Some(end) = offset.checked_add(width.bytes() as i32) else {
                    found.lost = true;
                    return;
                };
                if formed >= 0 {
                    found.lost |= offset < 0;
                    found.above = found.above.max(end);
                    return;
                }
                if offset.rem_euclid(width.bytes() as i32) != 0 {
                    found.lost = true;
                    return;
                }
                if !around(formed).any(|slot| slot.0 <= offset && end <= slot.1) {
                    found.lost = true;
                }
                found.accesses.push(Access {
                    block: block_at,
                    instr: instr_at,
                    offset,
                    width,
                    store,
                });
            };
            match instr {
                InstrV2::Const { .. } | InstrV2::Copy { .. } => {}
                InstrV2::Binary {
                    dst, op, lhs, rhs, ..
                } => {
                    let (a, b) = (known[*lhs as usize], known[*rhs as usize]);
                    // An element of an array the lowering gave the bytes of: those stay
                    // in memory, and what is beside them in the slot need not.
                    if let Known::Within { array, .. } = known[*dst as usize] {
                        // The slot an address was formed in is the one its array is in.
                        let formed = [a, b].into_iter().find_map(|known| match known {
                            Known::At { formed, .. } => Some(formed),
                            _ => None,
                        });
                        let inside = |slot: &(i32, i32)| {
                            let holds = slot.0 <= array.0 && array.1 <= slot.1;
                            holds && formed.is_none_or(|at| slot.0 <= at && at <= slot.1)
                        };
                        found.lost |= !slots.iter().any(inside);
                        found.escaped.push(array);
                    }
                    match (op, a, b) {
                        // The offset of the array an element is in: the address reaches
                        // that array's slot, wherever in it the element is.
                        (BinOpV2::Add | BinOpV2::Sub, Known::Indexed(sp), Known::Const(by)) => {
                            let by = by as u32 as i32;
                            let by = if *op == BinOpV2::Sub {
                                by.wrapping_neg()
                            } else {
                                by
                            };
                            let formed = sp.wrapping_add(by);
                            let before = found.escaped.len();
                            found.escaped.extend(around(formed));
                            found.lost |= formed >= 0 || found.escaped.len() == before;
                        }
                        _ if known[*dst as usize] == Known::Other && !op.is_comparison() => {
                            escapes(&mut found, *lhs, false);
                            escapes(&mut found, *rhs, false);
                        }
                        _ => {}
                    }
                }
                InstrV2::Cast { dst, src, .. } => {
                    if known[*dst as usize] == Known::Other {
                        escapes(&mut found, *src, false);
                    }
                }
                InstrV2::Load { addr, width, .. } => access(&mut found, *addr, *width, false),
                InstrV2::Store { addr, val, width } => {
                    access(&mut found, *addr, *width, true);
                    escapes(&mut found, *val, false);
                }
                InstrV2::Call { callee, args, .. } => {
                    let passed = if sp_callee(*callee) {
                        match args.first().map(|sp| known[*sp as usize]) {
                            Some(Known::Sp(sp)) => found.sp_calls.push(SpCall {
                                block: block_at,
                                instr: instr_at,
                                sp,
                                callee: *callee as usize,
                            }),
                            _ => found.lost = true,
                        }
                        &args[1..]
                    } else {
                        found.plain_calls.push(*callee as usize);
                        &args[..]
                    };
                    passed.iter().for_each(|arg| escapes(&mut found, *arg, true));
                }
            }
        }
        match &block.term {
            TermV2::Return { val } => escapes(&mut found, *val, false),
            TermV2::BrIf { cond, .. } => escapes(&mut found, *cond, false),
            TermV2::Jump { .. } | TermV2::Trap => {}
        }
        for (target, args) in targets(&block.term) {
            let params = &f.blocks[target as usize].params;
            for (&param, &arg) in params.iter().zip(args) {
                if known[param as usize] == Known::Other {
                    escapes(&mut found, arg, false);
                }
            }
        }
    }
    found
}

/// Bytes above its stack pointer past which a function's own reach is not followed.
const MAX_ABOVE: i32 = 1 << 20;

/// For each function, the bytes above the stack pointer it is given that it or the
/// functions it calls may read or write, or `None` where that has no bound the pass
/// knows; and whether it and the functions it calls leave the stack alone altogether.
fn reach(
    functions: &[FunctionV2],
    stack: &[StackInfo],
    surveys: &[Survey],
) -> (Vec<Option<i32>>, Vec<bool>) {
    let mut stackless: Vec<bool> = stack.iter().map(|info| info.root.is_none()).collect();
    loop {
        let mut changed = false;
        for (index, found) in surveys.iter().enumerate() {
            let calls = found.plain_calls.iter().copied();
            let calls = calls.chain(found.sp_calls.iter().map(|call| call.callee));
            if stackless[index] && !calls.into_iter().all(|callee| stackless[callee]) {
                stackless[index] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let takes: Vec<bool> = functions
        .iter()
        .zip(stack)
        .map(|(f, info)| takes_sp(f, info))
        .collect();
    let mut above: Vec<Option<i32>> = takes.iter().map(|takes| takes.then_some(0)).collect();
    // Each round follows calls one function further; a bound still moving after as many
    // rounds as there are functions goes around a circle of calls.
    for round in 0..=functions.len() + 1 {
        let mut changed = false;
        for (index, found) in surveys.iter().enumerate() {
            if !takes[index] || above[index].is_none() {
                continue;
            }
            let own = (!found.lost && !found.above_escapes).then_some(found.above);
            let plain = found.plain_calls.iter().all(|callee| stackless[*callee]);
            let mut reached = own.filter(|_| plain);
            for call in &found.sp_calls {
                let callee = above[call.callee].map(|bytes| call.sp.saturating_add(bytes));
                reached = reached.zip(callee).map(|(a, b)| a.max(b));
            }
            let reached = reached.filter(|bytes| *bytes <= MAX_ABOVE && round <= functions.len());
            if reached != above[index] {
                above[index] = reached;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (above, stackless)
}

fn overlap(a: (i32, i32), b: (i32, i32)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn span(offset: i32, width: MemWidth) -> (i32, i32) {
    (offset, offset + width.bytes() as i32)
}

/// A run of bytes of the frame kept in a value.
type Cell = (i32, u32);

/// What happens to the kept bytes in a block, in the order of its instructions.
enum Event {
    Load(usize),
    Store(usize),
    /// A call, whose callee owns the stack below this offset.
    Call(i32),
}

/// Which cells each block needs the value of where it starts.
fn live_in(f: &FunctionV2, events: &[Vec<(usize, Event)>], cells: usize) -> Vec<BTreeSet<usize>> {
    let mut live: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); f.blocks.len()];
    loop {
        let mut changed = false;
        for at in (0..f.blocks.len()).rev() {
            let mut needed: BTreeSet<usize> = BTreeSet::new();
            for (target, _) in targets(&f.blocks[at].term) {
                needed.extend(&live[target as usize]);
            }
            for (_, event) in events[at].iter().rev() {
                match event {
                    Event::Load(cell) => {
                        needed.insert(*cell);
                    }
                    Event::Store(cell) => {
                        needed.remove(cell);
                    }
                    Event::Call(_) => {}
                }
            }
            debug_assert!(needed.iter().all(|cell| *cell < cells));
            if needed != live[at] {
                live[at] = needed;
                changed = true;
            }
        }
        if !changed {
            return live;
        }
    }
}

/// Keeps in values the bytes of the frame of `f` that can be. Returns whether any are.
fn keep_in_values(
    f: &mut FunctionV2,
    found: &Survey,
    above: &[Option<i32>],
    stackless: &[bool],
) -> bool {
    if found.lost || !found.plain_calls.iter().all(|callee| stackless[*callee]) {
        return false;
    }
    // What stays in memory: the slots an address into which got away, and what callees
    // find at their stack pointers.
    let mut kept = found.escaped.clone();
    for call in &found.sp_calls {
        match above[call.callee] {
            Some(bytes) => kept.push((call.sp, call.sp.saturating_add(bytes))),
            None => return false,
        }
    }
    let spans: BTreeSet<Cell> = found
        .accesses
        .iter()
        .map(|a| (a.offset, a.width.bytes()))
        .collect();
    let width_of = |cell: Cell| match cell.1 {
        1 => MemWidth::Byte,
        2 => MemWidth::Half,
        4 => MemWidth::Word,
        _ => MemWidth::DWord,
    };
    let whole = |cell: &Cell| {
        let bytes = span(cell.0, width_of(*cell));
        let apart =
            |other: &Cell| other == cell || !overlap(bytes, span(other.0, width_of(*other)));
        spans.iter().all(apart) && !kept.iter().any(|k| overlap(bytes, *k))
    };
    let mut cells: Vec<Cell> = spans.iter().copied().filter(whole).collect();

    // A cell read before anything is stored in it holds what memory held, and so does one
    // read after a callee had the stack it is in: those stay in memory too.
    let (events, live) = loop {
        let index: HashMap<Cell, usize> = cells.iter().copied().zip(0..).collect();
        let mut events: Vec<Vec<(usize, Event)>> = f.blocks.iter().map(|_| Vec::new()).collect();
        for access in &found.accesses {
            if let Some(&cell) = index.get(&(access.offset, access.width.bytes())) {
                let event = if access.store {
                    Event::Store(cell)
                } else {
                    Event::Load(cell)
                };
                events[access.block].push((access.instr, event));
            }
        }
        for call in &found.sp_calls {
            events[call.block].push((call.instr, Event::Call(call.sp)));
        }
        events
            .iter_mut()
            .for_each(|e| e.sort_by_key(|(instr, _)| *instr));
        let live = live_in(f, &events, cells.len());
        let mut stays: BTreeSet<usize> = live[0].clone();
        for (at, block) in f.blocks.iter().enumerate() {
            let mut needed: BTreeSet<usize> = BTreeSet::new();
            for (target, _) in targets(&block.term) {
                needed.extend(&live[target as usize]);
            }
            for (_, event) in events[at].iter().rev() {
                match event {
                    Event::Load(cell) => {
                        needed.insert(*cell);
                    }
                    Event::Store(cell) => {
                        needed.remove(cell);
                    }
                    Event::Call(sp) => {
                        stays.extend(needed.iter().filter(|cell| cells[**cell].0 < *sp));
                    }
                }
            }
        }
        if stays.is_empty() {
            break (events, live);
        }
        let mut at = 0..;
        cells.retain(|_| !stays.contains(&at.next().unwrap()));
    };
    if cells.is_empty() {
        return false;
    }

    let cell_ty = |cell: usize| width_of(cells[cell]).as_int_ty();
    let mut value_types = std::mem::take(&mut f.value_types);
    fn fresh(value_types: &mut Vec<IntTy>, ty: IntTy) -> u32 {
        value_types.push(ty);
        value_types.len() as u32 - 1
    }
    for (at, block) in f.blocks.iter_mut().enumerate() {
        // The value each cell holds at this point of the block.
        let mut holds: HashMap<usize, u32> = HashMap::new();
        for &cell in &live[at] {
            let param = fresh(&mut value_types, cell_ty(cell));
            block.params.push(param);
            holds.insert(cell, param);
        }
        let mut changes = events[at].iter().peekable();
        let mut instrs = Vec::with_capacity(block.instrs.len());
        for (instr_at, instr) in std::mem::take(&mut block.instrs).into_iter().enumerate() {
            let change = changes.next_if(|(change_at, _)| *change_at == instr_at);
            match (change.map(|(_, event)| event), instr) {
                (Some(Event::Store(cell)), InstrV2::Store { val, .. }) => {
                    let (from, to) = (value_types[val as usize], cell_ty(*cell));
                    let held = if from == to {
                        val
                    } else {
                        let same_width = from.bit_width() == to.bit_width();
                        let dst = fresh(&mut value_types, to);
                        instrs.push(InstrV2::Cast {
                            dst,
                            op: if same_width {
                                CastOp::Bitcast
                            } else {
                                CastOp::Trunc
                            },
                            src_ty: from,
                            dst_ty: to,
                            src: val,
                        });
                        dst
                    };
                    holds.insert(*cell, held);
                }
                (
                    Some(Event::Load(cell)),
                    InstrV2::Load {
                        dst,
                        signed: sign,
                        dst_ty,
                        ..
                    },
                ) => {
                    let (src, from) = (holds[cell], cell_ty(*cell));
                    let cast = |op, src_ty, src| InstrV2::Cast {
                        dst,
                        op,
                        src_ty,
                        dst_ty,
                        src,
                    };
                    if dst_ty == from {
                        instrs.push(InstrV2::Copy { dst, src });
                    } else if dst_ty.bit_width() == from.bit_width() {
                        instrs.push(cast(CastOp::Bitcast, from, src));
                    } else {
                        let op = if sign { CastOp::SExt } else { CastOp::ZExt };
                        instrs.push(cast(op, from, src));
                    }
                }
                (_, instr) => instrs.push(instr),
            }
        }
        block.instrs = instrs;
        let handed = |target: u32, args: &mut Vec<u32>| {
            args.extend(live[target as usize].iter().map(|cell| holds[cell]));
        };
        match &mut block.term {
            TermV2::Jump { target, args } => handed(*target, args),
            TermV2::BrIf {
                then_target,
                then_args,
                else_target,
                else_args,
                ..
            } => {
                handed(*then_target, then_args);
                handed(*else_target, else_args);
            }
            TermV2::Return { .. } | TermV2::Trap => {}
        }
    }
    f.value_types = value_types;
    true
}

/// Rounds of the pass over a module: a slot that held the only address of another is out
/// of the way after one, and the other can be kept in values in the next.
const MAX_ROUNDS: usize = 4;

/// Keeps in values the bytes of every function's frame that can be.
pub(super) fn keep_frames_in_values(functions: &mut [FunctionV2], stack: &[StackInfo]) {
    for _ in 0..MAX_ROUNDS {
        let takes: Vec<bool> = functions
            .iter()
            .zip(stack)
            .map(|(f, info)| takes_sp(f, info))
            .collect();
        let sp_callee = |callee: u32| takes[callee as usize];
        // A function without a stack is surveyed for its calls: they say whether it and
        // what it calls leave the stack alone.
        let surveys: Vec<Survey> = functions
            .iter()
            .zip(stack)
            .map(|(f, info)| survey(f, info, &sp_callee))
            .collect();
        let (above, stackless) = reach(functions, stack, &surveys);
        let mut changed = false;
        for (index, f) in functions.iter_mut().enumerate() {
            if stack[index].root.is_some() {
                changed |= keep_in_values(f, &surveys[index], &above, &stackless);
            }
        }
        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetite_ir_v2::{
        eval_v2_module, validate_v2_module, BlockV2, ModuleV2, MINI_IR_V2_VERSION,
    };

    const U32: IntTy = IntTy::U32;
    const TOP: u64 = 0x400;

    /// The values of a function being written, and the instructions of its current block.
    #[derive(Default)]
    struct Writer {
        types: Vec<IntTy>,
        instrs: Vec<InstrV2>,
    }

    impl Writer {
        fn value(&mut self, ty: IntTy) -> u32 {
            self.types.push(ty);
            self.types.len() as u32 - 1
        }

        fn constant(&mut self, val: u32) -> u32 {
            let dst = self.value(U32);
            let val = u64::from(val);
            self.instrs.push(InstrV2::Const { dst, ty: U32, val });
            dst
        }

        fn binary(&mut self, op: BinOpV2, lhs: u32, rhs: u32) -> u32 {
            let dst = self.value(op.result_ty(U32));
            let op_ty = U32;
            self.instrs.push(InstrV2::Binary {
                dst,
                op,
                op_ty,
                lhs,
                rhs,
            });
            dst
        }

        /// The address `offset` bytes from the stack pointer `sp`.
        fn at(&mut self, sp: u32, offset: i32) -> u32 {
            let offset = self.constant(offset as u32);
            self.binary(BinOpV2::Add, sp, offset)
        }

        fn load(&mut self, addr: u32, width: MemWidth, signed: bool, dst_ty: IntTy) -> u32 {
            let dst = self.value(dst_ty);
            self.instrs.push(InstrV2::Load {
                dst,
                width,
                signed,
                dst_ty,
                addr,
            });
            dst
        }

        fn store(&mut self, addr: u32, width: MemWidth, val: u32) {
            self.instrs.push(InstrV2::Store { width, addr, val });
        }

        fn call(&mut self, callee: u32, args: &[u32]) -> u32 {
            let dst = self.value(U32);
            let args = args.to_vec();
            self.instrs.push(InstrV2::Call { dst, callee, args });
            dst
        }

        fn block(&mut self, params: Vec<u32>, term: TermV2) -> BlockV2 {
            BlockV2 {
                params,
                instrs: std::mem::take(&mut self.instrs),
                term,
            }
        }

        fn function(self, params: u32, blocks: Vec<BlockV2>) -> FunctionV2 {
            FunctionV2 {
                name: b"f".to_vec(),
                value_types: self.types,
                param_count: params,
                ret_ty: U32,
                blocks,
            }
        }
    }

    fn module(functions: Vec<FunctionV2>) -> ModuleV2 {
        ModuleV2 {
            version: MINI_IR_V2_VERSION,
            feature_flags: 0,
            mem_size: TOP as u32,
            entry_func: 0,
            functions,
        }
    }

    fn memory_instrs(f: &FunctionV2) -> usize {
        let instrs = f.blocks.iter().flat_map(|b| &b.instrs);
        instrs
            .filter(|i| matches!(i, InstrV2::Load { .. } | InstrV2::Store { .. }))
            .count()
    }

    /// The module with its frames kept in values where they can be, checked to compute
    /// what it did before for every pair of `inputs`.
    fn kept_in_values(before: &ModuleV2, stack: &[StackInfo], inputs: &[u32]) -> ModuleV2 {
        assert!(validate_v2_module(before));
        let mut after = before.clone();
        keep_frames_in_values(&mut after.functions, stack);
        assert!(validate_v2_module(&after));
        let run = |m: &ModuleV2, a: u32, b: u32| {
            let memory = vec![0xA5u8; TOP as usize];
            let outcome = eval_v2_module(m, 0, &[u64::from(a), u64::from(b)], &memory, 10_000);
            outcome.expect("the function returns").value
        };
        for &a in inputs {
            for &b in inputs {
                assert_eq!(run(&after, a, b), run(before, a, b), "({a}, {b})");
            }
        }
        after
    }

    const INPUTS: [u32; 8] = [0, 1, 2, 3, 0x7F, 0x80, 0xFFFF_FF85, u32::MAX];

    /// A word and a byte of the frame written and read around a loop, beside an array
    /// read at an index that is not a constant.
    #[test]
    fn slots_read_and_written_whole_leave_memory() {
        let mut w = Writer::default();
        let (x, y) = (w.value(U32), w.value(U32));
        let top = w.constant(TOP as u32);
        let word = w.at(top, -8);
        w.store(word, MemWidth::Word, x);
        let byte = w.at(top, -12);
        w.store(byte, MemWidth::Byte, y);
        for element in 0..4 {
            let addr = w.at(top, -32 + 4 * element);
            let val = w.constant(0x1111 * (element as u32 + 1));
            let val = w.binary(BinOpV2::Xor, val, y);
            w.store(addr, MemWidth::Word, val);
        }
        let three = w.constant(3);
        let index = w.binary(BinOpV2::And, x, three);
        let two = w.constant(2);
        let scaled = w.binary(BinOpV2::Shl, index, two);
        let element = w.binary(BinOpV2::Add, top, scaled);
        let element = w.at(element, -32);
        let read = w.load(element, MemWidth::Word, false, U32);
        let count = w.constant(5);
        let entry = w.block(
            vec![x, y],
            TermV2::Jump {
                target: 1,
                args: vec![count, top, read],
            },
        );

        // The loop adds the count to the word and shifts the byte, sign and all.
        let (left, sp, read) = (w.value(U32), w.value(U32), w.value(U32));
        let word = w.at(sp, -8);
        let held = w.load(word, MemWidth::Word, false, U32);
        let sum = w.binary(BinOpV2::Add, held, left);
        w.store(word, MemWidth::Word, sum);
        let byte = w.at(sp, -12);
        let held = w.load(byte, MemWidth::Byte, true, U32);
        let one = w.constant(1);
        let shifted = w.binary(BinOpV2::ShrS, held, one);
        w.store(byte, MemWidth::Byte, shifted);
        let next = w.binary(BinOpV2::Sub, left, one);
        let again = w.block(
            vec![left, sp, read],
            TermV2::BrIf {
                cond: next,
                then_target: 1,
                then_args: vec![next, sp, read],
                else_target: 2,
                else_args: vec![sp, read],
            },
        );

        let (sp, read) = (w.value(U32), w.value(U32));
        let word = w.at(sp, -8);
        let word = w.load(word, MemWidth::Word, false, U32);
        let byte = w.at(sp, -12);
        let byte = w.load(byte, MemWidth::Byte, false, U32);
        let both = w.binary(BinOpV2::Xor, word, byte);
        let result = w.binary(BinOpV2::Add, both, read);
        let done = w.block(vec![sp, read], TermV2::Return { val: result });

        let f = w.function(2, vec![entry, again, done]);
        let info = StackInfo {
            root: Some(top),
            taken: Vec::new(),
            slots: vec![(top, -8, -4), (top, -12, -11), (top, -32, -16)],
            indexed: Vec::new(),
        };
        let before = module(vec![f]);
        let after = kept_in_values(&before, &[info], &INPUTS);
        // The array stays: four stores and the read.
        assert_eq!(memory_instrs(&before.functions[0]), 13);
        assert_eq!(memory_instrs(&after.functions[0]), 5);
    }

    /// A callee that reads an argument at its stack pointer and a value through a pointer,
    /// called between a store and a load of a slot that neither names.
    #[test]
    fn what_a_callee_can_reach_stays_in_memory() {
        // The callee: its stack pointer, and the address of a word of its caller.
        let mut w = Writer::default();
        let (sp, pointer) = (w.value(U32), w.value(U32));
        let own = w.at(sp, -4);
        let argument = w.load(sp, MemWidth::Word, false, U32);
        w.store(own, MemWidth::Word, argument);
        let pointed = w.load(pointer, MemWidth::Word, false, U32);
        let held = w.load(own, MemWidth::Word, false, U32);
        let sum = w.binary(BinOpV2::Add, held, pointed);
        w.store(pointer, MemWidth::Word, sum);
        let block = w.block(vec![sp, pointer], TermV2::Return { val: sum });
        let callee = w.function(2, vec![block]);
        let callee_info = StackInfo {
            root: Some(sp),
            taken: Vec::new(),
            slots: vec![(sp, -4, 0)],
            indexed: Vec::new(),
        };

        let mut w = Writer::default();
        let (x, y) = (w.value(U32), w.value(U32));
        let top = w.constant(TOP as u32);
        let kept = w.at(top, -4);
        w.store(kept, MemWidth::Word, x);
        let shared = w.at(top, -8);
        w.store(shared, MemWidth::Word, y);
        let argument = w.at(top, -16);
        w.store(argument, MemWidth::Word, x);
        let callee_sp = w.at(top, -16);
        let returned = w.call(1, &[callee_sp, shared]);
        let kept = w.load(kept, MemWidth::Word, false, U32);
        let shared = w.load(shared, MemWidth::Word, false, U32);
        let sum = w.binary(BinOpV2::Add, kept, shared);
        let result = w.binary(BinOpV2::Xor, sum, returned);
        let block = w.block(vec![x, y], TermV2::Return { val: result });
        let caller = w.function(2, vec![block]);
        let caller_info = StackInfo {
            root: Some(top),
            taken: Vec::new(),
            slots: vec![(top, -4, 0), (top, -8, -4), (top, -16, -8)],
            indexed: Vec::new(),
        };

        let before = module(vec![caller, callee]);
        let after = kept_in_values(&before, &[caller_info, callee_info], &INPUTS);
        // Of the caller, only the word nothing else reaches leaves memory; of the callee,
        // the word of its own frame.
        assert_eq!(memory_instrs(&before.functions[0]), 5);
        assert_eq!(memory_instrs(&after.functions[0]), 3);
        assert_eq!(memory_instrs(&before.functions[1]), 5);
        assert_eq!(memory_instrs(&after.functions[1]), 3);
    }

    /// A stack pointer that goes where the pass cannot follow keeps the whole frame in
    /// memory.
    #[test]
    fn a_stack_pointer_out_of_sight_keeps_the_frame_in_memory() {
        let mut w = Writer::default();
        let (x, y) = (w.value(U32), w.value(U32));
        let top = w.constant(TOP as u32);
        let word = w.at(top, -4);
        w.store(word, MemWidth::Word, x);
        // An address eight bytes or twelve below the top, by a multiplication.
        let one = w.constant(1);
        let bit = w.binary(BinOpV2::And, y, one);
        let two = w.constant(2);
        let scaled = w.binary(BinOpV2::Shl, bit, two);
        let moved = w.binary(BinOpV2::Sub, top, scaled);
        let other = w.at(moved, -4);
        w.store(other, MemWidth::Word, y);
        let read = w.load(word, MemWidth::Word, false, U32);
        let block = w.block(vec![x, y], TermV2::Return { val: read });
        let f = w.function(2, vec![block]);
        let info = StackInfo {
            root: Some(top),
            taken: Vec::new(),
            slots: vec![(top, -4, 0), (top, -8, -4)],
            indexed: Vec::new(),
        };
        let before = module(vec![f]);
        let after = kept_in_values(&before, &[info], &INPUTS);
        assert_eq!(memory_instrs(&after.functions[0]), 3);
    }

    /// Four words indexed by a value and two words beside them in one slot. A loop counts
    /// one of the two down, and reads and writes `by` bytes into the element the count
    /// and `x` pick. Also the sum that indexes.
    fn words_beside_an_array(by: i32) -> (FunctionV2, StackInfo, Indexed) {
        let mut w = Writer::default();
        let (x, y) = (w.value(U32), w.value(U32));
        let top = w.constant(TOP as u32);
        for element in 0..4 {
            let addr = w.at(top, -32 + 4 * element);
            let val = w.constant(0x0101_0101 * (element as u32 + 1));
            let val = w.binary(BinOpV2::Xor, val, y);
            w.store(addr, MemWidth::Word, val);
        }
        let left = w.at(top, -16);
        let rounds = w.constant(5);
        w.store(left, MemWidth::Word, rounds);
        let total = w.at(top, -12);
        w.store(total, MemWidth::Word, y);
        let args = vec![x, top];
        let entry = w.block(vec![x, y], TermV2::Jump { target: 1, args });

        let (x, sp) = (w.value(U32), w.value(U32));
        let left_at = w.at(sp, -16);
        let left = w.load(left_at, MemWidth::Word, false, U32);
        let picked = w.binary(BinOpV2::Add, x, left);
        let three = w.constant(3);
        let index = w.binary(BinOpV2::And, picked, three);
        let two = w.constant(2);
        let scaled = w.binary(BinOpV2::Shl, index, two);
        let sum = w.binary(BinOpV2::Add, sp, scaled);
        let element = w.at(sum, -32 + by);
        let held = w.load(element, MemWidth::Word, false, U32);
        let total_at = w.at(sp, -12);
        let total = w.load(total_at, MemWidth::Word, false, U32);
        let total = w.binary(BinOpV2::Add, total, held);
        w.store(total_at, MemWidth::Word, total);
        let mixed = w.binary(BinOpV2::Xor, held, total);
        w.store(element, MemWidth::Word, mixed);
        let one = w.constant(1);
        let next = w.binary(BinOpV2::Sub, left, one);
        w.store(left_at, MemWidth::Word, next);
        let again = w.block(
            vec![x, sp],
            TermV2::BrIf {
                cond: next,
                then_target: 1,
                then_args: vec![x, sp],
                else_target: 2,
                else_args: vec![sp],
            },
        );

        let end = w.value(U32);
        let total = w.at(end, -12);
        let total = w.load(total, MemWidth::Word, false, U32);
        let first = w.at(end, -32);
        let first = w.load(first, MemWidth::Word, false, U32);
        let left = w.at(end, -16);
        let left = w.load(left, MemWidth::Word, false, U32);
        let result = w.binary(BinOpV2::Xor, total, first);
        let result = w.binary(BinOpV2::Add, result, left);
        let done = w.block(vec![end], TermV2::Return { val: result });

        let info = StackInfo {
            root: Some(top),
            taken: Vec::new(),
            slots: vec![(top, -32, -8)],
            indexed: Vec::new(),
        };
        let indexed = Indexed {
            sum,
            base: sp,
            array: (-32, -16),
            stride: 4,
        };
        (w.function(2, vec![entry, again, done]), info, indexed)
    }

    /// Of a slot that holds an array indexed by a value, the array stays in memory and
    /// what is beside it does not.
    #[test]
    fn an_array_a_value_indexes_keeps_only_its_bytes_in_memory() {
        let (f, mut info, indexed) = words_beside_an_array(0);
        let before = module(vec![f]);
        assert_eq!(memory_instrs(&before.functions[0]), 15);
        // The lowering said nothing of the sum: the address reaches the whole slot.
        let after = kept_in_values(&before, &[info.clone()], &INPUTS);
        assert_eq!(memory_instrs(&after.functions[0]), 15);
        // The four stores of the elements, the element read and written, and the first.
        info.indexed.push(indexed);
        let after = kept_in_values(&before, &[info], &INPUTS);
        assert_eq!(memory_instrs(&after.functions[0]), 7);
    }

    /// An address that a constant takes out of the element it is of may be anywhere: here
    /// it reaches the count beside the array.
    #[test]
    fn an_address_moved_out_of_its_element_keeps_the_frame_in_memory() {
        for by in [-4, 4, 16] {
            let (f, mut info, indexed) = words_beside_an_array(by);
            info.indexed.push(indexed);
            let before = module(vec![f]);
            let after = kept_in_values(&before, &[info], &INPUTS);
            assert_eq!(after, before, "{by}");
        }
        // An element of a size the array is not a number of, or of none, is not one.
        for stride in [0, -4, 24] {
            let (f, mut info, indexed) = words_beside_an_array(0);
            info.indexed.push(Indexed { stride, ..indexed });
            let before = module(vec![f]);
            let after = kept_in_values(&before, &[info], &INPUTS);
            assert_eq!(after, before, "{stride}");
        }
        // An array that is not in a slot is not one either.
        let (f, mut info, indexed) = words_beside_an_array(0);
        info.indexed.push(Indexed {
            array: (-36, -16),
            ..indexed
        });
        let before = module(vec![f]);
        assert_eq!(kept_in_values(&before, &[info], &INPUTS), before);
    }

    /// An index that turns out a constant gives an address in the array, though the stack
    /// pointer plus the index is above the frame.
    #[test]
    fn a_constant_index_is_an_address_in_its_array() {
        let mut w = Writer::default();
        let (x, y) = (w.value(U32), w.value(U32));
        let top = w.constant(TOP as u32);
        for element in 0..4 {
            let addr = w.at(top, -32 + 4 * element);
            let val = w.constant(0x0101_0101 * (element as u32 + 1));
            let val = w.binary(BinOpV2::Xor, val, x);
            w.store(addr, MemWidth::Word, val);
        }
        let beside = w.at(top, -12);
        w.store(beside, MemWidth::Word, y);
        let index = w.constant(8);
        let sum = w.binary(BinOpV2::Add, top, index);
        let element = w.at(sum, -32);
        let third = w.load(element, MemWidth::Word, false, U32);
        let beside = w.load(beside, MemWidth::Word, false, U32);
        let result = w.binary(BinOpV2::Xor, third, beside);
        let block = w.block(vec![x, y], TermV2::Return { val: result });
        let mut info = StackInfo {
            root: Some(top),
            taken: Vec::new(),
            slots: vec![(top, -32, -8)],
            indexed: Vec::new(),
        };
        let before = module(vec![w.function(2, vec![block])]);
        assert_eq!(kept_in_values(&before, &[info.clone()], &INPUTS), before);
        info.indexed.push(Indexed {
            sum,
            base: top,
            array: (-32, -16),
            stride: 4,
        });
        let after = kept_in_values(&before, &[info], &INPUTS);
        assert_eq!(memory_instrs(&after.functions[0]), 0);
    }

    /// Two elements of two halves and a word each, and a word beside them: `x` picks the
    /// element and the half. The lowering gives the halves as `stride` bytes each.
    fn halves_in_elements(stride: i32) -> (FunctionV2, StackInfo) {
        let mut w = Writer::default();
        let (x, y) = (w.value(U32), w.value(U32));
        let top = w.constant(TOP as u32);
        for element in 0..2 {
            for half in 0..2 {
                let addr = w.at(top, -32 + 8 * element + 2 * half);
                let val = w.constant(0x1357 * (2 * element + half + 1) as u32);
                let val = w.binary(BinOpV2::Xor, val, y);
                w.store(addr, MemWidth::Half, val);
            }
            let addr = w.at(top, -28 + 8 * element);
            let val = w.constant(0x0F0F_0F0F << element);
            w.store(addr, MemWidth::Word, val);
        }
        let beside = w.at(top, -12);
        w.store(beside, MemWidth::Word, x);
        let one = w.constant(1);
        let element = w.binary(BinOpV2::And, x, one);
        let three = w.constant(3);
        let scaled = w.binary(BinOpV2::Shl, element, three);
        let outer = w.binary(BinOpV2::Add, top, scaled);
        let half = w.binary(BinOpV2::ShrU, x, one);
        let half = w.binary(BinOpV2::And, half, one);
        let scaled = w.binary(BinOpV2::Shl, half, one);
        let inner = w.binary(BinOpV2::Add, outer, scaled);
        let addr = w.at(inner, -32);
        let half = w.load(addr, MemWidth::Half, false, U32);
        let addr = w.at(outer, -28);
        let word = w.load(addr, MemWidth::Word, false, U32);
        let beside = w.load(beside, MemWidth::Word, false, U32);
        let result = w.binary(BinOpV2::Xor, half, word);
        let result = w.binary(BinOpV2::Add, result, beside);
        let block = w.block(vec![x, y], TermV2::Return { val: result });
        let indexed = vec![
            Indexed {
                sum: outer,
                base: top,
                array: (-32, -16),
                stride: 8,
            },
            Indexed {
                sum: inner,
                base: outer,
                array: (-32, -28),
                stride,
            },
        ];
        let info = StackInfo {
            root: Some(top),
            taken: Vec::new(),
            slots: vec![(top, -32, -8)],
            indexed,
        };
        (w.function(2, vec![block]), info)
    }

    /// An array in the elements of an array is in the bytes of the one it is in.
    #[test]
    fn an_array_in_an_element_is_read_in_the_element() {
        let (f, info) = halves_in_elements(2);
        let before = module(vec![f]);
        let after = kept_in_values(&before, &[info], &INPUTS);
        assert_eq!(memory_instrs(&before.functions[0]), 10);
        assert_eq!(memory_instrs(&after.functions[0]), 8);
        // A read wider than the element is not of the element.
        let (f, info) = halves_in_elements(1);
        let before = module(vec![f]);
        assert_eq!(kept_in_values(&before, &[info], &INPUTS), before);
    }

    #[test]
    fn within_i32_wraparound_keeps_frame_in_memory() {
        let mut w = Writer::default();
        let x = w.value(U32);
        let sp = w.constant(TOP as u32);
        let beside = w.at(sp, -8);
        let one = w.value(IntTy::U64);
        w.instrs.push(InstrV2::Const {
            dst: one,
            ty: IntTy::U64,
            val: 1,
        });
        w.store(beside, MemWidth::DWord, one);
        let sum = w.binary(BinOpV2::Add, sp, x);
        let ptr = w.at(sum, 0x7FFF_FFF8);
        let n99 = w.value(IntTy::U64);
        w.instrs.push(InstrV2::Const {
            dst: n99,
            ty: IntTy::U64,
            val: 99,
        });
        w.store(ptr, MemWidth::DWord, n99);
        let loaded = w.load(beside, MemWidth::DWord, false, IntTy::U64);
        let res = w.value(U32);
        w.instrs.push(InstrV2::Cast {
            dst: res,
            op: CastOp::Trunc,
            src_ty: IntTy::U64,
            dst_ty: U32,
            src: loaded,
        });
        let block = w.block(vec![x], TermV2::Return { val: res });
        let before = module(vec![w.function(1, vec![block])]);
        let info = StackInfo {
            root: Some(sp),
            taken: Vec::new(),
            slots: vec![(sp, -32, 0)],
            indexed: vec![Indexed {
                sum,
                base: sp,
                array: (-32, -16),
                stride: 4,
            }],
        };
        let mut after = before.clone();
        keep_frames_in_values(&mut after.functions, &[info]);
        let mem = vec![0u8; TOP as usize];
        let got = eval_v2_module(&after, 0, &[0x8000_0000], &mem, 10_000)
            .unwrap()
            .value;
        assert_eq!(got, 99);
    }

    #[test]
    fn at_i32_wraparound_keeps_oob_trap() {
        let mut w = Writer::default();
        let sp = w.constant(TOP as u32);
        let p = w.at(sp, -16);
        let q = w.at(p, 0x8000_0008u32 as i32);
        let n42 = w.value(IntTy::U64);
        w.instrs.push(InstrV2::Const {
            dst: n42,
            ty: IntTy::U64,
            val: 42,
        });
        w.store(q, MemWidth::DWord, n42);
        let v = w.load(q, MemWidth::DWord, false, IntTy::U64);
        let res = w.value(U32);
        w.instrs.push(InstrV2::Cast {
            dst: res,
            op: CastOp::Trunc,
            src_ty: IntTy::U64,
            dst_ty: U32,
            src: v,
        });
        let block = w.block(vec![], TermV2::Return { val: res });
        let before = module(vec![w.function(0, vec![block])]);
        let info = StackInfo {
            root: Some(sp),
            taken: Vec::new(),
            slots: vec![(sp, -16, 0)],
            indexed: Vec::new(),
        };
        let mut after = before.clone();
        keep_frames_in_values(&mut after.functions, &[info]);
        let mem = vec![0u8; TOP as usize];
        assert_eq!(
            eval_v2_module(&after, 0, &[], &mem, 10_000),
            eval_v2_module(&before, 0, &[], &mem, 10_000)
        );
    }

    #[test]
    fn pointer_formed_at_or_above_sp_escaping_below_keeps_frame() {
        for (start, sub) in [(0i32, 4i32), (4i32, 8i32)] {
            let mut w = Writer::default();
            let (sp, zero) = (w.value(U32), w.value(U32));
            let x_addr = w.at(sp, -4);
            let one = w.constant(1);
            w.store(x_addr, MemWidth::Word, one);
            let p = w.at(sp, start);
            let q = w.at(p, -sub);
            let z = w.binary(BinOpV2::Add, q, zero);
            let n99 = w.constant(99);
            w.store(z, MemWidth::Word, n99);
            let v = w.load(x_addr, MemWidth::Word, false, U32);
            let block = w.block(vec![sp, zero], TermV2::Return { val: v });
            let before = module(vec![w.function(2, vec![block])]);
            let info = StackInfo {
                root: Some(sp),
                taken: Vec::new(),
                slots: vec![(sp, -8, 0)],
                indexed: Vec::new(),
            };
            let mut after = before.clone();
            keep_frames_in_values(&mut after.functions, &[info]);
            let mem = vec![0u8; TOP as usize];
            let got = eval_v2_module(&after, 0, &[TOP, 0], &mem, 10_000)
                .unwrap()
                .value;
            assert_eq!(got, 99, "start={start}, sub={sub}");
        }
    }

    #[test]
    fn pointer_formed_at_sp_zero_escapes_top_slot() {
        let mut w = Writer::default();
        let (sp, neg4) = (w.value(U32), w.value(U32));
        let x_addr = w.at(sp, -4);
        let one = w.constant(1);
        w.store(x_addr, MemWidth::Word, one);
        let p = w.at(sp, 0);
        let z = w.binary(BinOpV2::Add, p, neg4);
        let n99 = w.constant(99);
        w.store(z, MemWidth::Word, n99);
        let v = w.load(x_addr, MemWidth::Word, false, U32);
        let block = w.block(vec![sp, neg4], TermV2::Return { val: v });
        let before = module(vec![w.function(2, vec![block])]);
        let info = StackInfo {
            root: Some(sp),
            taken: Vec::new(),
            slots: vec![(sp, -8, 0)],
            indexed: Vec::new(),
        };
        let mut after = before.clone();
        keep_frames_in_values(&mut after.functions, &[info]);
        let mem = vec![0u8; TOP as usize];
        let got = eval_v2_module(&after, 0, &[TOP, (-4i32) as u32 as u64], &mem, 10_000)
            .unwrap()
            .value;
        assert_eq!(got, 99);
    }

    #[test]
    fn misaligned_frame_access_keeps_trap() {
        let mut w = Writer::default();
        let x = w.value(U32);
        let sp = w.constant(TOP as u32);
        let addr = w.at(sp, -15);
        w.store(addr, MemWidth::Word, x);
        let v = w.load(addr, MemWidth::Word, false, U32);
        let block = w.block(vec![x], TermV2::Return { val: v });
        let before = module(vec![w.function(1, vec![block])]);
        let info = StackInfo {
            root: Some(sp),
            taken: Vec::new(),
            slots: vec![(sp, -16, 0)],
            indexed: Vec::new(),
        };
        let mut after = before.clone();
        keep_frames_in_values(&mut after.functions, &[info]);
        let mem = vec![0u8; TOP as usize];
        assert_eq!(
            eval_v2_module(&after, 0, &[42], &mem, 10_000),
            eval_v2_module(&before, 0, &[42], &mem, 10_000)
        );
    }

    #[test]
    fn prune_keeps_stack_info_slots_alive() {
        use super::super::prune;
        // Callee(arg): stores 99 at arg + 8.
        let mut cw = Writer::default();
        let carg = cw.value(U32);
        let dst = cw.at(carg, 8);
        let n99 = cw.constant(99);
        cw.store(dst, MemWidth::Word, n99);
        let cblock = cw.block(vec![carg], TermV2::Return { val: n99 });
        let callee = cw.function(1, vec![cblock]);

        // Caller: loop header has duplicate sp params `[own_sp, dead_sp]`;
        // `dead_sp` owns slot [-16, 0), `own_sp` owns narrower [-16, -8) and [-8, 0).
        let mut w = Writer::default();
        let flag = w.value(U32);
        let root_sp = w.constant(TOP as u32);
        let entry = w.block(
            vec![flag],
            TermV2::Jump {
                target: 1,
                args: vec![flag, root_sp, root_sp],
            },
        );
        let (f2, own_sp, dead_sp) = (w.value(U32), w.value(U32), w.value(U32));
        let a = w.at(own_sp, -16);
        let b = w.at(own_sp, -8);
        let one = w.constant(1);
        let two = w.constant(2);
        w.store(a, MemWidth::Word, one);
        w.store(b, MemWidth::Word, two);
        w.call(1, &[a]);
        let res = w.load(b, MemWidth::Word, false, U32);
        let zero = w.constant(0);
        let loop_bb = w.block(
            vec![f2, own_sp, dead_sp],
            TermV2::BrIf {
                cond: f2,
                then_target: 1,
                then_args: vec![zero, own_sp, dead_sp],
                else_target: 2,
                else_args: vec![res],
            },
        );
        let ret_v = w.value(U32);
        let done = w.block(vec![ret_v], TermV2::Return { val: ret_v });
        let caller = w.function(1, vec![entry, loop_bb, done]);

        let mut m = module(vec![caller, callee]);
        let mut info = StackInfo {
            root: Some(root_sp),
            taken: vec![dead_sp],
            slots: vec![(dead_sp, -16, 0), (own_sp, -16, -8), (own_sp, -8, 0)],
            indexed: Vec::new(),
        };
        let mem = vec![0u8; TOP as usize];
        let want = eval_v2_module(&m, 0, &[0], &mem, 10_000).unwrap().value;
        assert_eq!(want, 99);
        prune::drop_unread_with_stack(&mut m.functions[0], &mut info);
        keep_frames_in_values(&mut m.functions, &[info, StackInfo::default()]);
        let got = eval_v2_module(&m, 0, &[0], &mem, 10_000).unwrap().value;
        assert_eq!(got, 99);
    }
}
