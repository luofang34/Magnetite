//! Block placement shared by the native code generators (untrusted heuristics).

use magnetite_ir_v2::{FunctionV2, TermV2};

pub(crate) fn term_edges(term: &TermV2) -> Vec<(usize, &[u32])> {
    match term {
        TermV2::Jump { target, args } => vec![(*target as usize, args.as_slice())],
        TermV2::BrIf {
            then_target,
            then_args,
            else_target,
            else_args,
            ..
        } => vec![
            (*then_target as usize, then_args.as_slice()),
            (*else_target as usize, else_args.as_slice()),
        ],
        TermV2::Return { .. } | TermV2::Trap => Vec::new(),
    }
}

/// Loop nesting depth of every block (natural loops of DFS back edges).
fn loop_depths(succs: &[Vec<usize>]) -> Vec<u32> {
    let n = succs.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, ss) in succs.iter().enumerate() {
        for &s in ss {
            preds[s].push(b);
        }
    }
    // Iterative DFS; state 1 = on the DFS stack, 2 = finished.
    let mut state = vec![0u8; n];
    let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    state[0] = 1;
    while let Some(top) = stack.len().checked_sub(1) {
        let (b, i) = stack[top];
        if i < succs[b].len() {
            stack[top].1 += 1;
            let s = succs[b][i];
            if state[s] == 0 {
                state[s] = 1;
                stack.push((s, 0));
            } else if state[s] == 1 {
                latches[s].push(b);
            }
        } else {
            state[b] = 2;
            stack.pop();
        }
    }
    let mut depth = vec![0u32; n];
    for h in 0..n {
        if latches[h].is_empty() {
            continue;
        }
        let mut in_loop = vec![false; n];
        in_loop[h] = true;
        let mut work = latches[h].clone();
        while let Some(x) = work.pop() {
            if !in_loop[x] {
                in_loop[x] = true;
                work.extend_from_slice(&preds[x]);
            }
        }
        for b in 0..n {
            if in_loop[b] {
                depth[b] += 1;
            }
        }
    }
    depth
}

/// Greedy trace layout: after each block, place its most promising unplaced successor.
fn layout_order(f: &FunctionV2, succs: &[Vec<usize>], depth: &[u32]) -> Vec<usize> {
    let n = succs.len();
    let mut n_preds = vec![0u32; n];
    for ss in succs {
        for &s in ss {
            n_preds[s] += 1;
        }
    }
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut cur = 0usize;
    placed[0] = true;
    order.push(0);
    while order.len() < n {
        let mut best: Option<(usize, (u32, bool, bool))> = None;
        for &s in &succs[cur] {
            if placed[s] {
                continue;
            }
            let key = (
                depth[s],
                !matches!(f.blocks[s].term, TermV2::Trap),
                n_preds[s] == 1,
            );
            if best.map_or(true, |(_, k)| key > k) {
                best = Some((s, key));
            }
        }
        let next = match best {
            Some((s, _)) => s,
            None => (0..n).find(|&b| !placed[b]).unwrap(),
        };
        placed[next] = true;
        order.push(next);
        cur = next;
    }
    order
}

pub(crate) struct Cfg {
    pub(crate) order: Vec<usize>,
    /// Block placed immediately after each block, if any.
    pub(crate) next: Vec<Option<usize>>,
    /// Estimated execution frequency.
    pub(crate) freq: Vec<u64>,
}

impl Cfg {
    pub(crate) fn new(f: &FunctionV2) -> Self {
        let succs: Vec<Vec<usize>> = f
            .blocks
            .iter()
            .map(|b| term_edges(&b.term).into_iter().map(|(t, _)| t).collect())
            .collect();
        let depth = loop_depths(&succs);
        let order = layout_order(f, &succs, &depth);
        let mut next = vec![None; f.blocks.len()];
        for w in order.windows(2) {
            next[w[0]] = Some(w[1]);
        }
        let freq = depth.iter().map(|&d| 8u64.pow(d.min(6))).collect();
        Cfg { order, next, freq }
    }
}
