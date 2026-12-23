#[derive(Clone, Copy)]
enum Op {
    Add,
    Sub,
    Xor,
}

#[inline(never)]
fn pick(x: u32) -> Op {
    match x % 3 {
        0 => Op::Add,
        1 => Op::Sub,
        _ => Op::Xor,
    }
}

pub fn probe(x: u32) -> u32 {
    match pick(x) {
        Op::Add => x.wrapping_add(1),
        Op::Sub => x.wrapping_sub(1),
        Op::Xor => x ^ 1,
    }
}
