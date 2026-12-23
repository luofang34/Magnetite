fn add(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

fn sub(a: u32, b: u32) -> u32 {
    a.wrapping_sub(b)
}

fn mix(a: u32, b: u32) -> u32 {
    (a ^ b).rotate_left(b & 31)
}

fn pick(a: u32, b: u32) -> u32 {
    if a & 1 == 0 { a } else { b }
}

static OPS: [fn(u32, u32) -> u32; 4] = [add, sub, mix, pick];

#[inline(never)]
fn fold(op: fn(u32, u32) -> u32, seed: u32, rounds: u32) -> u32 {
    let mut acc = seed;
    let mut i = 0;
    while i < rounds {
        acc = op(acc, i.wrapping_mul(0x9e37_79b9) ^ seed);
        i += 1;
    }
    acc
}

#[inline(never)]
fn choose(x: u32) -> Option<fn(u32, u32) -> u32> {
    if x % 5 == 0 {
        None
    } else {
        Some(OPS[(x % 3) as usize])
    }
}

pub fn probe(x: u32) -> u32 {
    let mut total = 0u32;
    let mut i = 0;
    while i < 4 {
        total = total.wrapping_add(fold(OPS[((x >> i) & 3) as usize], x ^ i, 5));
        i += 1;
    }
    match choose(x) {
        Some(op) => total ^ op(x, total),
        None => total.wrapping_add(17),
    }
}
