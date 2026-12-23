struct Pair {
    a: u32,
    b: u32,
}

pub fn probe(x: u32) -> u32 {
    let mut p = Pair { a: x, b: !x >> 3 };
    if x & 8 != 0 {
        core::mem::swap(&mut p.a, &mut p.b);
    }
    p.a.wrapping_sub(p.b)
}
