struct In {
    a: u16,
    b: u8,
}

struct Out {
    i: In,
    k: u32,
}

pub fn probe(x: u32) -> u32 {
    let o = Out { i: In { a: x as u16, b: 3 }, k: x };
    (o.i.a as u32 + o.i.b as u32).wrapping_add(o.k)
}
