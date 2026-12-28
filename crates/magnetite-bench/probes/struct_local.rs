struct P {
    x: u32,
    y: u32,
}

pub fn probe(x: u32) -> u32 {
    let p = P { x, y: 3 };
    p.x.wrapping_mul(p.y)
}
