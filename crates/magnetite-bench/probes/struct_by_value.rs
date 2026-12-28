pub struct P {
    x: u32,
    y: u64,
}

#[inline(never)]
fn area(p: P) -> u32 {
    p.x.wrapping_mul(p.y as u32)
}

pub fn probe(x: u32) -> u32 {
    area(P { x, y: 3 })
}
