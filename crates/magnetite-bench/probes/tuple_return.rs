#[inline(never)]
fn pair(x: u32) -> (u32, u32) {
    (x, x.wrapping_mul(2))
}

pub fn probe(x: u32) -> u32 {
    let (a, b) = pair(x);
    a.wrapping_add(b)
}
