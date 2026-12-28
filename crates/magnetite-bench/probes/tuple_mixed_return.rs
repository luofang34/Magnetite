#[inline(never)]
fn split(x: u32) -> (bool, u8, i16, bool) {
    (x & 1 == 1, (x >> 8) as u8, (x >> 16) as i16, x > 100)
}

pub fn probe(x: u32) -> u32 {
    let (a, b, c, d) = split(x);
    (a as u32) | (b as u32) << 1 | ((c as i32) as u32) << 9 | (d as u32) << 31
}
