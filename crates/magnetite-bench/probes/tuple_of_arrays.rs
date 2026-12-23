#[inline(never)]
fn build(x: u32) -> ([u16; 3], u32, [u8; 5]) {
    (
        [x as u16, (x >> 5) as u16, (x >> 11) as u16],
        x ^ 0xA5A5_A5A5,
        [x as u8, 1, (x >> 8) as u8, 3, (x >> 24) as u8],
    )
}

pub fn probe(x: u32) -> u32 {
    let (a, b, c) = build(x);
    let i = (x % 3) as usize;
    let j = (x % 5) as usize;
    (a[i] as u32).wrapping_mul(31).wrapping_add(b) ^ (c[j] as u32) << 8 ^ c[4] as u32
}
