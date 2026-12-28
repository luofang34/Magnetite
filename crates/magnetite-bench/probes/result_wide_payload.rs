#[inline(never)]
fn parse(x: u32) -> Result<(u64, u32), (u8, u64)> {
    if x % 3 == 0 {
        Err((x as u8, (x as u64) << 20))
    } else {
        Ok(((x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), x >> 2))
    }
}

pub fn probe(x: u32) -> u32 {
    match parse(x) {
        Ok((a, b)) => (a >> 29) as u32 ^ b,
        Err((c, d)) => (c as u32).wrapping_add((d >> 16) as u32),
    }
}
