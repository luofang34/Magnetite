#[inline(never)]
fn narrow(x: u32) -> u32 {
    let (b, w) = (x as u8, x as u16);
    let mut h = b.wrapping_mul(255) as u32 ^ (b.wrapping_mul(171) as u32) << 8;
    h ^= (w.wrapping_mul(0xFFFF) as u32) << 16 ^ (w.wrapping_mul(40_503) as u32) << 4;
    h ^ ((x as i8).wrapping_mul(-3) as u32) << 12 ^ ((x as i16).wrapping_mul(-641) as u32) << 3
}

#[inline(never)]
fn wide(x: u64) -> u64 {
    let mut h = x.wrapping_mul(0xFFFF_FFFF_FFFF_FFFF) ^ x.wrapping_mul(0x0101_0101_0101_0101);
    h = h.rotate_left(9) ^ x.wrapping_mul(0x1_0000_0001) ^ x.wrapping_mul(1_000_000_007);
    h.rotate_left(9) ^ x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (x as i64).wrapping_mul(-10) as u64
}

pub fn probe(x: u32) -> u32 {
    let mut h = x.wrapping_mul(0xFFFF_FFFF) ^ x.wrapping_mul(0x9E37_79B9);
    h = h.rotate_left(5) ^ x.wrapping_mul(1_664_525) ^ x.wrapping_mul(0x0100_0193);
    h = h.rotate_left(5) ^ x.wrapping_mul(10) ^ x.wrapping_mul(0xAAAA_AAAB);
    h = h.rotate_left(5) ^ (x as i32).wrapping_mul(-7) as u32 ^ x.wrapping_mul(0x8000_0000);
    let w = wide(u64::from(x) << 17 | u64::from(!x));
    h ^ narrow(x) ^ narrow(!x) ^ w as u32 ^ (w >> 32) as u32
}
