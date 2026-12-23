#[inline(never)]
fn wide(a: i64, b: u64) -> u64 {
    let mut out = a.saturating_mul(1 << 20) as u64;
    out = out.rotate_left(9) ^ a.checked_mul(-1).map_or(0xA1, |v| v as u64);
    out = out.rotate_left(9) ^ a.checked_mul(1_000_000_007).map_or(0xB2, |v| v as u64);
    out = out.rotate_left(9) ^ a.checked_mul(-3).map_or(0xC3, |v| v as u64);
    out = out.rotate_left(9) ^ a.checked_mul(i64::MIN).map_or(0xD4, |v| v as u64);
    out = out.rotate_left(9) ^ b.checked_mul(10).unwrap_or(0xE5);
    out = out.rotate_left(9) ^ b.checked_mul(1 << 33).unwrap_or(0xF6);
    out = out.rotate_left(9) ^ b.saturating_mul(0x1_0000_0001);
    out.rotate_left(9) ^ b.checked_mul(0).unwrap_or(1) ^ b.checked_mul(1).unwrap_or(2)
}

pub fn probe(x: u32) -> u32 {
    let mut out = 0u64;
    for step in 0..6u32 {
        // Values of every length and sign, and the ends of both types.
        let b = (u64::from(x) << 32 | u64::from(!x)).rotate_left(step * 11) >> (step * 9);
        let a = b as i64 ^ -(i64::from(step & 1));
        out = out.rotate_left(5) ^ wide(a, b) ^ wide(i64::MIN + i64::from(x), u64::MAX - b);
        out = out.rotate_left(5) ^ wide(i64::MAX - i64::from(x), u64::MAX / 10 + u64::from(step));
        out = out.rotate_left(5) ^ wide(i64::MAX / 3 + i64::from(step) - 2, b >> 31);
    }
    out as u32 ^ (out >> 32) as u32
}
