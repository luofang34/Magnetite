pub fn probe(x: u32) -> u32 {
    let a = (x as i64) << 31;
    let b = (x as i32 as i64).wrapping_mul(-7);
    let lo = a.min(b);
    let hi = a.max(b);
    let n = (x as i8).max(-3).min(100) as u8 as u32;
    (lo as u32) ^ ((hi >> 32) as u32) ^ n ^ ((x as u64).max(1 << 33) >> 30) as u32
}
