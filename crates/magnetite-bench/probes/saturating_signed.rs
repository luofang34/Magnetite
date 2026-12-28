pub fn probe(x: u32) -> u32 {
    let a = x as i32;
    let s = a.saturating_sub(i32::MAX).saturating_add(a) as u32;
    let n = (x as i8).saturating_sub(100).saturating_add((x >> 8) as i8) as u8 as u32;
    let w = (a as i64).saturating_mul(1 << 20).saturating_add(i64::MAX - 5) as u32;
    let u = (x as u16).saturating_add(0xFF00).saturating_sub((x >> 16) as u16) as u32;
    s ^ n << 4 ^ w ^ u << 12
}
