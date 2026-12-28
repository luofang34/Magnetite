pub fn probe(x: u32) -> u32 {
    let a = x.checked_mul(3).unwrap_or(1);
    let b = x.checked_sub(10).unwrap_or(2);
    let c = 1000u32.checked_div(x).unwrap_or(3);
    let d = (x as i32).checked_neg().unwrap_or(4) as u32;
    let e = (x as i32).checked_abs().map_or(5, |v| v as u32);
    a ^ b.rotate_left(8) ^ c.rotate_left(16) ^ d.rotate_left(24) ^ e
}
