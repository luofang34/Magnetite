pub fn probe(x: u32) -> u32 {
    let y = (x as i64).wrapping_mul(-3).wrapping_add(5);
    (y >> 2) as u32
}
