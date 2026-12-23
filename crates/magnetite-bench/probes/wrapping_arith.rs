pub fn probe(x: u32) -> u32 {
    x.wrapping_mul(3).wrapping_add(7) ^ (x >> 3)
}
