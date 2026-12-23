pub fn probe(x: u32) -> u32 {
    x.rotate_left(7) ^ x.rotate_right(3) ^ (x as u64).rotate_left(x & 63) as u32
}
