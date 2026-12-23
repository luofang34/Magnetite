pub fn probe(x: u32) -> u32 {
    ((x & 0xFFFF) as f32 * 1.5) as u32
}
