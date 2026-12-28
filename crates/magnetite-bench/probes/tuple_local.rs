pub fn probe(x: u32) -> u32 {
    let t = (x, x.wrapping_add(1));
    t.0 ^ t.1
}
