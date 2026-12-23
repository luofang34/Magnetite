pub fn probe(x: u32) -> u32 {
    let mut s = 0u32;
    for i in 0..(x & 0xFF) {
        s = s.wrapping_add(i ^ x);
    }
    s
}
