pub fn probe(x: u32) -> u32 {
    let mut s = 0u32;
    let mut i = 0u32;
    while i < (x & 0xFF) {
        s = s.wrapping_add(i ^ x);
        i += 1;
    }
    s
}
