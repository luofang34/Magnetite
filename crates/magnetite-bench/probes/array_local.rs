pub fn probe(x: u32) -> u32 {
    let a = [1u32, 2, 3, x];
    a[(x & 3) as usize]
}
