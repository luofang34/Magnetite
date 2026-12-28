pub fn probe(x: u32) -> u32 {
    let a = [5u32, 6, 7, 8];
    a[(x & 7) as usize]
}
