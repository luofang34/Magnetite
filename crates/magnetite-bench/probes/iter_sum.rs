pub fn probe(x: u32) -> u32 {
    let a = [x & 0xFFFF, 2, 3, 4];
    a.iter().sum()
}
