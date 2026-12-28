pub fn probe(x: u32) -> u32 {
    let y = (x as u64) << 20 | 12345;
    ((y / 7) ^ (y % 1000)) as u32
}
