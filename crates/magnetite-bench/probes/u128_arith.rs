pub fn probe(x: u32) -> u32 {
    let y = (x as u128) << 70;
    (y >> 68) as u32
}
