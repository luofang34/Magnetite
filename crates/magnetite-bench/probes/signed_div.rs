pub fn probe(x: u32) -> u32 {
    let y = x as i32;
    (1_000_000 / y) as u32 ^ (1_000_000 % y) as u32
}
