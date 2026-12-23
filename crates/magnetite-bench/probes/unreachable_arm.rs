pub fn probe(x: u32) -> u32 {
    match x & 1 {
        0 => 4,
        1 => 5,
        _ => unreachable!(),
    }
}
