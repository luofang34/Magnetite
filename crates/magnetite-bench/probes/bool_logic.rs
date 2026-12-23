pub fn probe(x: u32) -> u32 {
    let a = x > 3;
    let b = x & 1 == 0;
    if a && !b || x == 9 {
        1
    } else {
        0
    }
}
