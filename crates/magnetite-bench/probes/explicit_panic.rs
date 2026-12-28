pub fn probe(x: u32) -> u32 {
    if x == 0xDEAD {
        panic!()
    }
    x
}
