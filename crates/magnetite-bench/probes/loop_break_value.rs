pub fn probe(x: u32) -> u32 {
    let mut i = x;
    loop {
        if i & 1 == 1 {
            break i * 2;
        }
        i += 1;
    }
}
