pub fn probe(x: u32) -> u32 {
    let s = if x & 1 == 0 { "even" } else { "odd!!" };
    s.len() as u32
}
