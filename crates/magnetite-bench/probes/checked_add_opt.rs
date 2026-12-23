pub fn probe(x: u32) -> u32 {
    x.checked_add(0xFFFF_FFF0).unwrap_or(5)
}
