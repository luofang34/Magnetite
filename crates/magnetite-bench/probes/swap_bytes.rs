pub fn probe(x: u32) -> u32 {
    x.swap_bytes() ^ (x as u16).swap_bytes() as u32
}
