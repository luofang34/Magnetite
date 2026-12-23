pub fn probe(x: u32) -> u32 {
    x.count_ones() + x.leading_zeros() * 64 + x.trailing_zeros() * 4096
}
