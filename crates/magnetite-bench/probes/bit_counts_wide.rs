pub fn probe(x: u32) -> u32 {
    let w = (x as u64) << 13 | (x as u64) << 40;
    let b = x as u8;
    let h = (x >> 4) as u16;
    w.count_ones()
        + w.leading_zeros() * 3
        + w.trailing_zeros() * 5
        + b.leading_zeros() * 7
        + b.trailing_zeros() * 11
        + h.count_ones() * 13
        + h.leading_zeros() * 17
        + (x as i32).leading_ones() * 19
        + (x as i16).trailing_ones() * 23
}
