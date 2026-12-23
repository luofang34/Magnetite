pub fn probe(x: u32) -> u32 {
    let w = (x as u64) << 9 | 0x0123_4567_0000_0000;
    let r = w.swap_bytes() ^ w.reverse_bits();
    (r as u32) ^ ((r >> 32) as u32) ^ x.reverse_bits() ^ (x as u8).reverse_bits() as u32
        ^ ((x as u16).reverse_bits() as u32) << 8
}
