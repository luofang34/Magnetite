pub fn probe(x: u32) -> u32 {
    let b = (x as u8).rotate_left(x >> 8) as u32;
    let h = (x as u16).rotate_right(x >> 3) as u32;
    let w = x.rotate_left(x >> 27) ^ x.rotate_right(32);
    let i = (x as i32).rotate_left(5) as u32;
    b ^ h << 8 ^ w ^ i
}
