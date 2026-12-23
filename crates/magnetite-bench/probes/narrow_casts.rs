pub fn probe(x: u32) -> u32 {
    let a = x as u8 as i8 as i32;
    let b = x as u16 as i16 as i64;
    (a as u32) ^ (b as u32)
}
