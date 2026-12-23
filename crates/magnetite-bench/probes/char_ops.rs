pub fn probe(x: u32) -> u32 {
    let c = (b'a' + (x % 26) as u8) as char;
    c as u32 + c.is_ascii_lowercase() as u32
}
