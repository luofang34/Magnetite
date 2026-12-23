#[inline(never)]
fn parse(x: u32) -> Result<u32, u8> {
    if x & 1 == 0 {
        Ok(x >> 1)
    } else {
        Err(x as u8)
    }
}

#[inline(never)]
fn twice(x: u32) -> Result<u32, u8> {
    let a = parse(x)?;
    let b = parse(a)?;
    Ok(a.wrapping_add(b))
}

pub fn probe(x: u32) -> u32 {
    match twice(x) {
        Ok(v) => v,
        Err(e) => 0x8000_0000 | e as u32,
    }
}
