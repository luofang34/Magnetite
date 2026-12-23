#[inline(never)]
fn narrow(x: u32, y: u32) -> u32 {
    let (a, b) = (x as u8, y as u8);
    let (c, d) = (x as i8, y as i8);
    let (e, f) = (x as u16, y as u16);
    let (g, h) = (x as i16, y as i16);
    let mut out = 0u32;
    out = out.rotate_left(5) ^ a.checked_mul(b).map_or(0xA1, u32::from);
    out = out.rotate_left(5) ^ c.checked_mul(d).map_or(0xB2, |v| v as u32);
    out = out.rotate_left(5) ^ e.checked_mul(f).map_or(0xC3, u32::from);
    out = out.rotate_left(5) ^ g.checked_mul(h).map_or(0xD4, |v| v as u32);
    out = out.rotate_left(5) ^ a.checked_mul(10).map_or(0xE5, u32::from);
    out = out.rotate_left(5) ^ c.checked_mul(-3).map_or(0xF6, |v| v as u32);
    out = out.rotate_left(5) ^ e.checked_mul(641).map_or(0x17, u32::from);
    out.rotate_left(5) ^ g.checked_mul(-128).map_or(0x28, |v| v as u32)
}

#[inline(never)]
fn wide(x: u32, y: u32) -> u32 {
    let (c, d) = (x as i32, y as i32);
    let mut out = 0u32;
    out = out.rotate_left(5) ^ x.checked_mul(y).unwrap_or(0xA1A1);
    out = out.rotate_left(5) ^ c.checked_mul(d).map_or(0xB2B2, |v| v as u32);
    out = out.rotate_left(5) ^ x.checked_mul(10).unwrap_or(0xC3C3);
    out = out.rotate_left(5) ^ c.checked_mul(-7).map_or(0xD4D4, |v| v as u32);
    out = out.rotate_left(5) ^ c.checked_mul(i32::MIN).map_or(0xE5E5, |v| v as u32);
    out = out.rotate_left(5) ^ x.saturating_mul(y) ^ c.saturating_mul(d) as u32;
    let (p, o) = x.overflowing_mul(0x9E37_79B9);
    let (q, r) = c.overflowing_mul(d ^ 0x55);
    out.rotate_left(5) ^ p ^ q as u32 ^ u32::from(o) << 7 ^ u32::from(r) << 9
}

pub fn probe(x: u32) -> u32 {
    let mut out = 0u32;
    for step in 0..5u32 {
        // Factors of every length and sign, and pairs around where the product fits.
        let y = x.rotate_left(step * 7) >> (step * 6);
        let near = (0xFFFF_FFFFu32 / x.max(1)).wrapping_add(step).wrapping_sub(2);
        out = out.rotate_left(3) ^ wide(x, y) ^ wide(x, near) ^ wide(!x, y ^ 0x8000_0000);
        out = out.rotate_left(3) ^ wide(x.wrapping_neg(), near >> 1) ^ wide(0x8000_0000, y);
        out = out.rotate_left(3) ^ narrow(x, y) ^ narrow(!x, step ^ 0xFFFF) ^ narrow(x >> 3, x);
    }
    out
}
