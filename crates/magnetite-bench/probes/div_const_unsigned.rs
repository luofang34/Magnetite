#[inline(never)]
fn wide(x: u32) -> u32 {
    let mut h = x / 3 ^ x % 3;
    h = h.rotate_left(5) ^ x / 5 ^ x % 7;
    h = h.rotate_left(5) ^ x / 10 ^ x % 10;
    h = h.rotate_left(5) ^ x / 11 ^ x % 12;
    h = h.rotate_left(5) ^ x / 60 ^ x % 100;
    h = h.rotate_left(5) ^ x / 641 ^ x % 1000;
    h = h.rotate_left(5) ^ x / 3600 ^ x % 65_535;
    h = h.rotate_left(5) ^ x / 65_537 ^ x % 1_000_000_007;
    h = h.rotate_left(5) ^ x / 0x8000_0001 ^ x % 0xFFFF_FFFF;
    h.rotate_left(5) ^ x / 0x7FFF_FFFF ^ x % 0xFFFF_FFFB
}

#[inline(never)]
fn narrow(x: u32) -> u32 {
    let (b, w) = (x as u8, x as u16);
    let mut h = (b / 3) as u32 ^ ((b % 7) as u32) << 8;
    h = h.rotate_left(7) ^ (b / 10) as u32 ^ ((b % 10) as u32) << 8;
    h = h.rotate_left(7) ^ (b / 100) as u32 ^ ((b % 255) as u32) << 8;
    h = h.rotate_left(7) ^ (w / 7) as u32 ^ ((w % 10) as u32) << 16;
    h = h.rotate_left(7) ^ (w / 641) as u32 ^ ((w % 1000) as u32) << 16;
    h.rotate_left(7) ^ (w / 65_535) as u32 ^ ((w % 32_769) as u32) << 16
}

pub fn probe(x: u32) -> u32 {
    let mut h = 0u32;
    for step in 0..6u32 {
        // Around the multiples of the divisors, and across the whole width.
        let v = x.wrapping_mul(0x9E37_79B9).rotate_left(step * 5) ^ step;
        h = h.rotate_left(3) ^ wide(v) ^ wide(x.wrapping_add(step)) ^ wide(!x - step);
        h = h.rotate_left(3) ^ narrow(v) ^ narrow(x + step);
    }
    h
}
