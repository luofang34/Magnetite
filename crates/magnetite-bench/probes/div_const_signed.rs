#[inline(never)]
fn wide(x: i32) -> i32 {
    let mut h = x / 3 ^ x % 3;
    h = h.rotate_left(5) ^ x / -3 ^ x % -7;
    h = h.rotate_left(5) ^ x / 10 ^ x % 10;
    h = h.rotate_left(5) ^ x / -10 ^ x % -100;
    h = h.rotate_left(5) ^ x / 641 ^ x % 1000;
    h = h.rotate_left(5) ^ x / -8 ^ x % -16;
    h = h.rotate_left(5) ^ x / 0x7FFF_FFFF ^ x % 0x7FFF_FFFF;
    h = h.rotate_left(5) ^ x.wrapping_div(-1) ^ x.wrapping_rem(-1);
    h.rotate_left(5) ^ x / i32::MIN ^ x % i32::MIN
}

#[inline(never)]
fn narrow(x: u32) -> u32 {
    let (b, w) = (x as i8, x as i16);
    let mut h = (b / 3) as u32 ^ ((b % 7) as u32) << 8;
    h = h.rotate_left(7) ^ (b / -10) as u32 ^ ((b % 10) as u32) << 8;
    h = h.rotate_left(7) ^ (b / 127) as u32 ^ ((b % -128) as u32) << 8;
    h = h.rotate_left(7) ^ (w / -7) as u32 ^ ((w % 10) as u32) << 16;
    h = h.rotate_left(7) ^ (w / 641) as u32 ^ ((w % -1000) as u32) << 16;
    h.rotate_left(7) ^ (w / 32_767) as u32 ^ ((w % i16::MIN) as u32) << 16
}

pub fn probe(x: u32) -> u32 {
    let mut h = 0u32;
    for step in 0..6u32 {
        let v = x.wrapping_mul(0x9E37_79B9).rotate_left(step * 5) ^ step;
        let around = (x as i32).wrapping_sub(step as i32);
        h = h.rotate_left(3) ^ wide(v as i32) as u32 ^ wide(around) as u32;
        h = h.rotate_left(3) ^ wide(i32::MIN.wrapping_add(x as i32)) as u32;
        h = h.rotate_left(3) ^ narrow(v) ^ narrow(x + step) ^ narrow(0x8000 + x);
    }
    h
}
