struct W {
    big: u64,
    small: i16,
    tiny: i8,
    flag: bool,
    ch: char,
}

#[inline(never)]
fn touch(w: &mut W, x: u32) {
    w.big = w.big.wrapping_mul(0x1_0000_0001).wrapping_add(x as u64);
    w.small = w.small.wrapping_sub(x as i16);
    w.tiny = w.tiny.wrapping_add((x >> 8) as i8);
    w.flag = !w.flag;
    w.ch = if w.ch == 'a' { 'z' } else { 'a' };
}

pub fn probe(x: u32) -> u32 {
    let mut w = W {
        big: 0xDEAD_BEEF_0000_0001,
        small: -5,
        tiny: 100,
        flag: x & 4 == 0,
        ch: if x & 1 == 0 { 'a' } else { 'q' },
    };
    touch(&mut w, x);
    ((w.big >> 20) as u32)
        .wrapping_add(w.small as u32)
        .wrapping_add((w.tiny as i32) as u32)
        .wrapping_add(w.flag as u32)
        .wrapping_add(w.ch as u32)
}
