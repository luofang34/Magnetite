fn nudge<T: Copy>(v: &mut T, by: T, f: fn(T, T) -> T) {
    *v = f(*v, by);
}

pub fn probe(x: u32) -> u32 {
    let mut tiny: i8 = x as i8;
    let mut small: u16 = (x >> 4) as u16;
    let mut wide: u64 = (x as u64) << 20 | 0xF_0000_0001;
    let mut signed: i32 = x as i32;
    let mut round = 0u32;
    'outer: loop {
        let mut inner = 0;
        while inner < 3 {
            nudge(&mut tiny, 3, |a, b| a.wrapping_mul(b).wrapping_sub(1));
            if tiny < -100 {
                nudge(&mut signed, tiny as i32, |a, b| a.wrapping_add(b));
                inner += 2;
                continue;
            }
            nudge(&mut small, tiny as u16, |a, b| a ^ b.rotate_left(3));
            nudge(&mut wide, small as u64, |a, b| a.wrapping_mul(0x1_0001).wrapping_add(b));
            if wide & 0x40 != 0 && round > 2 {
                break 'outer;
            }
            inner += 1;
        }
        round += 1;
        if round == 6 {
            break;
        }
        core::mem::swap(&mut signed, &mut (small as i32));
    }
    let taken = core::mem::replace(&mut tiny, 7);
    (taken as u32) ^ (tiny as u32) << 8 ^ (small as u32) << 12 ^ wide as u32 ^ (wide >> 32) as u32
        ^ signed as u32
        ^ round
}
