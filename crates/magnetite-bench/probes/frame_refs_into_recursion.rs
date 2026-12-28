fn walk(depth: u32, total: &mut u32, last: &mut u8) -> u32 {
    let mut here = depth.wrapping_mul(0x9E37);
    let mut scratch = *total as u8;
    if depth > 0 {
        let below = walk(depth - 1, &mut here, &mut scratch);
        *total = total.wrapping_add(below ^ here);
    }
    *last = last.wrapping_add(scratch).rotate_left(1);
    here ^ scratch as u32
}

pub fn probe(x: u32) -> u32 {
    let mut total = x;
    let mut last = (x >> 8) as u8;
    let kept = x.rotate_right(3);
    let mut shadow = kept;
    let top = walk(x & 7, &mut total, &mut last);
    shadow ^= top;
    let again = walk(2, &mut shadow, &mut last);
    total ^ (last as u32) << 24 ^ kept ^ shadow ^ again
}
