struct Cursor<'a> {
    at: &'a mut u32,
    step: u32,
}

fn advance(c: &mut Cursor) -> u32 {
    *c.at = c.at.wrapping_mul(31).wrapping_add(c.step);
    c.step += 1;
    *c.at
}

pub fn probe(x: u32) -> u32 {
    let mut first = x;
    let mut second = x ^ 0xABCD;
    let before = first;
    let mut c = Cursor { at: &mut first, step: 1 };
    let a = advance(&mut c);
    let b = advance(&mut c);
    if x & 1 == 1 {
        c.at = &mut second;
    }
    let d = advance(&mut c);
    let steps = c.step;
    first ^ second.rotate_left(7) ^ a ^ b.wrapping_add(d) ^ before ^ steps
}
