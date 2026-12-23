#[inline(never)]
fn inc(r: &mut u32) {
    *r = r.wrapping_add(1);
}

pub fn probe(x: u32) -> u32 {
    let mut y = x;
    inc(&mut y);
    y
}
