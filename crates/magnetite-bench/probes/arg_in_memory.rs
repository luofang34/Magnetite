#[inline(never)]
fn mix(r: &mut u32, p: &(u32, u16)) -> u32 {
    *r = r.wrapping_add(p.0);
    *r ^ p.1 as u32
}

#[inline(never)]
fn f(mut a: u32, b: (u32, u16)) -> u32 {
    let first = mix(&mut a, &b);
    first.wrapping_mul(5).wrapping_add(a)
}

pub fn probe(x: u32) -> u32 {
    f(x, (x >> 4, x as u16))
}
