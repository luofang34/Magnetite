#[inline(never)]
fn apply<F: FnOnce(u32) -> u32>(f: F, x: u32) -> u32 {
    f(x).wrapping_add(1)
}

pub fn probe(x: u32) -> u32 {
    let k = x >> 3;
    apply(move |v| v.wrapping_mul(k) ^ 5, x)
}
