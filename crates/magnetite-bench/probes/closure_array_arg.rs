#[inline(never)]
fn apply<F: Fn([u32; 4], u32) -> u32>(f: F, a: [u32; 4], k: u32) -> u32 {
    f(a, k)
}

pub fn probe(x: u32) -> u32 {
    let bias = x.rotate_left(3);
    let a = [x, x ^ 0x55, x.wrapping_mul(3), 7];
    apply(|v, k| v[(k & 3) as usize].wrapping_add(bias).wrapping_add(v[0]), a, x >> 2)
}
