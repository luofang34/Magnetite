#[inline(never)]
fn ends(s: &[u32]) -> u32 {
    match s {
        [] => 0,
        [a] => *a,
        [a, .., b] => a.wrapping_mul(3).wrapping_add(*b),
    }
}

pub fn probe(x: u32) -> u32 {
    let a = [x, 2, 3, x ^ 9];
    let n = (x % 5) as usize;
    ends(&a[..n])
}
