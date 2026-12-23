use core::num::NonZero;
#[inline(never)]
fn make(x: u32) -> Option<NonZero<u32>> {
    NonZero::new(x % 5)
}
#[inline(never)]
fn score(s: &Option<NonZero<u32>>) -> u32 {
    match s {
        Some(n) => n.get() + 10,
        None => 1,
    }
}
pub fn probe(x: u32) -> u32 {
    let mut a = [make(x), make(x >> 3)];
    a[(x % 2) as usize] = make(x ^ 0xFFFF);
    score(&a[0]) * 100 + score(&a[1])
}
