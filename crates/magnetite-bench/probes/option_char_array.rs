#[inline(never)]
fn make(x: u32) -> Option<char> {
    char::from_u32(x.rotate_left(11) % 0x12_0000)
}
#[inline(never)]
fn score(s: &Option<char>) -> u32 {
    match s {
        Some(ch) => *ch as u32 ^ 0x5A5A,
        None => 11,
    }
}
pub fn probe(x: u32) -> u32 {
    let mut a = [make(x), make(x >> 3)];
    a[(x % 2) as usize] = make(x ^ 0xFFFF);
    score(&a[0]).wrapping_mul(100).wrapping_add(score(&a[1]))
}
