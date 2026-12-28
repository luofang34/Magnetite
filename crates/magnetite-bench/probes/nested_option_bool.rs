#[inline(never)]
fn make(x: u32) -> Option<Option<bool>> {
    match x % 3 {
        0 => None,
        1 => Some(None),
        _ => Some(Some(x & 8 != 0)),
    }
}
#[inline(never)]
fn score(s: &Option<Option<bool>>) -> u32 {
    match s {
        None => 2,
        Some(None) => 3,
        Some(Some(false)) => 5,
        Some(Some(true)) => 7,
    }
}
pub fn probe(x: u32) -> u32 {
    let mut a = [make(x), make(x >> 3)];
    a[(x % 2) as usize] = make(x ^ 0xFFFF);
    score(&a[0]) * 100 + score(&a[1])
}
