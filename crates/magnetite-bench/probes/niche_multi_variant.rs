#[derive(Clone, Copy, PartialEq)]
enum Multi {
    Flag(bool),
    Low,
    Mid,
    High,
}
#[inline(never)]
fn make(x: u32) -> Multi {
    match (x >> 4) % 5 {
        0 => Multi::Low,
        1 => Multi::Mid,
        2 => Multi::High,
        3 => Multi::Flag(false),
        _ => Multi::Flag(true),
    }
}
#[inline(never)]
fn score(s: &Multi) -> u32 {
    match s {
        Multi::Flag(f) => 13 + *f as u32,
        Multi::Low => 17,
        Multi::Mid => 19,
        Multi::High => 23,
    }
}
pub fn probe(x: u32) -> u32 {
    let mut a = [make(x), make(x >> 3)];
    a[(x % 2) as usize] = make(x ^ 0xFFFF);
    score(&a[0]) * 100 + score(&a[1]) + (a[0] == a[1]) as u32 * 7777
}
