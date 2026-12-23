static VALUES: [u16; 3] = [111, 222, 333];
#[inline(never)]
fn make(x: u32) -> Option<&'static u16> {
    if x & 0x40 == 0 {
        None
    } else {
        Some(&VALUES[(x % 3) as usize])
    }
}
#[inline(never)]
fn score(s: &Option<&'static u16>) -> u32 {
    match s {
        Some(v) => **v as u32,
        None => 29,
    }
}
pub fn probe(x: u32) -> u32 {
    let mut a = [make(x), make(x >> 3)];
    a[(x % 2) as usize] = make(x ^ 0xFFFF);
    let t = a[0].take();
    score(&a[0]) * 1000 + score(&a[1]) + score(&t) * 1000000
}
