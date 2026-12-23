#[inline(never)]
fn sum(s: &[u16]) -> u32 {
    let mut t = 0u32;
    for v in s {
        t = t.wrapping_mul(3).wrapping_add(*v as u32);
    }
    t
}

pub fn probe(x: u32) -> u32 {
    let a = [x as u16, 7, (x >> 9) as u16, 1000, (x >> 16) as u16, 3];
    let (lo, hi) = a.split_at((x % 7) as usize % 7 % 6);
    sum(lo) ^ sum(hi).rotate_left(11) ^ match hi.first() {
        Some(v) => *v as u32,
        None => 12345,
    }
}
