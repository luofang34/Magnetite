#[inline(never)]
fn sum(s: &[u32]) -> u32 {
    let mut t = 0u32;
    let mut i = 0;
    while i < s.len() {
        t = t.wrapping_add(s[i]);
        i += 1;
    }
    t
}

pub fn probe(x: u32) -> u32 {
    let a = [x, 2, 3];
    sum(&a)
}
