pub fn probe(x: u32) -> u32 {
    let mut a = x;
    let mut b = 5u32;
    core::mem::swap(&mut a, &mut b);
    a.wrapping_sub(b)
}
