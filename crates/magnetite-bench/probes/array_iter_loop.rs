pub fn probe(x: u32) -> u32 {
    let a = [x, x >> 1, 5, 9, x ^ 0xF0F0];
    let mut sum = 0u32;
    for v in a.iter() {
        sum = sum.wrapping_mul(7).wrapping_add(*v);
    }
    sum
}
