#[inline(never)]
fn swap(mut a: [u32; 5]) -> [u32; 5] {
    a.swap(0, 4);
    a
}

pub fn probe(x: u32) -> u32 {
    let mut a = [x, x ^ 0xFF, 3, x >> 7, 0x8000_0001];
    a = swap(a);
    a[0] ^ a[1].wrapping_mul(3) ^ a[2].wrapping_mul(5) ^ a[3].wrapping_mul(7) ^ a[4].wrapping_mul(11)
}
