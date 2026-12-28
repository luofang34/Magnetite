#[inline(never)]
fn f(a: u32, b: u32, c: u32, d: u32, e: u32, g: u32, h: u32, i: u32, j: u32, k: u32) -> u32 {
    a ^ b ^ c ^ d ^ e ^ g ^ h ^ i ^ j ^ k
}

pub fn probe(x: u32) -> u32 {
    f(x, 1, 2, 3, 4, 5, 6, 7, 8, 9)
}
