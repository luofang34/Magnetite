pub fn probe(x: u32) -> u32 {
    let a = [x, 1, 2, 3, x ^ 0xFFFF];
    let mut b = a;
    b[1] = x ^ 5;
    b[(x % 5) as usize] = 77;
    a[1].wrapping_add(b[1]).wrapping_add(b[3]).wrapping_add(a[4] ^ b[0])
}
