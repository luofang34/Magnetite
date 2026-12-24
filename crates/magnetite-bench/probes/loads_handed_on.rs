// A word a branch tested is read again in the arm it took: before anything is written,
// and after a store that may have been to the same word.
fn bump(a: &mut [u32; 8], i: usize, j: usize, by: u32) -> u32 {
    let mut acc = 0u32;
    if a[i] > by {
        acc = acc.wrapping_add(a[i]);
        a[j] = a[j].wrapping_add(by);
        acc ^= a[i];
    } else {
        a[j] ^= by;
        acc = acc.wrapping_sub(a[i]);
    }
    acc
}

pub fn probe(x: u32) -> u32 {
    let mut a = [x, x ^ 0x55, 7, x >> 3, 100, x.wrapping_mul(3), 1, x >> 9];
    let mut acc = 0u32;
    let mut k = 0u32;
    while k < 12 {
        let i = ((x >> (k % 7)) % 8) as usize;
        let j = ((x.wrapping_add(k) >> 2) % 8) as usize;
        acc = acc.rotate_left(5) ^ bump(&mut a, i, j, k * 9 + (x & 15));
        k += 1;
    }
    acc ^ a[3] ^ a[(x % 8) as usize]
}
