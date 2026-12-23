// Loops over arrays of known length that iterators make: the rounds are counted only once
// the checks before the loop are settled. Sums, folds, pairs, steps and searches.
pub fn probe(x: u32) -> u32 {
    let a = [x, x ^ 0x55, x.rotate_left(3), 7, 11];
    let b = [3u16, 1, 4, 1, 5, 9];
    let total: u32 = a.iter().map(|v| v & 0xFFFF).sum();
    let folded = b.iter().fold(x, |acc, &v| acc.rotate_left(5) ^ v as u32);
    let mut pairs = 0u32;
    for (i, v) in a.iter().enumerate() {
        pairs = pairs.wrapping_add(v.wrapping_mul(i as u32 + 1));
    }
    let mut zipped = 0u32;
    for (p, q) in a.iter().zip(b.iter()) {
        zipped ^= p.wrapping_add(*q as u32);
    }
    let mut back = 0u32;
    for v in b.iter().rev() {
        back = back.wrapping_mul(10).wrapping_add(*v as u32);
    }
    let mut stepped = 0u32;
    for i in (0..a.len()).step_by(2) {
        stepped = stepped.wrapping_sub(a[i]);
    }
    let most = a.iter().copied().max().unwrap_or(0);
    let any = b.iter().any(|&v| v as u32 == (x & 15)) as u32;
    let at = a.iter().position(|&v| v == 7).unwrap_or(9) as u32;
    total
        ^ folded.wrapping_add(pairs)
        ^ zipped.rotate_left(7)
        ^ back
        ^ stepped
        ^ most.rotate_right(3)
        ^ any << 30
        ^ at << 27
}
