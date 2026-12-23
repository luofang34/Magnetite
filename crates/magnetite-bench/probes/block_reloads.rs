// Memory read again around writes that may or may not have reached it: one element through
// two indexes, two halves of an array, a word and the bytes it is made of.
pub fn probe(x: u32) -> u32 {
    let mut a = [x, x ^ 0x1111, x.rotate_left(7), 3, 5, 8, 13, 21];
    let i = (x & 7) as usize;
    let j = ((x >> 3) & 7) as usize;
    let before = a[j];
    a[i] = a[i].wrapping_add(before).rotate_left(3);
    let after = a[j];
    let mut sum = before ^ after.wrapping_mul(3);

    let (lo, hi) = a.split_at_mut(4);
    let p = lo[i & 3];
    hi[j & 3] ^= p;
    lo[j & 3] = lo[j & 3].wrapping_sub(hi[i & 3]);
    sum = sum.wrapping_add(lo[i & 3]).wrapping_add(hi[j & 3]);

    let mut bytes = [0u8; 8];
    bytes[..4].copy_from_slice(&x.to_le_bytes());
    bytes[4..].copy_from_slice(&sum.to_be_bytes());
    let k = ((x >> 6) & 3) as usize;
    let first = bytes[k];
    bytes[k + 2] = bytes[k + 2].wrapping_add(first);
    let word = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]);
    bytes[k + 1] ^= 0x5A;
    let again = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]);

    let mut pair = [word, again];
    let which = ((x >> 8) & 1) as usize;
    let seen = pair[0];
    pair[which] = pair[which].wrapping_mul(5);
    sum ^ seen ^ pair[0].rotate_left(9) ^ pair[1]
}
