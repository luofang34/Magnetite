// Indexes the loop bounds do not keep inside their arrays: some arguments run past the end,
// and the call has to panic for exactly those.
pub fn probe(x: u32) -> u32 {
    let a = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let mut sum = x >> 20;
    // Past the end when the count is above eight.
    for i in 0..((x & 15) as usize) {
        sum = sum.wrapping_mul(3).wrapping_add(a[i]);
    }
    // A signed counter that starts below zero: under the array for the lowest starts.
    let mut s = ((x >> 4) & 7) as i32 - 2;
    while s < 6 {
        if (x >> 7) & 1 == 0 || s >= 0 {
            sum ^= a[s as usize] << (s as u32 & 3);
        }
        s += 1;
    }
    // A counter the loop only compares for equality, and an index ahead of it.
    let n = ((x >> 8) & 7) as usize;
    let mut k = 0;
    while k != n {
        sum = sum.wrapping_add(a[k + ((x >> 11) & 1) as usize * 2]);
        k += 1;
    }
    // Counting down from a start that may be one too far.
    let mut d = 7 + ((x >> 12) & 1) as usize * ((x >> 13) & 1) as usize;
    loop {
        sum = sum.rotate_left(5) ^ a[d];
        if d == 0 {
            break;
        }
        d -= 1;
    }
    sum
}
