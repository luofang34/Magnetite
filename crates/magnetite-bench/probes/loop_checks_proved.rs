// Indexes the loop bounds keep inside their arrays: behind the counter, counting down,
// stepping by more than one, and under a second counter.
pub fn probe(x: u32) -> u32 {
    let mut w = [0u32; 32];
    for i in 0..8 {
        w[i] = x.rotate_left(i as u32 * 5) ^ (i as u32 * 0x9E37);
    }
    for i in 8..32 {
        w[i] = w[i - 8].wrapping_add(w[i - 3].rotate_right(7)) ^ w[i - 1];
    }
    let mut down = 0u32;
    let mut i = 32;
    while i > 0 {
        i -= 1;
        down = down.rotate_left(3) ^ w[i];
    }
    let mut pairs = 0u32;
    let mut j = 0;
    while j < 31 {
        pairs = pairs.wrapping_add(w[j] & w[j + 1]);
        j += 2;
    }
    let mut grid = [[0u8; 4]; 6];
    for r in 0..6 {
        for c in 0..4 {
            grid[r][c] = (w[r * 4 + c] >> (c * 8)) as u8;
        }
    }
    let mut folded = 0u32;
    for r in 0..6 {
        folded = folded.wrapping_mul(31).wrapping_add(u32::from_le_bytes(grid[r]));
    }
    down ^ pairs ^ folded
}
