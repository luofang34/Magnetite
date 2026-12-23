pub fn probe(x: u32) -> u32 {
    let mut m = [[0u32; 4]; 3];
    let mut i = 0;
    while i < 3 {
        let mut j = 0;
        while j < 4 {
            m[i][j] = (i as u32 * 4 + j as u32) ^ x;
            j += 1;
        }
        i += 1;
    }
    let r = (x % 3) as usize;
    let c = (x % 4) as usize;
    m[r][c].wrapping_add(m[2][3]).wrapping_mul(m[(r + 1) % 3][(c + 2) % 4] | 1)
}
