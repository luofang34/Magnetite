#[inline(never)]
fn scramble(mut t: [u16; 40], x: u32) -> [u16; 40] {
    let k = (x % 13) as usize;
    t.copy_within(k..k + 20, (x % 7) as usize);
    t.copy_within(0..9, 20 + k % 5);
    t
}

pub fn probe(x: u32) -> u32 {
    let mut table = [x as u16; 40];
    let mut i = 0;
    while i < 40 {
        table[i] = table[i].wrapping_add((i * i) as u16) ^ (x >> (i % 16)) as u16;
        i += 1;
    }
    let wide = [(x as u64) << 7 | 1; 12];
    let copy = scramble(table, x);
    let mut h = wide[(x % 12) as usize] as u32;
    i = 0;
    while i < 40 {
        h = h.wrapping_mul(31).wrapping_add(copy[i] as u32 ^ table[39 - i] as u32);
        i += 1;
    }
    h
}
