const fn build() -> [u32; 300] {
    let mut t = [0u32; 300];
    let mut i = 0;
    while i < 300 {
        t[i] = (i as u32).wrapping_mul(0x9E37_79B9) ^ 0x5555_AAAA;
        i += 1;
    }
    t
}

static TABLE: [u32; 300] = build();
const SMALL: [u8; 7] = [3, 1, 4, 1, 5, 9, 2];

#[inline(never)]
fn pick(t: &[u32; 300], i: u32) -> u32 {
    let i = (i % 300) as usize;
    t[i] ^ t[(i * 7 + 1) % 300]
}

pub fn probe(x: u32) -> u32 {
    let mut local = build();
    local[(x % 300) as usize] ^= x;
    let digits = SMALL;
    pick(&TABLE, x) ^ pick(&local, x >> 3) ^ digits[(x % 7) as usize] as u32
}
