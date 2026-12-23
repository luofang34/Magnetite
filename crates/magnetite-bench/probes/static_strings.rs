static NAMES: [&str; 4] = ["zero", "one", "three!", "fourteen chars"];
static PAIRS: &[(u8, &[u16])] = &[(1, &[10, 20]), (2, &[30]), (3, &[]), (4, &[7, 8, 9, 1000])];

#[inline(never)]
fn hash(s: &str) -> u32 {
    let mut h = 5381u32;
    for b in s.bytes() {
        h = h.wrapping_mul(33) ^ b as u32;
    }
    h
}

pub fn probe(x: u32) -> u32 {
    let name = NAMES[(x % 4) as usize];
    let (k, items) = PAIRS[(x >> 2) as usize % 4];
    let mut sum = k as u32;
    for v in items {
        sum = sum.wrapping_mul(7).wrapping_add(*v as u32);
    }
    hash(name) ^ (name.len() as u32) << 24 ^ sum ^ hash("literal") ^ b"bytes"[(x % 5) as usize] as u32
}
