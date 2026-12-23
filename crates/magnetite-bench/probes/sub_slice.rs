#[inline(never)]
fn checksum(s: &[u8]) -> u32 {
    let mut h = 0x811C_9DC5u32;
    let mut i = 0;
    while i < s.len() {
        h = (h ^ s[i] as u32).wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

pub fn probe(x: u32) -> u32 {
    let bytes = x.to_le_bytes();
    let lo = (x % 3) as usize;
    checksum(&bytes[lo..]) ^ checksum(&bytes[..lo + 1])
}
