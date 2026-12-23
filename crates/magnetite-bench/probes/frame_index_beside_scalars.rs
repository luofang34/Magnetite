fn bump(v: &mut u16) {
    *v = v.wrapping_mul(5).wrapping_add(1);
}

pub fn probe(x: u32) -> u32 {
    let mut before: u16 = x as u16;
    let mut bytes = [0u8; 7];
    let mut after: u16 = (x >> 16) as u16;
    let mut words = [0u32; 3];
    let mut i = 0;
    while i < 7 {
        bytes[i] = (x >> (i * 3)) as u8;
        bump(&mut before);
        if i % 2 == 0 {
            bump(&mut after);
        }
        words[i % 3] = words[i % 3].wrapping_add(before as u32) ^ bytes[(i + 4) % 7] as u32;
        i += 1;
    }
    let pick = bytes[(x % 7) as usize] as u32;
    (before as u32) << 16 ^ after as u32 ^ pick ^ words[0] ^ words[1].rotate_left(9) ^ words[2]
}
