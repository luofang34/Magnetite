pub fn probe(x: u32) -> u32 {
    let le = x.to_le_bytes();
    let be = x.to_be_bytes();
    let wide = ((x as u64) << 32 | (!x) as u64).to_le_bytes();
    let back = u32::from_be_bytes([le[0], le[1], be[1], be[0]]);
    let half = u16::from_le_bytes([wide[3], wide[4]]);
    let all = u64::from_be_bytes(wide);
    back ^ half as u32 ^ (all >> 24) as u32 ^ i32::from_le_bytes(be) as u32
}
