pub fn probe(x: u32) -> u32 {
    let a = [x, 2, 3, 4, 5];
    let s: &[u32] = &a[(x & 3) as usize..];
    let t = (x as u8, x as u64);
    core::mem::size_of_val(s) as u32 ^ (core::mem::size_of_val(&t) as u32) << 8 ^ (core::mem::align_of_val(&t) as u32) << 16 ^ (core::mem::size_of_val("héllo") as u32) << 24
}
