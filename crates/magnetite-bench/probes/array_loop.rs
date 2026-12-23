pub fn probe(x: u32) -> u32 {
    let mut a = [0u32; 8];
    let mut i = 0;
    while i < 8 {
        a[i] = x.wrapping_add(i as u32);
        i += 1;
    }
    a[3] ^ a[7]
}
