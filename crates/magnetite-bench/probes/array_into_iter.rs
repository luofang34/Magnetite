pub fn probe(x: u32) -> u32 {
    let cells = [x as u16, 9, (x >> 16) as u16, 77];
    let mut t = x;
    for c in cells {
        t = t.wrapping_mul(131).wrapping_add(c as u32);
    }
    t
}
