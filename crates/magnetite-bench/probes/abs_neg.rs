pub fn probe(x: u32) -> u32 {
    (x as i32).wrapping_abs() as u32 ^ (x as i32).wrapping_neg() as u32
}
