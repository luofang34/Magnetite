pub fn probe(x: u32) -> u32 {
    x.min(100).max(7) ^ (x as i32).min(-5) as u32
}
