pub fn probe(x: u32) -> u32 {
    ((x as i32).clamp(-1000, 1000) as u32) ^ ((x as i32).signum() as u32)
}
