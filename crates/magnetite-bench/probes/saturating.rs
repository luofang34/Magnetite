pub fn probe(x: u32) -> u32 {
    x.saturating_add(0xFFFF_FF00).saturating_sub(3) ^ (x as i32).saturating_add(i32::MAX) as u32
}
