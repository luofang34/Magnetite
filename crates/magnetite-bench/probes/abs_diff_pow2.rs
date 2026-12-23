pub fn probe(x: u32) -> u32 {
    let d = x.abs_diff(1000) ^ (x as i32).abs_diff(-7);
    let p = x.is_power_of_two() as u32;
    let l = (x | 1).ilog2();
    d.wrapping_add(p << 31).wrapping_add(l << 20)
}
