#[inline(never)]
fn take(o: &mut Option<u32>) -> u32 {
    match o.take() {
        Some(v) => v,
        None => 9,
    }
}

pub fn probe(x: u32) -> u32 {
    let mut o = if x & 1 == 0 { Some(x) } else { None };
    let first = take(&mut o);
    let second = take(&mut o);
    first.wrapping_mul(3).wrapping_add(second)
}
