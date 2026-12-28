#[inline(never)]
fn half(x: u32) -> Option<u32> {
    if x & 1 == 0 {
        Some(x / 2)
    } else {
        None
    }
}

pub fn probe(x: u32) -> u32 {
    match half(x) {
        Some(v) => v,
        None => 77,
    }
}
