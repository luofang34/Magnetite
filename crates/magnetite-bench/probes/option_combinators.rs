#[inline(never)]
fn even(x: u32) -> Option<u32> {
    if x & 1 == 0 {
        Some(x)
    } else {
        None
    }
}

pub fn probe(x: u32) -> u32 {
    even(x).map(|v| v / 2).filter(|v| *v != 3).unwrap_or(99) + even(x).is_some() as u32
}
