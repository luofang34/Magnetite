#[inline(never)]
fn small(x: u32) -> Option<u32> {
    if x < 1000 {
        Some(x + 1)
    } else {
        None
    }
}

pub fn probe(x: u32) -> u32 {
    small(x).unwrap()
}
