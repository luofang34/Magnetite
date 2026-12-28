#[inline(never)]
fn pick(x: u32) -> Option<Option<u16>> {
    match x & 3 {
        0 => None,
        1 => Some(None),
        _ => Some(Some(x as u16)),
    }
}

pub fn probe(x: u32) -> u32 {
    match pick(x) {
        None => 1,
        Some(None) => 2,
        Some(Some(v)) => v as u32 + 3,
    }
}
