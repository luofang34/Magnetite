#[inline(never)]
fn get(r: &u32) -> u32 {
    r.wrapping_add(1)
}

pub fn probe(x: u32) -> u32 {
    get(&x)
}
