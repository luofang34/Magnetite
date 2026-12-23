fn a(x: u32) -> u32 {
    x.wrapping_add(1)
}

fn b(x: u32) -> u32 {
    x ^ 1
}

pub fn probe(x: u32) -> u32 {
    let f: fn(u32) -> u32 = if x & 1 == 0 { a } else { b };
    f(x)
}
