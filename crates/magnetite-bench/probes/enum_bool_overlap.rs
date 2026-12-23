#[derive(Clone, Copy)]
enum E {
    B(bool),
    A(u8),
}

#[inline(never)]
fn get(e: &E) -> E {
    *e
}

#[inline(never)]
fn pair(e: &E, x: u32) -> (E, u16) {
    (*e, x as u16)
}

pub fn probe(x: u32) -> u32 {
    let e = if x & 1 == 0 { E::A((x >> 1) as u8) } else { E::B(x & 2 != 0) };
    let direct = match get(&e) {
        E::A(v) => v as u32,
        E::B(b) => 70000 + b as u32,
    };
    let (copy, low) = pair(&e, x);
    let paired = match copy {
        E::A(v) => v as u32 + 1,
        E::B(b) => 500 + b as u32,
    };
    direct.wrapping_mul(1000).wrapping_add(paired) ^ (low as u32) << 16
}
