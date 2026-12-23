enum E {
    A(u32),
    B(u16, u16),
    C,
}

#[inline(never)]
fn set(e: &mut E, x: u32) {
    *e = if x & 1 == 0 {
        E::A(x)
    } else if x & 2 == 0 {
        E::B(x as u16, 7)
    } else {
        E::C
    };
}

#[inline(never)]
fn get(e: &E) -> u32 {
    match e {
        E::A(v) => v.wrapping_add(1),
        E::B(a, b) => (*a as u32) << 16 | *b as u32,
        E::C => 99,
    }
}

pub fn probe(x: u32) -> u32 {
    let mut e = E::B(1, 2);
    let before = get(&e);
    set(&mut e, x);
    let mid = get(&e);
    set(&mut e, x >> 1);
    before ^ mid.wrapping_mul(3) ^ get(&e).rotate_left(5)
}
