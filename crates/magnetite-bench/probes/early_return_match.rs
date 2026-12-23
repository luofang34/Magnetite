#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Small,
    Even,
    Big,
}

#[inline(never)]
fn kind(x: u32) -> Kind {
    if x < 4 {
        return Kind::Small;
    }
    if x & 1 == 0 {
        return Kind::Even;
    }
    Kind::Big
}

pub fn probe(x: u32) -> u32 {
    let k = kind(x);
    let mut r = 0;
    if k == Kind::Small {
        r += 1;
    }
    if k != Kind::Big {
        r += 10;
    }
    r + k as u32 * 100
}
