const PAIR: (u32, u16) = (0x1234_5678, 0x9ABC);
const NONE: Option<u32> = None;
const SOME: Option<(u8, bool)> = Some((7, true));

#[inline(never)]
fn choose(x: u32) -> Option<u32> {
    if x & 1 == 0 {
        NONE
    } else {
        Some(PAIR.0 ^ x)
    }
}

#[inline(never)]
fn other(x: u32) -> Option<(u8, bool)> {
    if x & 2 == 0 {
        SOME
    } else {
        None
    }
}

pub fn probe(x: u32) -> u32 {
    let a = choose(x).unwrap_or(PAIR.1 as u32);
    match other(x) {
        Some((v, f)) => a.wrapping_add(v as u32 + f as u32),
        None => a,
    }
}
