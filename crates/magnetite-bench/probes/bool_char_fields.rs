struct Tok {
    c: char,
    upper: bool,
    n: u8,
}

#[inline(never)]
fn classify(x: u32) -> Tok {
    let c = (b'A' + (x % 26) as u8) as char;
    Tok { c, upper: c.is_ascii_uppercase() && x & 1 == 0, n: (x >> 5) as u8 }
}

pub fn probe(x: u32) -> u32 {
    let t = classify(x);
    let c = if t.upper { t.c } else { t.c.to_ascii_lowercase() };
    c as u32 * 256 + t.n as u32
}
