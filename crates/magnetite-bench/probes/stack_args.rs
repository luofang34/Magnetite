#[derive(Clone, Copy)]
struct Wide {
    a: u64,
    b: i16,
    c: bool,
}

#[inline(never)]
fn mix(a: u32, b: u64, c: Wide, d: u8, e: i64, f: (u32, u16), g: [u16; 3], h: u32) -> u64 {
    let w = if c.c { c.a } else { !c.a };
    (a as u64)
        .wrapping_add(b.rotate_left(d as u32 & 63))
        .wrapping_add(w)
        .wrapping_add(c.b as u64)
        .wrapping_mul(e as u64 | 1)
        .wrapping_add((f.0 as u64) << 20 | f.1 as u64)
        .wrapping_add(g[(h % 3) as usize] as u64)
        ^ h as u64
}

#[inline(never)]
fn deep(n: u32, a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u64) -> u64 {
    if n == 0 {
        return h ^ (a ^ b ^ c ^ d ^ e ^ f ^ g) as u64;
    }
    deep(n - 1, b, c, d, e, f, g, a.wrapping_add(n), h.rotate_left(n) ^ g as u64)
}

pub fn probe(x: u32) -> u32 {
    let w = Wide { a: (x as u64) << 31 | 3, b: x as i16, c: x & 2 == 0 };
    let m = mix(x, !(x as u64) << 3, w, x as u8, -(x as i64) - 7, (x >> 3, x as u16), [1, x as u16, 3], x ^ 5);
    let d = deep(x % 9, 1, x, 3, 4, x >> 5, 6, 7, m);
    (m >> 32) as u32 ^ m as u32 ^ (d >> 29) as u32
}
