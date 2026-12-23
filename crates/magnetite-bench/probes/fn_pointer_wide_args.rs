#[derive(Clone, Copy)]
struct Wide {
    a: u64,
    b: u64,
    c: u32,
}

fn blend(a: u64, b: u64, c: u64, d: u64, e: u32, f: u32) -> u64 {
    a.wrapping_add(b.rotate_left(e & 63)) ^ c.wrapping_sub(d) ^ u64::from(f)
}

fn pile(a: u64, b: u64, c: u64, d: u64, e: u32, f: u32) -> u64 {
    let mut buf = [a, b, c, d];
    buf[(e & 3) as usize] ^= u64::from(f) << 20;
    buf[0].wrapping_mul(3) ^ buf[1] ^ buf[2].rotate_right(7) ^ buf[3]
}

fn make_wide(seed: u32) -> Wide {
    Wide { a: u64::from(seed) << 13, b: !u64::from(seed), c: seed ^ 0x55 }
}

fn make_other(seed: u32) -> Wide {
    Wide { a: u64::from(seed).wrapping_mul(0x1_0001), b: 7, c: seed.rotate_left(9) }
}

fn table(seed: u32) -> [u32; 5] {
    [seed, seed ^ 1, seed.wrapping_add(2), 3, seed >> 4]
}

fn table_rev(seed: u32) -> [u32; 5] {
    [seed >> 4, 3, seed.wrapping_add(2), seed ^ 1, seed]
}

pub fn probe(x: u32) -> u32 {
    let six: fn(u64, u64, u64, u64, u32, u32) -> u64 = if x & 1 == 0 { blend } else { pile };
    let wide: fn(u32) -> Wide = if x & 2 == 0 { make_wide } else { make_other };
    let arr: fn(u32) -> [u32; 5] = if x & 4 == 0 { table } else { table_rev };
    let w = wide(x);
    let t = arr(x ^ w.c);
    let r = six(w.a, w.b, u64::from(t[0]) << 32 | u64::from(t[4]), u64::from(x), t[1], t[2]);
    (r as u32) ^ ((r >> 32) as u32) ^ t[3]
}
