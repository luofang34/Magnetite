pub struct Wide {
    lo: u64,
    hi: u64,
    flag: bool,
}

#[inline(never)]
fn fold(w: Wide, k: u32) -> u64 {
    let s = w.lo.wrapping_add(w.hi).rotate_left(k & 63);
    if w.flag {
        !s
    } else {
        s
    }
}

pub fn probe(x: u32) -> u32 {
    let w = Wide { lo: x as u64, hi: (x as u64) << 33 | 5, flag: x & 4 != 0 };
    let r = fold(w, x);
    (r ^ (r >> 32)) as u32
}
