#[derive(Clone, Copy)]
struct P {
    a: u16,
    b: i32,
    c: bool,
}

pub fn probe(x: u32) -> u32 {
    let mut ps = [P { a: 1, b: -2, c: false }; 4];
    let mut i = 0;
    while i < 4 {
        ps[i].a = (x >> (i * 4)) as u16;
        ps[i].b = (x as i32).wrapping_sub(i as i32 * 1000);
        ps[i].c = (x >> i) & 1 == 1;
        i += 1;
    }
    let k = (x % 4) as usize;
    let p = ps[k];
    let q = &ps[(k + 1) % 4];
    (p.a as u32)
        .wrapping_add(p.b as u32)
        .wrapping_add(if q.c { q.b as u32 } else { q.a as u32 })
}
