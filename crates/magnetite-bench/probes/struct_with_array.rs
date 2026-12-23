struct S {
    n: u32,
    data: [u8; 6],
}

#[inline(never)]
fn fill(s: &mut S, seed: u32) {
    let mut i = 0;
    while i < s.data.len() {
        s.data[i] = (seed >> (i * 5)) as u8;
        i += 1;
    }
    s.n = seed.rotate_left(7);
}

pub fn probe(x: u32) -> u32 {
    let mut s = S { n: 0, data: [0; 6] };
    fill(&mut s, x);
    let mut sum = s.n;
    let mut i = 0;
    while i < 6 {
        sum = sum.wrapping_mul(33) ^ s.data[i] as u32;
        i += 1;
    }
    sum
}
