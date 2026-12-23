#[derive(Clone, Copy)]
struct State {
    a: u32,
    b: u32,
    last: Option<u32>,
}

#[inline(never)]
fn step(s: State, i: u32) -> State {
    State { a: s.b, b: s.a.wrapping_add(s.b), last: if i & 1 == 0 { Some(s.a) } else { s.last } }
}

pub fn probe(x: u32) -> u32 {
    let mut s = State { a: x, b: 1, last: None };
    let mut i = 0;
    while i < (x & 15) {
        s = step(s, i);
        i += 1;
    }
    s.b ^ s.last.unwrap_or(0xABCD)
}
