use core::num::NonZero;

#[derive(Clone, Copy, PartialEq)]
enum Multi {
    Flag(bool),
    Low,
    Mid,
    High,
}

#[derive(Clone, Copy)]
struct Slot {
    count: Option<NonZero<u32>>,
    nested: Option<Option<bool>>,
    letter: Option<char>,
    multi: Multi,
    link: Option<&'static u16>,
}

static VALUES: [u16; 3] = [111, 222, 333];

#[inline(never)]
fn make(x: u32) -> Slot {
    Slot {
        count: NonZero::new(x % 5),
        nested: match x % 3 {
            0 => None,
            1 => Some(None),
            _ => Some(Some(x & 8 != 0)),
        },
        letter: char::from_u32(x.rotate_left(11) % 0x12_0000),
        multi: match (x >> 4) % 5 {
            0 => Multi::Low,
            1 => Multi::Mid,
            2 => Multi::High,
            3 => Multi::Flag(false),
            _ => Multi::Flag(true),
        },
        link: if x & 0x40 == 0 { None } else { Some(&VALUES[(x % 3) as usize]) },
    }
}

#[inline(never)]
fn score(s: &Slot) -> u32 {
    let a = match s.count {
        Some(n) => n.get() + 10,
        None => 1,
    };
    let b = match s.nested {
        None => 2,
        Some(None) => 3,
        Some(Some(false)) => 5,
        Some(Some(true)) => 7,
    };
    let c = match s.letter {
        Some(ch) => ch as u32 ^ 0x5A5A,
        None => 11,
    };
    let d = match s.multi {
        Multi::Flag(f) => 13 + f as u32,
        Multi::Low => 17,
        Multi::Mid => 19,
        Multi::High => 23,
    };
    let e = match s.link {
        Some(v) => *v as u32,
        None => 29,
    };
    a.wrapping_mul(b).wrapping_add(c).wrapping_mul(d) ^ e
}

pub fn probe(x: u32) -> u32 {
    let mut slots = [make(x), make(x >> 3), make(!x), make(x.wrapping_mul(2_654_435_761))];
    let i = (x % 4) as usize;
    let j = (x >> 2) as usize % 4;
    // Fields overwritten one at a time, with variants only known when the code runs.
    slots[i].multi = slots[j].multi;
    slots[j].nested = slots[i].nested;
    slots[i].count = make(x ^ 0xFFFF).count;
    if slots[i].multi == Multi::Mid {
        slots[i].link = slots[(i + 1) % 4].link.take();
    }
    let mut total = 0u32;
    for s in &slots {
        total = total.rotate_left(5) ^ score(s);
    }
    total
}
