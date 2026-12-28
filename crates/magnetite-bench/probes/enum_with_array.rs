enum Packet {
    Empty,
    Short([u8; 3]),
    Long { len: u8, body: [u16; 5] },
}

fn make(x: u32) -> Packet {
    match x % 3 {
        0 => Packet::Empty,
        1 => Packet::Short([x as u8, (x >> 8) as u8, (x >> 16) as u8]),
        _ => {
            let mut body = [0u16; 5];
            for (i, b) in body.iter_mut().enumerate() {
                *b = (x >> i) as u16;
            }
            Packet::Long { len: (x % 6) as u8, body }
        }
    }
}

fn first_word(x: u32) -> Option<[u16; 2]> {
    if x & 4 == 0 {
        None
    } else {
        Some([x as u16, (x >> 16) as u16])
    }
}

pub fn probe(x: u32) -> u32 {
    let sum = match make(x) {
        Packet::Empty => 7,
        Packet::Short(bytes) => bytes.iter().map(|b| *b as u32).sum(),
        Packet::Long { len, body } => body[..len.min(5) as usize].iter().map(|w| *w as u32).sum::<u32>() + len as u32,
    };
    let words = first_word(x).map_or(1, |[lo, hi]| lo as u32 ^ (hi as u32) << 3);
    sum.wrapping_mul(31) ^ words
}
