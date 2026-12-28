#[repr(C)]
#[derive(Clone, Copy)]
union Word {
    whole: u32,
    halves: [u16; 2],
    bytes: [u8; 4],
}

#[repr(C)]
union Tagged {
    signed: i16,
    pair: (u8, u8),
}

fn flip(w: Word) -> Word {
    let mut out = w;
    unsafe {
        out.halves.swap(0, 1);
        out.bytes[1] ^= 0x5A;
    }
    out
}

pub fn probe(x: u32) -> u32 {
    let w = flip(Word { whole: x });
    let t = Tagged { pair: (x as u8, (x >> 9) as u8) };
    let copy = w;
    unsafe { copy.whole ^ (w.halves[1] as u32) << 4 ^ (t.signed as i32 as u32) }
}
