use core::num::NonZeroU16;

#[derive(Clone, Copy)]
#[repr(i8)]
enum Frame {
    Idle = -3,
    Data([u8; 6]) = 4,
    Ack { seq: u16, window: [u16; 2] } = 9,
}

fn parse(x: u32) -> Option<[NonZeroU16; 2]> {
    let lo = NonZeroU16::new(x as u16)?;
    let hi = NonZeroU16::new((x >> 16) as u16)?;
    Some([lo, hi])
}

fn build(x: u32) -> Frame {
    match x % 5 {
        0 | 1 => Frame::Idle,
        2 | 3 => Frame::Data([x as u8, 1, (x >> 8) as u8, 3, 5, (x >> 4) as u8]),
        _ => Frame::Ack { seq: x as u16, window: [(x >> 3) as u16, 9] },
    }
}

fn step(frames: &mut [Frame; 3], x: u32) {
    let next = build(x);
    frames[(x % 3) as usize] = next;
    if let Frame::Data(bytes) = &mut frames[0] {
        bytes[2] = bytes[2].wrapping_add(1);
    }
}

pub fn probe(x: u32) -> u32 {
    let mut frames = [Frame::Idle; 3];
    step(&mut frames, x);
    step(&mut frames, x >> 5);
    step(&mut frames, x >> 11);
    let mut acc = match parse(x) {
        Some([lo, hi]) => lo.get() as u32 ^ (hi.get() as u32) << 5,
        None => 0xABCD,
    };
    for frame in &frames {
        acc = acc.rotate_left(7)
            ^ match frame {
                Frame::Idle => 1,
                Frame::Data(bytes) => bytes.iter().fold(2, |a, b| a * 5 + *b as u32),
                Frame::Ack { seq, window } => *seq as u32 + window[0] as u32 * 3 + window[1] as u32,
            };
    }
    acc
}
