use core::mem::MaybeUninit;

fn fill(x: u32) -> [u16; 6] {
    let mut out: [MaybeUninit<u16>; 6] = [MaybeUninit::uninit(); 6];
    for (i, slot) in out.iter_mut().enumerate() {
        slot.write((x >> i) as u16 ^ i as u16);
    }
    unsafe { core::mem::transmute(out) }
}

fn late(x: u32) -> u32 {
    let mut v = MaybeUninit::<u32>::uninit();
    let p = v.as_mut_ptr();
    unsafe {
        p.write(x.rotate_left(7));
        v.assume_init()
    }
}

fn pair(x: u32) -> (u8, u32) {
    let mut v = MaybeUninit::<(u8, u32)>::uninit();
    v.write((x as u8, x ^ 0xFFFF));
    unsafe { v.assume_init() }
}

pub fn probe(x: u32) -> u32 {
    let words = fill(x);
    let by_value = MaybeUninit::new(x.wrapping_mul(3));
    let (a, b) = pair(x);
    words.iter().fold(late(x), |acc, w| acc.rotate_left(3) ^ *w as u32)
        ^ unsafe { by_value.assume_init() }
        ^ a as u32
        ^ b
}
