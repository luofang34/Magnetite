struct Tagged<T: ?Sized> {
    tag: u16,
    scale: u8,
    body: T,
}

fn total(t: &Tagged<[u16]>) -> u32 {
    let mut sum = t.tag as u32;
    for v in &t.body {
        sum = sum.wrapping_mul(t.scale as u32).wrapping_add(*v as u32);
    }
    sum + t.body.len() as u32
}

fn bump(t: &mut Tagged<[u16]>, at: usize) -> Option<u16> {
    let slot = t.body.get_mut(at)?;
    *slot = slot.wrapping_add(t.tag);
    Some(*slot)
}

fn first_half(t: &Tagged<[u16]>) -> &[u16] {
    &t.body[..t.body.len() / 2]
}

pub fn probe(x: u32) -> u32 {
    let mut small = Tagged { tag: x as u16, scale: 3, body: [1u16, 2, x as u16] };
    let mut large = Tagged { tag: (x >> 8) as u16, scale: 7, body: [9u16, 8, 7, 6, (x >> 3) as u16, 4] };
    let bumped = bump(&mut small, (x % 4) as usize).unwrap_or(0xEEEE);
    let which: &mut Tagged<[u16]> = if x & 1 == 0 { &mut small } else { &mut large };
    which.body[0] ^= 0x55;
    let bytes = core::mem::size_of_val(which) as u32;
    total(&small) ^ total(&large).rotate_left(9) ^ bumped as u32 ^ bytes << 20 ^ first_half(&large).len() as u32
}
