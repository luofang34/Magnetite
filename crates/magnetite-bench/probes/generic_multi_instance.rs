trait Mix: Copy {
    fn mix(self, k: u32) -> u32;
}

impl Mix for u8 {
    fn mix(self, k: u32) -> u32 {
        (self as u32).wrapping_mul(31) ^ k
    }
}

impl Mix for u64 {
    fn mix(self, k: u32) -> u32 {
        (self >> 7) as u32 ^ k.rotate_left(3)
    }
}

#[inline(never)]
fn twice<T: Mix>(t: T, k: u32) -> u32 {
    t.mix(k).wrapping_add(t.mix(!k))
}

pub fn probe(x: u32) -> u32 {
    twice(x as u8, x) ^ twice((x as u64) << 20 | 3, x)
}
