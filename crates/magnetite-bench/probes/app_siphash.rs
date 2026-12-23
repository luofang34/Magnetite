struct Sip {
    v: [u64; 4],
}

impl Sip {
    fn round(&mut self) {
        let v = &mut self.v;
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[2] = v[2].rotate_left(32);
    }
}

fn siphash24(k0: u64, k1: u64, data: &[u8]) -> u64 {
    let mut s = Sip {
        v: [
            k0 ^ 0x736f6d6570736575,
            k1 ^ 0x646f72616e646f6d,
            k0 ^ 0x6c7967656e657261,
            k1 ^ 0x7465646279746573,
        ],
    };
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let mut m = 0u64;
        for (i, b) in chunk.iter().enumerate() {
            m |= (*b as u64) << (8 * i);
        }
        s.v[3] ^= m;
        s.round();
        s.round();
        s.v[0] ^= m;
    }
    let mut last = (data.len() as u64) << 56;
    for (i, b) in chunks.remainder().iter().enumerate() {
        last |= (*b as u64) << (8 * i);
    }
    s.v[3] ^= last;
    s.round();
    s.round();
    s.v[0] ^= last;
    s.v[2] ^= 0xff;
    for _ in 0..4 {
        s.round();
    }
    s.v[0] ^ s.v[1] ^ s.v[2] ^ s.v[3]
}

pub fn probe(x: u32) -> u32 {
    let mut data = [0u8; 15];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (x >> (i % 4 * 8)) as u8 ^ i as u8;
    }
    let h = siphash24(0x0706050403020100, 0x0f0e0d0c0b0a0908, &data[..(x % 16) as usize]);
    (h >> 32) as u32 ^ h as u32
}
