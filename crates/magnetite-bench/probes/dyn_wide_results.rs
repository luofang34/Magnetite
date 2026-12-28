trait Source {
    fn block(&self, salt: u32) -> [u32; 4];
    fn triple(&self) -> (u64, u64, u16);
    fn mixed(&self, a: u64, b: u64, c: u64, d: u32, e: u8) -> u64;
    fn maybe(&self, v: u32) -> Option<u64>;
}

struct Seed(u32);

struct Pair {
    lo: u16,
    hi: u64,
}

impl Source for Seed {
    fn block(&self, salt: u32) -> [u32; 4] {
        [self.0, salt, self.0 ^ salt, self.0.wrapping_add(salt)]
    }
    fn triple(&self) -> (u64, u64, u16) {
        (u64::from(self.0) << 7, !u64::from(self.0), self.0 as u16)
    }
    fn mixed(&self, a: u64, b: u64, c: u64, d: u32, e: u8) -> u64 {
        a.wrapping_add(b) ^ c.rotate_left(d & 63) ^ u64::from(e) ^ u64::from(self.0)
    }
    fn maybe(&self, v: u32) -> Option<u64> {
        if v & 1 == 0 { Some(u64::from(v) << 33 | u64::from(self.0)) } else { None }
    }
}

impl Source for Pair {
    fn block(&self, salt: u32) -> [u32; 4] {
        let mut out = [salt; 4];
        out[(self.lo & 3) as usize] = self.hi as u32;
        out
    }
    fn triple(&self) -> (u64, u64, u16) {
        (self.hi, self.hi >> 3, self.lo)
    }
    fn mixed(&self, a: u64, b: u64, c: u64, d: u32, e: u8) -> u64 {
        let scratch = [a, b, c, self.hi];
        scratch[(d & 3) as usize].wrapping_mul(u64::from(e) | 1) ^ u64::from(self.lo)
    }
    fn maybe(&self, v: u32) -> Option<u64> {
        if v % 3 == 0 { None } else { Some(self.hi ^ u64::from(v)) }
    }
}

#[inline(never)]
fn digest(s: &dyn Source, x: u32) -> u32 {
    let block = s.block(x >> 4);
    let (a, b, c) = s.triple();
    let m = s.mixed(a, b, u64::from(block[1]) << 20, block[2], x as u8);
    let o = s.maybe(x).unwrap_or(0x1234_5678_9abc);
    let mut sum = block[0] ^ block[3] ^ u32::from(c);
    sum = sum.wrapping_add(m as u32).wrapping_add((m >> 32) as u32);
    sum ^ (o as u32) ^ ((o >> 32) as u32) ^ (b as u32)
}

pub fn probe(x: u32) -> u32 {
    let seed = Seed(x.rotate_left(5));
    let pair = Pair { lo: x as u16, hi: u64::from(x) << 21 | 0x77 };
    let s: &dyn Source = if x & 8 == 0 { &seed } else { &pair };
    digest(s, x) ^ digest(&pair, !x).rotate_left(11)
}
