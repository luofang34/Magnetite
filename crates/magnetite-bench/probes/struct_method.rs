pub struct C {
    n: u32,
}

impl C {
    #[inline(never)]
    fn bump(&mut self, d: u32) {
        self.n = self.n.wrapping_add(d);
    }
}

pub fn probe(x: u32) -> u32 {
    let mut c = C { n: x };
    c.bump(5);
    c.n
}
