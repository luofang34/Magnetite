trait Twice {
    fn twice(self) -> Self;
}

impl Twice for u32 {
    fn twice(self) -> u32 {
        self.wrapping_mul(2)
    }
}

#[inline(never)]
fn go<T: Twice>(t: T) -> T {
    t.twice()
}

pub fn probe(x: u32) -> u32 {
    go(x)
}
