trait Scale {
    fn factor(&self) -> u32;
}

struct A;

impl Scale for A {
    fn factor(&self) -> u32 {
        3
    }
}

trait Area: Sized {
    fn side(self) -> u32;
    fn area(self) -> u32 {
        let s = self.side();
        s.wrapping_mul(s)
    }
}

impl Area for u16 {
    fn side(self) -> u32 {
        self as u32 + 1
    }
}

pub fn probe(x: u32) -> u32 {
    (x as u16).area() ^ A.factor()
}
