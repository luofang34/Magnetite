trait F {
    fn f(&self, x: u32) -> u32;
}

struct A;
struct B;

impl F for A {
    fn f(&self, x: u32) -> u32 {
        x.wrapping_add(1)
    }
}

impl F for B {
    fn f(&self, x: u32) -> u32 {
        x ^ 1
    }
}

pub fn probe(x: u32) -> u32 {
    let o: &dyn F = if x & 1 == 0 { &A } else { &B };
    o.f(x)
}
