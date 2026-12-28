trait T {
    fn f(&self) -> u32;
    fn g(&self) -> u32;
}
struct A(u32);
struct B(u32);
impl T for A {
    fn f(&self) -> u32 { self.0 }
    fn g(&self) -> u32 { (self.0 as f32 * 1.5) as u32 }
}
impl T for B {
    fn f(&self) -> u32 { !self.0 }
    fn g(&self) -> u32 { 3 }
}
pub fn probe(x: u32) -> u32 {
    let a = A(x);
    let b = B(x);
    let t: &dyn T = if x & 1 == 0 { &a } else { &b };
    t.f()
}
