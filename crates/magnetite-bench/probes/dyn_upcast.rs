trait Named {
    fn tag(&self) -> u32;
}
trait Other {
    fn other(&self) -> u32;
}
trait Counter: Other + Named {
    fn step(&self) -> u32;
}
struct A(u32);
struct B(u32);
impl Named for A {
    fn tag(&self) -> u32 { self.0 }
}
impl Other for A {
    fn other(&self) -> u32 { self.0 ^ 5 }
}
impl Counter for A {
    fn step(&self) -> u32 { self.0 + 1 }
}
impl Named for B {
    fn tag(&self) -> u32 { !self.0 }
}
impl Other for B {
    fn other(&self) -> u32 { self.0 ^ 9 }
}
impl Counter for B {
    fn step(&self) -> u32 { self.0 + 2 }
}
#[inline(never)]
fn tag_of(n: &dyn Named) -> u32 {
    n.tag()
}
pub fn probe(x: u32) -> u32 {
    let a = A(x);
    let b = B(x);
    let c: &dyn Counter = if x & 1 == 0 { &a } else { &b };
    c.step() ^ tag_of(c)
}
