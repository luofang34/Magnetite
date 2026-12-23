#[inline(never)]
fn fail(code: u32) -> ! {
    if code > 5 {
        panic!()
    }
    loop {}
}

pub fn probe(x: u32) -> u32 {
    if x == 100 {
        fail(x)
    }
    x ^ 1
}
