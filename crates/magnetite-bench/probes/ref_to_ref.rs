#[inline(never)]
fn read2(r: &&u32) -> u32 {
    **r
}

#[inline(never)]
fn write2(r: &mut &mut u32, v: u32) {
    **r = v;
}

pub fn probe(x: u32) -> u32 {
    let mut a = x;
    let b = read2(&&a).wrapping_add(3);
    let mut ra = &mut a;
    write2(&mut ra, b.rotate_left(9));
    a ^ b
}
