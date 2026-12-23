#[inline(never)]
fn bump(r: &mut u32, d: u32) {
    *r = r.wrapping_mul(31).wrapping_add(d);
}

fn walk(n: u32, acc: &mut u32) {
    if n == 0 {
        return;
    }
    let mut local = n;
    bump(&mut local, *acc);
    *acc ^= local;
    walk(n - 1, acc);
    bump(acc, local);
}

pub fn probe(x: u32) -> u32 {
    let mut acc = x;
    walk(x % 17, &mut acc);
    acc
}
