#[inline(never)]
fn rev(s: &mut [u32]) {
    let n = s.len();
    let mut i = 0;
    while i < n / 2 {
        let t = s[i];
        s[i] = s[n - 1 - i];
        s[n - 1 - i] = t;
        i += 1;
    }
}

pub fn probe(x: u32) -> u32 {
    let mut a = [x, x >> 3, 7, x ^ 0x55, 11];
    rev(&mut a);
    a[0].wrapping_sub(a[1]).wrapping_add(a[3]).wrapping_mul(a[4] | 1)
}
