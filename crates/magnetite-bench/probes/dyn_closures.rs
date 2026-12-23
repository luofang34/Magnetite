#[inline(never)]
fn twice(f: &dyn Fn(u32) -> u32, v: u32) -> u32 {
    f(f(v))
}

#[inline(never)]
fn repeat(f: &mut dyn FnMut(u32), n: u32) {
    let mut i = 0;
    while i < n {
        f(i);
        i += 1;
    }
}

#[inline(never)]
fn combine(f: &dyn Fn(u32, [u16; 3]) -> u64, v: u32) -> u64 {
    f(v, [v as u16, (v >> 8) as u16, 9])
}

pub fn probe(x: u32) -> u32 {
    let key = x.rotate_left(11);
    let table = [x, key, 3, 4];
    let add = |v: u32| v.wrapping_add(key);
    let look = |v: u32| table[(v & 3) as usize] ^ v;
    let plain: fn(u32) -> u32 = |v| v >> 1;
    let chosen: &dyn Fn(u32) -> u32 = match x % 3 {
        0 => &add,
        1 => &look,
        _ => &plain,
    };
    let mut acc = 0u32;
    let mut count = 0u32;
    repeat(
        &mut |i| {
            acc = acc.wrapping_mul(31).wrapping_add(chosen(i ^ x));
            count += 1;
        },
        5,
    );
    let wide = combine(&|v, parts| u64::from(v) << 20 | u64::from(parts[1]) << 4 | u64::from(parts[2]), acc);
    twice(chosen, x) ^ acc ^ count ^ (wide as u32) ^ ((wide >> 32) as u32)
}
