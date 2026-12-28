fn generic_id<T>(v: T) -> T {
    v
}

trait Scale {
    fn scale(&self, by: u32) -> u32;
}

impl Scale for u32 {
    fn scale(&self, by: u32) -> u32 {
        self.wrapping_mul(by | 1)
    }
}

#[inline(never)]
fn apply(f: fn(u32) -> u32, v: u32) -> u32 {
    f(f(v))
}

#[inline(never)]
fn apply_method(f: fn(&u32, u32) -> u32, v: u32, by: u32) -> u32 {
    f(&v, by)
}

unsafe fn raw_inc(v: u32) -> u32 {
    v.wrapping_add(0x1000)
}

pub fn probe(x: u32) -> u32 {
    let double: fn(u32) -> u32 = |v| v.wrapping_add(v);
    let square: fn(u32) -> u32 = |v| v.wrapping_mul(v);
    let id: fn(u32) -> u32 = generic_id::<u32>;
    let f = match x % 3 {
        0 => double,
        1 => square,
        _ => id,
    };
    let danger: unsafe fn(u32) -> u32 = if x & 16 == 0 { raw_inc } else { double };
    let a = apply(f, x);
    let b = apply_method(<u32 as Scale>::scale, a, x >> 5);
    b ^ unsafe { danger(a) }
}
