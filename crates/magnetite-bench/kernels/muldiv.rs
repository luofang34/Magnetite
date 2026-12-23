#![no_std]

#[inline(never)]
pub fn lcg(seed: u32, n: u32) -> u32 {
    let mut x = seed;
    let mut i: u32 = 0;
    while i < n {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        i = i.wrapping_add(1);
    }
    x
}

#[inline(never)]
pub fn fnv1a(base: *const u8, len: u32) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    let mut i: u32 = 0;
    while i < len {
        h ^= unsafe { *base.wrapping_add(i as usize) } as u32;
        h = h.wrapping_mul(0x0100_0193);
        i = i.wrapping_add(1);
    }
    h
}

#[inline(never)]
pub fn gcd_mod(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline(never)]
pub fn digit_sum(mut n: u32) -> u32 {
    let mut s: u32 = 0;
    while n != 0 {
        s = s.wrapping_add(n % 10);
        n /= 10;
    }
    s
}

#[inline(never)]
pub fn dot_u32(a: *const u32, b: *const u32, n: u32) -> u32 {
    let mut acc: u32 = 0;
    let mut i: u32 = 0;
    while i < n {
        let x = unsafe { *a.wrapping_add(i as usize) };
        let y = unsafe { *b.wrapping_add(i as usize) };
        acc = acc.wrapping_add(x.wrapping_mul(y));
        i = i.wrapping_add(1);
    }
    acc
}

#[inline(never)]
pub fn horner_i32(x: i32, n: u32) -> i32 {
    let mut acc: i32 = 1;
    let mut i: u32 = 0;
    while i < n {
        acc = acc.wrapping_mul(x).wrapping_add(i as i32);
        i = i.wrapping_add(1);
    }
    acc
}
