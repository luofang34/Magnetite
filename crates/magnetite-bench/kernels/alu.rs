#![no_std]

#[inline(never)]
pub fn gcd_sub(mut a: u32, mut b: u32) -> u32 {
    if a == 0 {
        return b;
    }
    while b != 0 {
        if a > b {
            a = a.wrapping_sub(b);
        } else {
            b = b.wrapping_sub(a);
        }
    }
    a
}

#[inline(never)]
pub fn fib_iter(n: u32) -> u32 {
    let mut a: u32 = 0;
    let mut b: u32 = 1;
    let mut i: u32 = 0;
    while i < n {
        let next = a.wrapping_add(b);
        a = b;
        b = next;
        i = i.wrapping_add(1);
    }
    a
}

#[inline(never)]
pub fn collatz_steps(mut n: u32) -> u32 {
    let mut steps: u32 = 0;
    while n != 1 {
        if n & 1 == 0 {
            n >>= 1u32;
        } else {
            n = n.wrapping_add(n << 1u32).wrapping_add(1);
        }
        steps = steps.wrapping_add(1);
    }
    steps
}

#[inline(never)]
pub fn collatz_total(limit: u32) -> u32 {
    let mut n: u32 = 1;
    let mut total: u32 = 0;
    while n < limit {
        total = total.wrapping_add(collatz_steps(n));
        n = n.wrapping_add(1);
    }
    total
}

#[inline(never)]
pub fn isqrt(n: u32) -> u32 {
    let mut x = n;
    let mut res: u32 = 0;
    let mut bit: u32 = 1 << 30u32;
    while bit > x {
        bit >>= 2u32;
    }
    while bit != 0 {
        let t = res.wrapping_add(bit);
        if x >= t {
            x = x.wrapping_sub(t);
            res = (res >> 1u32).wrapping_add(bit);
        } else {
            res >>= 1u32;
        }
        bit >>= 2u32;
    }
    res
}

#[inline(never)]
pub fn isqrt_total(limit: u32) -> u32 {
    let mut n: u32 = 0;
    let mut total: u32 = 0;
    while n < limit {
        total = total.wrapping_add(isqrt(n.wrapping_add(n << 7u32)));
        n = n.wrapping_add(1);
    }
    total
}

#[inline(never)]
pub fn popcount64(mut x: u64) -> u32 {
    let mut count: u32 = 0;
    while x != 0 {
        x &= x.wrapping_sub(1);
        count = count.wrapping_add(1);
    }
    count
}

#[inline(never)]
pub fn xorshift64(seed: u64, n: u32) -> u64 {
    let mut x = seed;
    let mut i: u32 = 0;
    while i < n {
        x ^= x << 13u32;
        x ^= x >> 7u32;
        x ^= x << 17u32;
        i = i.wrapping_add(1);
    }
    x
}

#[inline(never)]
pub fn xorshift_popcount(seed: u64, n: u32) -> u32 {
    let mut x = seed;
    let mut total: u32 = 0;
    let mut i: u32 = 0;
    while i < n {
        x = xorshift64(x, 1);
        total = total.wrapping_add(popcount64(x));
        i = i.wrapping_add(1);
    }
    total
}

/// ChaCha-style add/rotate/xor quarter rounds over four live `u32` words.
#[inline(never)]
pub fn arx_mix(seed: u32, rounds: u32) -> u32 {
    let mut a: u32 = seed ^ 0x6170_7865;
    let mut b: u32 = seed.wrapping_add(0x3320_646E);
    let mut c: u32 = seed ^ 0x7962_2D32;
    let mut d: u32 = seed.wrapping_sub(0x6B20_6574);
    let mut i: u32 = 0;
    while i < rounds {
        a = a.wrapping_add(b);
        d ^= a;
        d = (d << 16u32) | (d >> 16u32);
        c = c.wrapping_add(d);
        b ^= c;
        b = (b << 12u32) | (b >> 20u32);
        a = a.wrapping_add(b);
        d ^= a;
        d = (d << 8u32) | (d >> 24u32);
        c = c.wrapping_add(d);
        b ^= c;
        b = (b << 7u32) | (b >> 25u32);
        i = i.wrapping_add(1);
    }
    a ^ b ^ c ^ d
}

/// Narrow-width arithmetic: every operation wraps at 8 or 16 bits.
#[inline(never)]
pub fn narrow_mix(seed: u8, n: u32) -> u32 {
    let mut a: u8 = seed;
    let mut b: i16 = 0x1234;
    let mut i: u32 = 0;
    while i < n {
        a = a.wrapping_add(a << 3u32) ^ (a >> 5u32);
        a = a.wrapping_add(0x3B);
        b = b.wrapping_sub(a as i16).wrapping_add(b >> 3u32);
        if b < 0 {
            b = b.wrapping_add(0x0101);
        }
        i = i.wrapping_add(1);
    }
    (a as u32) | (((b as u16) as u32) << 8u32)
}

#[inline(never)]
pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(never)]
pub fn clamp_walk(n: u32) -> i32 {
    let mut acc: i32 = 0;
    let mut x: i32 = -700;
    let mut i: u32 = 0;
    while i < n {
        acc = acc.wrapping_add(clamp_i32(x, -256, 255));
        x = x.wrapping_add(37);
        if x > 900 {
            x = x.wrapping_sub(1700);
        }
        i = i.wrapping_add(1);
    }
    acc
}
