#![no_std]

#[inline(never)]
pub fn fib_rec(n: u32) -> u32 {
    if n < 2 {
        n
    } else {
        fib_rec(n.wrapping_sub(1)).wrapping_add(fib_rec(n.wrapping_sub(2)))
    }
}

/// Takeuchi function: three live arguments across three recursive calls.
#[inline(never)]
pub fn tak(x: i32, y: i32, z: i32) -> i32 {
    if y < x {
        tak(
            tak(x.wrapping_sub(1), y, z),
            tak(y.wrapping_sub(1), z, x),
            tak(z.wrapping_sub(1), x, y),
        )
    } else {
        z
    }
}

#[inline(never)]
pub fn ackermann(m: u32, n: u32) -> u32 {
    if m == 0 {
        n.wrapping_add(1)
    } else if n == 0 {
        ackermann(m.wrapping_sub(1), 1)
    } else {
        ackermann(m.wrapping_sub(1), ackermann(m, n.wrapping_sub(1)))
    }
}

#[inline(never)]
pub fn mix4(a: u32, b: u32, c: u32, d: u32) -> u32 {
    (a ^ (b << 3u32)).wrapping_add(c).wrapping_sub(d >> 2u32)
}

#[inline(never)]
pub fn call_chain(n: u32) -> u32 {
    let mut acc: u32 = 0x1357_9BDF;
    let mut i: u32 = 0;
    while i < n {
        acc = mix4(acc, i, acc >> 7u32, i ^ 0x55);
        i = i.wrapping_add(1);
    }
    acc
}

#[inline(never)]
pub fn sum_wide(a: u64, b: u64, c: u64) -> u64 {
    a.wrapping_add(b ^ (c << 9u32)).wrapping_sub(c >> 3u32)
}

#[inline(never)]
pub fn call_chain_wide(n: u32) -> u64 {
    let mut acc: u64 = 0x0123_4567_89AB_CDEF;
    let mut i: u32 = 0;
    while i < n {
        acc = sum_wide(acc, i as u64, acc >> 11u32);
        i = i.wrapping_add(1);
    }
    acc
}
