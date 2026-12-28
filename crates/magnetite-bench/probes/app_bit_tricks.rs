fn isqrt(n: u32) -> u32 {
    if n == 0 {
        return 0;
    }
    let mut bit = 1u32 << ((31 - n.leading_zeros()) & !1);
    let (mut rest, mut root) = (n, 0u32);
    while bit != 0 {
        if rest >= root + bit {
            rest -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    if a == 0 || b == 0 {
        return a | b;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    while b != 0 {
        b >>= b.trailing_zeros();
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        b -= a;
    }
    a << shift
}

pub fn probe(x: u32) -> u32 {
    let ones = x.count_ones();
    let parity = (x ^ x >> 16).count_ones() & 1;
    let swapped = x.swap_bytes() ^ x.reverse_bits();
    let high = if x == 0 { 32 } else { x.leading_zeros() };
    let pow2 = x.checked_next_power_of_two().unwrap_or(0);
    let wide = ((x as u64) << 17 | 5).trailing_zeros() + ((x as u64) << 3).leading_zeros();
    isqrt(x) ^ gcd(x, 0x00FF_F000) << 8 ^ ones << 24 ^ parity ^ swapped ^ high << 3 ^ pow2 ^ wide << 16
}
