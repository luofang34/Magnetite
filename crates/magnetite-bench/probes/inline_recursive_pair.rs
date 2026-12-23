fn even_steps(n: u32, acc: u32) -> u32 {
    if n == 0 {
        acc
    } else {
        odd_steps(n - 1, acc.wrapping_mul(3).wrapping_add(n))
    }
}

fn odd_steps(n: u32, acc: u32) -> u32 {
    if n == 0 {
        acc ^ 0xFFFF
    } else {
        even_steps(n - 1, acc.rotate_left(7) ^ n)
    }
}

fn depth(n: u32) -> u32 {
    if n < 2 {
        n
    } else {
        depth(n - 1).wrapping_add(depth(n - 2)).wrapping_add(n & 1)
    }
}

pub fn probe(x: u32) -> u32 {
    let n = x & 15;
    even_steps(n, x) ^ odd_steps(n / 2, !x) ^ depth(n & 7)
}
