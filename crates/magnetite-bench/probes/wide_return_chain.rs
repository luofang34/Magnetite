#[derive(Clone, Copy)]
struct Big {
    a: u64,
    b: u64,
    c: u32,
    d: bool,
}

#[inline(never)]
fn leaf(x: u32) -> Big {
    Big {
        a: (x as u64) << 33 | 5,
        b: !(x as u64),
        c: x.rotate_left(3),
        d: x & 1 == 1,
    }
}

#[inline(never)]
fn mid(x: u32, depth: u32) -> Big {
    if depth == 0 {
        return leaf(x);
    }
    let inner = mid(x ^ depth, depth - 1);
    let other = leaf(x.wrapping_add(depth));
    Big {
        a: inner.a.wrapping_add(other.b),
        b: inner.b ^ other.a,
        c: inner.c.wrapping_sub(other.c),
        d: inner.d != other.d,
    }
}

pub fn probe(x: u32) -> u32 {
    let r = mid(x, x % 5);
    (r.a as u32) ^ ((r.a >> 32) as u32) ^ (r.b as u32).wrapping_add((r.b >> 40) as u32) ^ r.c ^ r.d as u32
}
