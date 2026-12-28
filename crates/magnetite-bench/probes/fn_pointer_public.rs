static WEIGHTS: [u32; 5] = [3, 14, 15, 92, 65];
static NAMES: [&str; 3] = ["alpha", "beta", "gamma"];

pub fn weigh(v: u32) -> u32 {
    WEIGHTS[(v % 5) as usize].wrapping_mul(v | 1)
}

pub fn name_len(v: u32) -> u32 {
    NAMES[(v % 3) as usize].len() as u32 ^ v
}

pub fn plain(v: u32) -> u32 {
    v.rotate_left(9)
}

fn seven(a: u64, b: u64, c: u64, d: u32) -> u32 {
    (a ^ b ^ c) as u32 ^ d
}

fn seven_framed(a: u64, b: u64, c: u64, d: u32) -> u32 {
    let parts = [a as u32, (b >> 32) as u32, c as u32, d];
    parts[(d & 3) as usize] ^ parts[0]
}

#[inline(never)]
fn through(f: fn(u32) -> u32, v: u32) -> u32 {
    f(v).wrapping_add(1)
}

pub fn probe(x: u32) -> u32 {
    let f: fn(u32) -> u32 = match x % 4 {
        0 => weigh,
        1 => name_len,
        2 => plain,
        _ => |v| v ^ 0xffff,
    };
    let g: fn(u64, u64, u64, u32) -> u32 = if x & 16 == 0 { seven } else { seven_framed };
    let wide = u64::from(x) << 30;
    through(f, x) ^ weigh(x >> 3) ^ g(wide, !wide, wide.rotate_left(13), x)
}
