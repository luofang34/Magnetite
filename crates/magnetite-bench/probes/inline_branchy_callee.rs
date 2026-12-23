fn clamp_step(value: u32, low: u32, high: u32) -> u32 {
    if value < low {
        low + (low - value) / 2
    } else if value > high {
        high - (value - high) / 4
    } else {
        value
    }
}

fn mix(a: u32, b: u32) -> u32 {
    let mut acc = a;
    let mut left = b & 7;
    while left > 0 {
        acc = acc.rotate_left(5) ^ left;
        left -= 1;
    }
    acc
}

pub fn probe(x: u32) -> u32 {
    let low = x >> 20;
    let high = low + 1000;
    let before = x ^ 0x5A5A;
    let first = clamp_step(x & 0xFFFF, low, high);
    let second = clamp_step(before & 0x3FFF, first / 2, high);
    let third = mix(first, second);
    let mut total = before.wrapping_add(third);
    let mut round = 0;
    while round < 4 {
        total = total.wrapping_add(clamp_step(total & 0xFFF, round * 100, high) ^ mix(total, round));
        round += 1;
    }
    total ^ first ^ second.wrapping_mul(3) ^ low
}
