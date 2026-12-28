// Comparisons that an earlier branch on the same two values settles, some of them turned
// around or weaker than the one that was made.
#[inline(never)]
fn classify(a: u32, b: u32, c: i32, d: i32) -> u32 {
    let mut r = 0u32;
    if a < b {
        r |= 1;
        if b > a {
            r |= 2;
        }
        if a >= b {
            r |= 4;
        }
        if a == b {
            r |= 8;
        }
        if a != b {
            r |= 16;
        }
    } else {
        if a <= b {
            r |= 32;
            if a == b {
                r |= 64;
            }
        }
        if b < a {
            r |= 128;
        }
    }
    if c < d {
        if d <= c {
            r |= 256;
        }
        if c != d {
            r |= 512;
        }
        // The same bits compared as unsigned values are another matter.
        if (c as u32) < (d as u32) {
            r |= 1024;
        }
    } else if c == d {
        if c > d {
            r |= 2048;
        }
        if c >= d {
            r |= 4096;
        }
    }
    r
}

pub fn probe(x: u32) -> u32 {
    let a = x & 3;
    let b = (x >> 2) & 3;
    let c = ((x >> 4) & 7) as i32 - 4;
    let d = ((x >> 7) & 7) as i32 - 4;
    let first = classify(a, b, c, d);
    let second = classify(x, x.rotate_left(13), x as i32, (x ^ 0x8000_0000) as i32);
    first ^ second.rotate_left(16)
}
