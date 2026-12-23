// Loops a constant counts, in the shapes that leave them: an early way out, a skipped
// round, two loops in one another, a pointer stepped to its end, and an element whose
// address goes to a function the loop cannot see into.
#[inline(never)]
fn bump(cell: &mut u32, by: u32) -> u32 {
    let mut left = by & 3;
    let mut seen = *cell;
    while left > 0 {
        seen = seen.rotate_left(5) ^ by;
        left -= 1;
    }
    *cell = seen.wrapping_add(by);
    seen
}

pub fn probe(x: u32) -> u32 {
    let mut a = [x, x >> 3, x ^ 0x5a5a, 7, x.rotate_left(9), 1, 2, x & 0xff];
    let mut out = 0u32;

    for i in 0..8 {
        if a[i] & 0x1f == 3 {
            break;
        }
        if a[i] & 1 == 0 {
            continue;
        }
        out = out.wrapping_mul(31).wrapping_add(a[i]);
    }

    let mut grid = [[0u8; 4]; 3];
    for row in 0..3 {
        for col in 0..4 {
            grid[row][col] = (x >> (row * 4 + col)) as u8 ^ (row * col) as u8;
        }
    }
    for row in grid.iter() {
        for cell in row.iter().rev() {
            out = out.rotate_left(3) ^ *cell as u32;
        }
    }

    for i in 0..4 {
        out ^= bump(&mut a[i * 2], out.wrapping_add(i as u32));
    }
    for pair in a.chunks(2) {
        out = out.wrapping_add(pair[0] ^ pair[1].rotate_left(7));
    }
    for (i, w) in a.windows(3).enumerate() {
        out ^= w[0].wrapping_add(w[1]).wrapping_sub(w[2]) << i;
    }

    let mut i = 16;
    while i > 0 {
        i -= 1;
        out = out.wrapping_add(a[i & 7] >> (i & 3));
    }
    let mut j = 0;
    while j < 17 {
        out ^= a[j % 8].rotate_right(j as u32);
        j += 1;
    }
    out
}
