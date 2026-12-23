struct Grid {
    cells: [u16; 6],
    bias: u32,
}

#[inline(never)]
fn rotate(mut a: [u32; 5], by: u32) -> [u32; 5] {
    let mut i = 0;
    while i < 5 {
        a[i] = a[i].rotate_left(by + i as u32);
        i += 1;
    }
    a.swap(0, 4);
    a
}

#[inline(never)]
fn grid(a: [u32; 5], seed: [u8; 3]) -> Grid {
    let mut g = Grid { cells: [0; 6], bias: seed[1] as u32 };
    let mut i = 0;
    while i < 6 {
        g.cells[i] = (a[i % 5] >> (seed[i % 3] & 15)) as u16;
        i += 1;
    }
    g
}

#[inline(never)]
fn fold(g: Grid) -> u32 {
    let mut t = g.bias;
    let mut i = 0;
    while i < g.cells.len() {
        t = t.wrapping_mul(131).wrapping_add(g.cells[i] as u32);
        i += 1;
    }
    t
}

pub fn probe(x: u32) -> u32 {
    let mut a = [x, x ^ 0xFF, 3, x >> 7, 0x8000_0001];
    let b = rotate(a, x & 7);
    a = rotate(a, 3);
    let g = grid(b, [1, 2, 3]);
    fold(g) ^ a[(x % 5) as usize] ^ fold(grid(a, [x as u8, 9, (x >> 8) as u8]))
}
