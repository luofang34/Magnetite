type M4 = [[i32; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0i32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0i32;
            for k in 0..4 {
                acc = acc.wrapping_add(a[i][k].wrapping_mul(b[k][j]));
            }
            out[i][j] = acc;
        }
    }
    out
}

fn transpose(m: &M4) -> M4 {
    let mut out = *m;
    for i in 0..4 {
        for j in i + 1..4 {
            let t = out[i][j];
            out[i][j] = out[j][i];
            out[j][i] = t;
        }
    }
    out
}

pub fn probe(x: u32) -> u32 {
    let mut a = [[0i32; 4]; 4];
    for (i, row) in a.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = ((x >> (i * 4 + j)) & 0xF) as i32 - 7;
        }
    }
    let b = transpose(&a);
    let c = mul(&a, &b);
    let d = mul(&c, &a);
    let trace: i32 = (0..4).map(|i| d[i][i]).fold(0, i32::wrapping_add);
    trace as u32 ^ c[1][2] as u32 ^ (d[3][0] as u32).rotate_left(11)
}
