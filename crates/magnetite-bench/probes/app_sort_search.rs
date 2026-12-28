fn insertion_sort(v: &mut [u16]) {
    for i in 1..v.len() {
        let key = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > key {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = key;
    }
}

fn lower_bound(v: &[u16], target: u16) -> usize {
    let (mut lo, mut hi) = (0, v.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if v[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

pub fn probe(x: u32) -> u32 {
    let mut values = [0u16; 24];
    let mut seed = x | 1;
    for v in values.iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *v = (seed >> 7) as u16;
    }
    insertion_sort(&mut values);
    let sorted = values.windows(2).all(|w| w[0] <= w[1]);
    let at = lower_bound(&values, (x >> 3) as u16);
    let found = values.binary_search(&values[(x % 24) as usize]).is_ok();
    (at as u32) << 16 ^ values[5] as u32 ^ (values[23] as u32) << 8 ^ sorted as u32 ^ (found as u32) << 1
}
