pub fn probe(x: u32) -> u32 {
    let k = 3u32;
    let f = |v: u32| v.wrapping_mul(k);
    f(x)
}
