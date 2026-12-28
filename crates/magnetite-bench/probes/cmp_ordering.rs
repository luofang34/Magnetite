use core::cmp::Ordering;

#[inline(never)]
fn order(a: i64, b: i64) -> Ordering {
    a.cmp(&b)
}

pub fn probe(x: u32) -> u32 {
    let u = match x.cmp(&100) {
        Ordering::Less => 1,
        Ordering::Equal => 2,
        Ordering::Greater => 3,
    };
    let s = match order(x as i32 as i64, -5) {
        Ordering::Less => 10,
        Ordering::Equal => 20,
        Ordering::Greater => 30,
    };
    u + s + ((x as i8).cmp(&3) as i32 as u32)
}
