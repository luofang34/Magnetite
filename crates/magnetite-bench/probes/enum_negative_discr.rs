#[derive(Clone, Copy)]
#[repr(i16)]
pub enum Level {
    Low = -300,
    Mid = 0,
    High = 1000,
}

#[inline(never)]
fn level(x: u32) -> Level {
    if x < 10 {
        Level::Low
    } else if x < 1000 {
        Level::Mid
    } else {
        Level::High
    }
}

pub fn probe(x: u32) -> u32 {
    let l = level(x);
    (l as i16 as i32 as u32) ^ matches!(l, Level::Mid) as u32
}
