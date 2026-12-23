#[derive(Clone, Copy)]
struct Stage {
    run: fn(u32, u32) -> u32,
    key: u32,
    done: Option<fn(u32) -> u32>,
}

fn scramble(v: u32, key: u32) -> u32 {
    (v ^ key).wrapping_mul(0x0101_0101)
}

fn shift(v: u32, key: u32) -> u32 {
    v.rotate_right(key & 31).wrapping_add(key)
}

fn finish(v: u32) -> u32 {
    !v
}

#[inline(never)]
fn run_all(stages: &[Stage], mut v: u32) -> u32 {
    for s in stages {
        v = (s.run)(v, s.key);
        if let Some(done) = s.done {
            v = done(v);
        }
    }
    v
}

pub fn probe(x: u32) -> u32 {
    let mut stages = [
        Stage { run: scramble, key: x | 1, done: None },
        Stage { run: shift, key: x >> 3, done: Some(finish) },
        Stage { run: scramble, key: 0xdead_beef, done: None },
    ];
    if x & 4 != 0 {
        stages.swap(0, 1);
    }
    if x & 8 != 0 {
        stages[2].done = Some(finish);
        stages[2].run = shift;
    }
    run_all(&stages, x)
}
