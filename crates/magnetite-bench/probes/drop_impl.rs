use core::cell::Cell;

struct Noisy<'a> {
    log: &'a Cell<u32>,
    id: u32,
}

impl Drop for Noisy<'_> {
    fn drop(&mut self) {
        self.log.set(self.log.get().wrapping_mul(10).wrapping_add(self.id));
    }
}

struct Pair<'a> {
    first: Noisy<'a>,
    second: Noisy<'a>,
}

fn build<'a>(log: &'a Cell<u32>, x: u32) -> Pair<'a> {
    let _scratch = Noisy { log, id: 1 };
    Pair { first: Noisy { log, id: 2 + (x & 1) }, second: Noisy { log, id: 4 } }
}

pub fn probe(x: u32) -> u32 {
    let log = Cell::new(0);
    {
        let pair = build(&log, x);
        let _early = Noisy { log: &log, id: 5 };
        if x & 2 != 0 {
            drop(pair.second);
        }
        let moved = pair.first;
        if x & 4 != 0 {
            core::mem::forget(moved);
        }
        let _boxed: Option<Noisy> = (x & 8 != 0).then(|| Noisy { log: &log, id: 6 });
        let _many = [Noisy { log: &log, id: 7 }, Noisy { log: &log, id: 8 }];
    }
    log.get() ^ x << 28
}
