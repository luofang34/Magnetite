trait Sink {
    fn push(&mut self, v: u32);
    fn result(&self) -> u32;
}

struct Sum(u32);

struct Window {
    last: [u32; 3],
    at: usize,
}

impl Sink for Sum {
    fn push(&mut self, v: u32) {
        self.0 = self.0.wrapping_add(v);
    }
    fn result(&self) -> u32 {
        self.0
    }
}

impl Sink for Window {
    fn push(&mut self, v: u32) {
        self.last[self.at % 3] = v;
        self.at += 1;
    }
    fn result(&self) -> u32 {
        self.last[0] ^ self.last[1].rotate_left(8) ^ self.last[2].rotate_left(16) ^ self.at as u32
    }
}

#[inline(never)]
fn feed(sink: &mut dyn Sink, seed: u32, n: u32) {
    let mut v = seed;
    let mut i = 0;
    while i < n {
        v = v.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        sink.push(v >> 7);
        i += 1;
    }
}

#[inline(never)]
fn drain(sink: &dyn Sink) -> u32 {
    sink.result()
}

pub fn probe(x: u32) -> u32 {
    let mut sum = Sum(x);
    let mut window = Window { last: [0; 3], at: 0 };
    {
        let sink: &mut dyn Sink = if x & 2 == 0 { &mut sum } else { &mut window };
        feed(sink, x, 4 + (x & 3));
        feed(sink, !x, 2);
    }
    feed(&mut window, x ^ 0xabc, 1);
    drain(&sum).wrapping_add(drain(&window))
}
