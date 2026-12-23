struct Fir<const N: usize> {
    taps: [i16; N],
    history: [i16; N],
    at: usize,
}

impl<const N: usize> Fir<N> {
    fn new(taps: [i16; N]) -> Self {
        Fir { taps, history: [0; N], at: 0 }
    }

    fn step(&mut self, sample: i16) -> i32 {
        self.history[self.at] = sample;
        self.at = (self.at + 1) % N;
        let mut acc = 0i32;
        for (k, tap) in self.taps.iter().enumerate() {
            let sample = self.history[(self.at + N - 1 - k) % N];
            acc += *tap as i32 * sample as i32;
        }
        acc >> 8
    }
}

pub fn probe(x: u32) -> u32 {
    let mut fir = Fir::new([3, -9, 22, 121, 121, 22, -9, 3]);
    let mut out = 0i32;
    let mut phase = x;
    for n in 0..20 {
        phase = phase.wrapping_mul(1664525).wrapping_add(1013904223);
        let sample = (phase >> 16) as i16;
        let y = fir.step(sample);
        out = out.wrapping_add(y ^ n).max(-1_000_000).min(1_000_000) ^ (y << 3);
    }
    out as u32
}
