struct Ring<const N: usize> {
    items: [Option<u16>; N],
    head: usize,
    len: usize,
}

impl<const N: usize> Ring<N> {
    const fn new() -> Self {
        Ring { items: [None; N], head: 0, len: 0 }
    }

    fn push(&mut self, item: u16) -> Result<(), u16> {
        if self.len == N {
            return Err(item);
        }
        self.items[(self.head + self.len) % N] = Some(item);
        self.len += 1;
        Ok(())
    }

    fn pop(&mut self) -> Option<u16> {
        let item = self.items[self.head].take()?;
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(item)
    }

    fn iter(&self) -> impl Iterator<Item = u16> + '_ {
        (0..self.len).filter_map(move |i| self.items[(self.head + i) % N])
    }
}

pub fn probe(x: u32) -> u32 {
    let mut ring: Ring<5> = Ring::new();
    let mut dropped = 0u32;
    let mut popped = 0u32;
    let mut bits = x;
    for step in 0..24u16 {
        if bits & 3 != 0 {
            if let Err(item) = ring.push(step.wrapping_mul(x as u16) ^ (bits >> 8) as u16) {
                dropped = dropped.wrapping_add(item as u32 + 1);
            }
        } else if let Some(item) = ring.pop() {
            popped = popped.rotate_left(3) ^ item as u32;
        }
        bits = bits.rotate_right(2) ^ step as u32;
    }
    let sum: u32 = ring.iter().map(u32::from).sum();
    let max = ring.iter().max().unwrap_or(0) as u32;
    sum ^ max << 16 ^ dropped << 4 ^ popped ^ (ring.len as u32) << 28
}
