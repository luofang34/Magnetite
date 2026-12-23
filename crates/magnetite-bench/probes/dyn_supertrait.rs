trait Named {
    fn tag(&self) -> u32;
}

trait Counter: Named {
    fn step(&mut self) -> Option<u32>;
    fn tagged(&mut self) -> u32 {
        match self.step() {
            Some(v) => v ^ self.tag(),
            None => self.tag(),
        }
    }
}

struct Down(u32);

struct Skip {
    at: u32,
    by: u32,
    left: u8,
}

impl Named for Down {
    fn tag(&self) -> u32 {
        0xd0d0_0000 | self.0
    }
}

impl Counter for Down {
    fn step(&mut self) -> Option<u32> {
        if self.0 == 0 {
            None
        } else {
            self.0 -= 1;
            Some(self.0)
        }
    }
}

impl Named for Skip {
    fn tag(&self) -> u32 {
        self.by
    }
}

impl Counter for Skip {
    fn step(&mut self) -> Option<u32> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        self.at = self.at.wrapping_add(self.by);
        Some(self.at)
    }
    fn tagged(&mut self) -> u32 {
        self.step().unwrap_or(7).wrapping_mul(3)
    }
}

#[inline(never)]
fn run(c: &mut dyn Counter) -> u32 {
    let mut sum = c.tag();
    while let Some(v) = c.step() {
        sum = sum.rotate_left(3).wrapping_add(v);
        if sum & 0x40 != 0 {
            sum ^= c.tagged();
        }
    }
    sum
}

#[inline(never)]
fn sum_iter(it: &mut dyn Iterator<Item = u32>) -> u32 {
    let mut sum = 0u32;
    for v in it {
        sum = sum.wrapping_mul(17).wrapping_add(v);
    }
    sum
}

pub fn probe(x: u32) -> u32 {
    let mut down = Down(x & 7);
    let mut skip = Skip { at: x, by: (x >> 4) | 1, left: (x & 3) as u8 + 2 };
    let a = run(&mut down);
    let b = run(&mut skip);
    let data = [x, x >> 1, x >> 2, 5];
    let mut evens = data.iter().copied().filter(|v| v & 1 == 0);
    let mut range = (x & 15)..(x & 15) + 4;
    let c = if x & 1 == 0 { sum_iter(&mut evens) } else { sum_iter(&mut range) };
    a ^ b.rotate_left(7) ^ c
}
