trait Shape {
    fn area(&self) -> u32;
    fn scaled(&self, by: u32, offset: u32) -> u32 {
        self.area().wrapping_mul(by).wrapping_add(offset)
    }
    fn corners(&self) -> (u32, u32, u8);
}

struct Rect {
    w: u32,
    h: u32,
}

struct Circle {
    r: u16,
}

struct Grid {
    cells: [u8; 6],
    stride: u32,
}

impl Shape for Rect {
    fn area(&self) -> u32 {
        self.w.wrapping_mul(self.h)
    }
    fn corners(&self) -> (u32, u32, u8) {
        (self.w, self.h, 4)
    }
}

impl Shape for Circle {
    fn area(&self) -> u32 {
        3u32.wrapping_mul(u32::from(self.r)).wrapping_mul(u32::from(self.r))
    }
    fn scaled(&self, by: u32, offset: u32) -> u32 {
        self.area() ^ by ^ offset
    }
    fn corners(&self) -> (u32, u32, u8) {
        (u32::from(self.r), 0, 0)
    }
}

impl Shape for Grid {
    fn area(&self) -> u32 {
        let mut sum = 0u32;
        for &c in &self.cells {
            sum = sum.wrapping_add(u32::from(c)).wrapping_mul(self.stride | 1);
        }
        sum
    }
    fn corners(&self) -> (u32, u32, u8) {
        (self.stride, u32::from(self.cells[5]), self.cells[0])
    }
}

#[inline(never)]
fn total(shapes: &[&dyn Shape], by: u32) -> u32 {
    let mut sum = 0u32;
    for (i, s) in shapes.iter().enumerate() {
        let (a, b, n) = s.corners();
        sum = sum.rotate_left(5) ^ s.scaled(by, i as u32) ^ a.wrapping_sub(b) ^ u32::from(n);
    }
    sum
}

pub fn probe(x: u32) -> u32 {
    let rect = Rect { w: x & 0xff, h: (x >> 8) & 0xff };
    let circle = Circle { r: (x >> 16) as u16 };
    let grid = Grid { cells: [x as u8, 2, 3, (x >> 24) as u8, 5, 6], stride: x >> 30 };
    let first: &dyn Shape = if x & 1 == 0 { &rect } else { &circle };
    let shapes: [&dyn Shape; 4] = [first, &grid, &circle, &rect];
    total(&shapes[(x & 1) as usize..], x | 3)
}
