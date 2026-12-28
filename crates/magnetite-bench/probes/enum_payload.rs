pub enum Shape {
    Circle(u32),
    Rect(u16, u16),
    Empty,
}

#[inline(never)]
fn make(x: u32) -> Shape {
    match x % 3 {
        0 => Shape::Circle(x),
        1 => Shape::Rect(x as u16, (x >> 16) as u16),
        _ => Shape::Empty,
    }
}

#[inline(never)]
fn area(s: Shape) -> u32 {
    match s {
        Shape::Circle(r) => r.wrapping_mul(3),
        Shape::Rect(w, h) => (w as u32).wrapping_mul(h as u32),
        Shape::Empty => 7,
    }
}

pub fn probe(x: u32) -> u32 {
    area(make(x))
}
