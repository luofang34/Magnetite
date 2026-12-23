pub fn probe(x: u32) -> u32 {
    let (sum, carry) = x.overflowing_add(0xFFFF_FF00);
    sum ^ carry as u32
}
