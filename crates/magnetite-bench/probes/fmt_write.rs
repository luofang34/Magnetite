use core::fmt::Write;
struct Buf {
    bytes: [u8; 16],
    len: usize,
}
impl Write for Buf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for &b in s.as_bytes() {
            if self.len < 16 {
                self.bytes[self.len] = b;
                self.len += 1;
            }
        }
        Ok(())
    }
}
pub fn probe(x: u32) -> u32 {
    let mut buf = Buf { bytes: [0; 16], len: 0 };
    let _ = write!(buf, "{}-{:x}", x, x >> 8);
    let mut h = buf.len as u32;
    for &b in &buf.bytes {
        h = h.wrapping_mul(31).wrapping_add(b as u32);
    }
    h
}
