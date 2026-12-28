static mut SCRATCH: [u32; 4] = [1, 2, 3, 4];

pub fn probe(x: u32) -> u32 {
    // Written before it is read, so the answer does not depend on earlier calls.
    unsafe {
        SCRATCH[(x % 4) as usize] = x;
        SCRATCH[((x + 1) % 4) as usize] = !x;
        SCRATCH[(x % 4) as usize] ^ SCRATCH[((x + 1) % 4) as usize] >> 3
    }
}
