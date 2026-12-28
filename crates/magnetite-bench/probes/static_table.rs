static T: [u32; 4] = [11, 22, 33, 44];

pub fn probe(x: u32) -> u32 {
    T[(x & 3) as usize]
}
