pub fn probe(x: u32) -> u32 {
    assert!(x != 7, "seven is not allowed");
    assert_eq!(x & 0x8000_0000, 0);
    x + 1
}
