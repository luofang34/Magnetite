pub fn probe(x: u32) -> u32 {
    let mut low = x;
    let mut cells = [x ^ 1, x ^ 2, x ^ 3, x ^ 4];
    let mut high = !x;
    let base = cells.as_mut_ptr();
    // Out of the array and back, without reading on the way.
    let far = base.wrapping_sub(100).wrapping_add(103);
    let near = far.wrapping_sub(2);
    unsafe {
        *far = (*far).wrapping_add(low);
        *near = (*near).rotate_left(3) ^ high;
    }
    low = low.wrapping_add(cells[3]);
    high ^= cells[1];
    let lone = &mut low as *mut u32;
    unsafe {
        *lone = (*lone).wrapping_mul(3);
    }
    low ^ high ^ cells[0] ^ cells[2].wrapping_add(cells[3])
}
