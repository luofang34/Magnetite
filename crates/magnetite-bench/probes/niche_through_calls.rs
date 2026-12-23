use core::num::NonZero;

#[inline(never)]
fn find(items: &[u32], needle: u32) -> Option<&u32> {
    let mut i = 0;
    while i < items.len() {
        if items[i] & 0xFF == needle & 0xFF {
            return Some(&items[i]);
        }
        i += 1;
    }
    None
}

#[inline(never)]
fn checked(x: u32, y: u32) -> Option<NonZero<u32>> {
    NonZero::new(x.wrapping_sub(y))
}

#[inline(never)]
fn bump(slot: &mut Option<NonZero<u32>>, by: u32) -> bool {
    match slot {
        Some(n) => {
            *slot = NonZero::new(n.get().wrapping_add(by));
            true
        }
        None => {
            *slot = NonZero::new(by);
            false
        }
    }
}

pub fn probe(x: u32) -> u32 {
    let items = [x, x >> 8, x >> 16, 7, x ^ 0x55];
    let found = find(&items, x >> 8).map_or(99, |v| *v);
    let missing = find(&items[..2], 0x1234_5678 ^ x).is_some() as u32;
    let mut slot = checked(x & 15, 3);
    let was = bump(&mut slot, x % 4);
    let again = bump(&mut slot, 4u32.wrapping_sub(x % 4) & 3);
    found ^ missing << 31 ^ slot.map_or(0xABCD, NonZero::get) << 4 ^ (was as u32) << 1 ^ again as u32
}
