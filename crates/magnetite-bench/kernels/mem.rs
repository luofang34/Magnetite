#![no_std]

#[inline(never)]
pub fn sum_u32(base: *const u32, n: u32) -> u32 {
    let mut i: u32 = 0;
    let mut sum: u32 = 0;
    while i < n {
        sum = sum.wrapping_add(unsafe { *base.wrapping_add(i as usize) });
        i = i.wrapping_add(1);
    }
    sum
}

#[inline(never)]
pub fn copy_u8(dst: *mut u8, src: *const u8, n: u32) -> u32 {
    let mut i: u32 = 0;
    while i < n {
        unsafe {
            *dst.wrapping_add(i as usize) = *src.wrapping_add(i as usize);
        }
        i = i.wrapping_add(1);
    }
    n
}

#[inline(never)]
pub fn reverse_u8(base: *mut u8, n: u32) -> u32 {
    if n < 2 {
        return 0;
    }
    let mut lo: u32 = 0;
    let mut hi: u32 = n.wrapping_sub(1);
    let mut swaps: u32 = 0;
    while lo < hi {
        unsafe {
            let a = *base.wrapping_add(lo as usize);
            let b = *base.wrapping_add(hi as usize);
            *base.wrapping_add(lo as usize) = b;
            *base.wrapping_add(hi as usize) = a;
        }
        lo = lo.wrapping_add(1);
        hi = hi.wrapping_sub(1);
        swaps = swaps.wrapping_add(1);
    }
    swaps
}

#[inline(never)]
pub fn bubble_sort_u32(base: *mut u32, n: u32) -> u32 {
    let mut swaps: u32 = 0;
    let mut end: u32 = n;
    while end > 1 {
        let mut i: u32 = 1;
        while i < end {
            unsafe {
                let p0 = base.wrapping_add(i.wrapping_sub(1) as usize);
                let p1 = base.wrapping_add(i as usize);
                let a = *p0;
                let b = *p1;
                if a > b {
                    *p0 = b;
                    *p1 = a;
                    swaps = swaps.wrapping_add(1);
                }
            }
            i = i.wrapping_add(1);
        }
        end = end.wrapping_sub(1);
    }
    swaps
}

#[inline(never)]
pub fn insertion_sort_i16(base: *mut i16, n: u32) -> u32 {
    let mut moves: u32 = 0;
    let mut i: u32 = 1;
    while i < n {
        let key = unsafe { *base.wrapping_add(i as usize) };
        let mut j: u32 = i;
        while j > 0 {
            let prev = unsafe { *base.wrapping_add(j.wrapping_sub(1) as usize) };
            if prev <= key {
                break;
            }
            unsafe {
                *base.wrapping_add(j as usize) = prev;
            }
            moves = moves.wrapping_add(1);
            j = j.wrapping_sub(1);
        }
        unsafe {
            *base.wrapping_add(j as usize) = key;
        }
        i = i.wrapping_add(1);
    }
    moves
}

#[inline(never)]
pub fn sieve(flags: *mut u8, n: u32) -> u32 {
    let mut i: u32 = 0;
    while i < n {
        unsafe {
            *flags.wrapping_add(i as usize) = 1;
        }
        i = i.wrapping_add(1);
    }
    let mut count: u32 = 0;
    let mut p: u32 = 2;
    while p < n {
        if unsafe { *flags.wrapping_add(p as usize) } != 0 {
            count = count.wrapping_add(1);
            let mut k: u32 = p.wrapping_add(p);
            while k < n {
                unsafe {
                    *flags.wrapping_add(k as usize) = 0;
                }
                k = k.wrapping_add(p);
            }
        }
        p = p.wrapping_add(1);
    }
    count
}

#[inline(never)]
pub fn binary_search_u32(base: *const u32, n: u32, key: u32) -> u32 {
    let mut lo: u32 = 0;
    let mut hi: u32 = n;
    while lo < hi {
        let mid = lo.wrapping_add(hi.wrapping_sub(lo) >> 1u32);
        let v = unsafe { *base.wrapping_add(mid as usize) };
        if v < key {
            lo = mid.wrapping_add(1);
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline(never)]
pub fn sort_then_search(base: *mut u32, n: u32) -> u32 {
    let swaps = bubble_sort_u32(base, n);
    let mut hits: u32 = 0;
    let mut i: u32 = 0;
    while i < n {
        let key = unsafe { *base.wrapping_add(i as usize) };
        hits = hits.wrapping_add(binary_search_u32(base as *const u32, n, key));
        i = i.wrapping_add(1);
    }
    hits ^ swaps
}

#[inline(never)]
pub fn crc32_bitwise(base: *const u8, len: u32) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    let mut i: u32 = 0;
    while i < len {
        crc ^= unsafe { *base.wrapping_add(i as usize) } as u32;
        let mut k: u32 = 0;
        while k < 8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1u32) ^ (0xEDB8_8320 & mask);
            k = k.wrapping_add(1);
        }
        i = i.wrapping_add(1);
    }
    !crc
}

#[inline(never)]
pub fn prefix_sum_u64(base: *mut u64, n: u32) -> u64 {
    let mut acc: u64 = 0;
    let mut i: u32 = 0;
    while i < n {
        unsafe {
            let p = base.wrapping_add(i as usize);
            acc = acc.wrapping_add(*p);
            *p = acc;
        }
        i = i.wrapping_add(1);
    }
    acc
}

#[inline(never)]
pub fn histogram_u8(src: *const u8, n: u32, hist: *mut u32) -> u32 {
    let mut i: u32 = 0;
    while i < 16 {
        unsafe {
            *hist.wrapping_add(i as usize) = 0;
        }
        i = i.wrapping_add(1);
    }
    i = 0;
    while i < n {
        let bucket = (unsafe { *src.wrapping_add(i as usize) } >> 4u32) as usize;
        unsafe {
            let p = hist.wrapping_add(bucket);
            *p = (*p).wrapping_add(1);
        }
        i = i.wrapping_add(1);
    }
    let mut best: u32 = 0;
    i = 0;
    while i < 16 {
        let v = unsafe { *hist.wrapping_add(i as usize) };
        if v > best {
            best = v;
        }
        i = i.wrapping_add(1);
    }
    best
}

#[inline(never)]
pub fn sum_signed_i8(base: *const i8, n: u32) -> i32 {
    let mut i: u32 = 0;
    let mut sum: i32 = 0;
    while i < n {
        sum = sum.wrapping_add(unsafe { *base.wrapping_add(i as usize) } as i32);
        i = i.wrapping_add(1);
    }
    sum
}
