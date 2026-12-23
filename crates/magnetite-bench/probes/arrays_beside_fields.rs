// Arrays indexed by values that are not constants, in locals that hold counts, sums and
// other arrays beside them: a ring of halves, elements with an array of their own, rows of
// rows, and elements of one byte and of eight.
struct Ring {
    slots: [u16; 8],
    head: usize,
    len: usize,
    sum: u32,
}

impl Ring {
    fn push(&mut self, value: u16) {
        let at = (self.head + self.len) & 7;
        if self.len == 8 {
            self.sum = self.sum.wrapping_sub(self.slots[self.head] as u32);
            self.head = (self.head + 1) & 7;
        } else {
            self.len += 1;
        }
        self.slots[at] = value;
        self.sum = self.sum.wrapping_add(value as u32);
    }
}

struct Cell {
    pair: [u8; 2],
    weight: u32,
}

struct Grid {
    cells: [Cell; 4],
    rows: [[u16; 3]; 3],
    picks: u32,
    last: u64,
}

#[inline(never)]
fn bump(cell: &mut Cell, by: u32) -> u32 {
    cell.weight = cell.weight.rotate_left(5) ^ by;
    cell.pair[(by & 1) as usize] ^= by as u8;
    cell.weight.wrapping_add(cell.pair[0] as u32)
}

pub fn probe(x: u32) -> u32 {
    let mut ring = Ring {
        slots: [0; 8],
        head: 0,
        len: 0,
        sum: 0,
    };
    let mut i = 0u32;
    while i < 11 {
        ring.push((x.rotate_left(i) ^ i) as u16);
        i += 1;
    }

    let mut grid = Grid {
        cells: [
            Cell { pair: [1, 2], weight: x },
            Cell { pair: [3, 5], weight: !x },
            Cell { pair: [8, 13], weight: x >> 3 },
            Cell { pair: [21, 34], weight: 7 },
        ],
        rows: [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        picks: 0,
        last: 0,
    };
    let mut k = x ^ ring.sum;
    let mut j = 0u32;
    while j < 9 {
        let c = (k & 3) as usize;
        let h = ((k >> 2) & 1) as usize;
        let r = ((k >> 3) % 3) as usize;
        let col = ((k >> 5) % 3) as usize;
        grid.cells[c].pair[h] = grid.cells[c].pair[h].wrapping_add(grid.rows[r][col] as u8);
        grid.cells[c].weight ^= k;
        grid.rows[r][col] = grid.rows[r][col]
            .wrapping_mul(3)
            .wrapping_add(grid.cells[c].pair[1 - h] as u16);
        grid.picks += 1;
        grid.last = grid.last.wrapping_mul(31).wrapping_add(grid.cells[c].weight as u64);
        if j & 3 == 3 {
            grid.picks = grid.picks.wrapping_add(bump(&mut grid.cells[c], k));
        }
        k = k.rotate_right(5) ^ j;
        j += 1;
    }

    let mut bytes = [0u8; 5];
    let mut wide = [x as u64, 3, 0x1_0000_0001, 9];
    let mut turns = 0u32;
    let mut seen = 0u64;
    while turns < 6 {
        let b = ((k >> turns) % 5) as usize;
        let w = ((k >> (turns + 3)) & 3) as usize;
        bytes[b] = bytes[b].wrapping_add(wide[w] as u8).wrapping_add(turns as u8);
        wide[w] = wide[w].rotate_left(bytes[b] as u32 & 31) ^ seen;
        seen = seen.wrapping_add(wide[(w + 1) & 3]);
        turns += 1;
    }

    let ring_part = ring.sum ^ (ring.slots[ring.head] as u32) << 8 ^ ring.len as u32;
    let grid_part = grid.picks ^ grid.last as u32 ^ (grid.last >> 32) as u32;
    let cell = &grid.cells[(x & 3) as usize];
    let cell_part = cell.weight ^ u16::from_le_bytes(cell.pair) as u32;
    let row = grid.rows[(x % 3) as usize];
    let row_part = row[0] as u32 ^ (row[1] as u32) << 5 ^ (row[2] as u32) << 11;
    let byte_part = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) ^ bytes[4] as u32;
    ring_part
        .wrapping_add(grid_part)
        .wrapping_add(cell_part.rotate_left(3))
        .wrapping_add(row_part)
        .wrapping_add(byte_part)
        ^ (seen as u32)
        ^ (seen >> 32) as u32
}
