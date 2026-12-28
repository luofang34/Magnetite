use core::cell::Cell;

const PRIMES: [u16; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
const PAIRS: [(u8, u32); 3] = [(1, 100), (2, 2000), (3, 30000)];
const COUNTER: [Cell<u32>; 2] = [Cell::new(5), Cell::new(9)];

struct Config {
    scale: [u32; 3],
    bias: u16,
}

const DEFAULT: Config = Config { scale: [3, 5, 9], bias: 77 };

#[inline(never)]
fn weigh(table: &[u16; 12], config: &Config, x: u32) -> u32 {
    table[(x % 12) as usize] as u32 * config.scale[(x % 3) as usize] + config.bias as u32
}

#[inline(never)]
fn scramble(mut table: [u16; 12], x: u32) -> u32 {
    table[(x % 12) as usize] ^= x as u16;
    table.iter().fold(0, |acc, v| acc * 31 + *v as u32)
}

pub fn probe(x: u32) -> u32 {
    let mut sum = 0u32;
    for i in 0..12u32 {
        sum = sum.wrapping_mul(3).wrapping_add(PRIMES[(x.wrapping_add(i) % 12) as usize] as u32);
    }
    let mut mine = PRIMES;
    mine[(x % 12) as usize] = x as u16;
    let cells = COUNTER;
    cells[(x & 1) as usize].set(x);
    let fixed = PRIMES;
    let config = DEFAULT;
    let pair = PAIRS[(x % 3) as usize];
    sum ^ mine.iter().map(|v| *v as u32).sum::<u32>()
        ^ cells[0].get().wrapping_mul(7)
        ^ cells[1].get()
        ^ weigh(&fixed, &config, x)
        ^ scramble(fixed, x)
        ^ fixed[3] as u32
        ^ pair.1.wrapping_mul(pair.0 as u32)
}
