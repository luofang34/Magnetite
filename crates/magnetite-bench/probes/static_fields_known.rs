// Fields of statics that cannot change, each at an address the compiler knows: nothing
// is left to load, and so nothing to keep in memory.
struct Config {
    scale: u32,
    bias: i16,
    shift: u8,
    on: bool,
    name: &'static str,
}

static CONFIG: Config = Config { scale: 37, bias: -1200, shift: 5, on: true, name: "magnetite" };
static PRIMES: [u16; 6] = [2, 3, 5, 7, 11, 13];
static SIGNED: [i8; 4] = [-1, -128, 127, 0];

pub fn probe(x: u32) -> u32 {
    let mut v = x.wrapping_mul(CONFIG.scale).wrapping_add(CONFIG.bias as i32 as u32);
    if CONFIG.on {
        v = v.rotate_left(CONFIG.shift as u32);
    }
    v ^= PRIMES[3] as u32 * 1000 + PRIMES[5] as u32;
    v = v.wrapping_add(SIGNED[1] as i32 as u32) ^ (SIGNED[0] as i32 as u32 >> 7);
    v ^ CONFIG.name.len() as u32 ^ (CONFIG.name.as_bytes()[2] as u32) << 8
}
