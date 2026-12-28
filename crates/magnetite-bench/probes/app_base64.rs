const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode(input: &[u8], out: &mut [u8]) -> usize {
    let mut n = 0;
    for chunk in input.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let word = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out[n] = ALPHABET[(word >> 18) as usize & 63];
        out[n + 1] = ALPHABET[(word >> 12) as usize & 63];
        out[n + 2] = if chunk.len() > 1 { ALPHABET[(word >> 6) as usize & 63] } else { b'=' };
        out[n + 3] = if chunk.len() > 2 { ALPHABET[word as usize & 63] } else { b'=' };
        n += 4;
    }
    n
}

fn decode_char(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a') as u32 + 26),
        b'0'..=b'9' => Some((c - b'0') as u32 + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

pub fn probe(x: u32) -> u32 {
    let bytes = x.to_le_bytes();
    let input = [bytes[0], bytes[1], bytes[2], bytes[3], bytes[0] ^ bytes[3], 0x5A, bytes[1]];
    let len = 1 + (x % 7) as usize;
    let mut out = [0u8; 12];
    let n = encode(&input[..len], &mut out);
    let mut acc = n as u32;
    for &c in &out[..n] {
        acc = acc.rotate_left(6) ^ decode_char(c).unwrap_or(64);
    }
    acc
}
