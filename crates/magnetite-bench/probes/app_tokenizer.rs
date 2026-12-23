#[derive(Clone, Copy, PartialEq)]
enum Token {
    Number(u32),
    Ident(u8, u8),
    Op(u8),
    End,
}

struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    fn next(&mut self) -> Token {
        while self.pos < self.src.len() && self.src[self.pos] == b' ' {
            self.pos += 1;
        }
        let Some(&c) = self.src.get(self.pos) else {
            return Token::End;
        };
        let start = self.pos;
        if c.is_ascii_digit() {
            let mut value = 0u32;
            while let Some(d) = self.src.get(self.pos).filter(|d| d.is_ascii_digit()) {
                value = value.wrapping_mul(10).wrapping_add((d - b'0') as u32);
                self.pos += 1;
            }
            Token::Number(value)
        } else if c.is_ascii_alphabetic() || c == b'_' {
            while self.pos < self.src.len()
                && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
            {
                self.pos += 1;
            }
            Token::Ident(c, (self.pos - start) as u8)
        } else {
            self.pos += 1;
            Token::Op(c)
        }
    }
}

pub fn probe(x: u32) -> u32 {
    let sources: [&str; 4] = [
        "let total = 12 + count_3 * 400;",
        "x1=x0<<7 ^ 99999 ; _tmp",
        "   ",
        "fn f(a, b) { a % 10 + b / 3 }",
    ];
    let mut lexer = Lexer { src: sources[(x % 4) as usize].as_bytes(), pos: (x >> 2) as usize % 5 };
    let mut hash = x;
    let mut count = 0u32;
    loop {
        let token = lexer.next();
        hash = hash.rotate_left(5)
            ^ match token {
                Token::Number(n) => n,
                Token::Ident(first, len) => (first as u32) << 8 | len as u32,
                Token::Op(c) => 0x1_0000 | c as u32,
                Token::End => break,
            };
        count += 1;
    }
    hash ^ count << 24
}
