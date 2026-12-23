trait Rule {
    fn apply(&self, v: u32) -> u32;
    fn weight(&self) -> u8;
}

struct AddConst(u32);
struct Mask {
    keep: u32,
    flip: u32,
}
struct Rot;

impl Rule for AddConst {
    fn apply(&self, v: u32) -> u32 {
        v.wrapping_add(self.0)
    }
    fn weight(&self) -> u8 {
        1
    }
}

impl Rule for Mask {
    fn apply(&self, v: u32) -> u32 {
        (v & self.keep) ^ self.flip
    }
    fn weight(&self) -> u8 {
        (self.keep & 7) as u8
    }
}

impl Rule for Rot {
    fn apply(&self, v: u32) -> u32 {
        v.rotate_left(13)
    }
    fn weight(&self) -> u8 {
        200
    }
}

static RULES: [&(dyn Rule + Sync); 4] = [
    &AddConst(0x1111),
    &Mask { keep: 0x0fff_fff5, flip: 0x8000_0000 },
    &Rot,
    &AddConst(7),
];

struct Entry {
    rule: &'static (dyn Rule + Sync),
    times: u8,
}

static PLAN: [Entry; 3] = [
    Entry { rule: &Rot, times: 2 },
    Entry { rule: &Mask { keep: !0xff, flip: 0x3c }, times: 1 },
    Entry { rule: &AddConst(0xfeed), times: 3 },
];

pub fn probe(x: u32) -> u32 {
    let mut v = x;
    let mut weight = 0u32;
    let mut i = 0;
    while i < 6 {
        let rule = RULES[((x >> (2 * i)) & 3) as usize];
        v = rule.apply(v);
        weight += u32::from(rule.weight());
        i += 1;
    }
    for entry in &PLAN {
        let mut n = 0;
        while n < entry.times {
            v = entry.rule.apply(v ^ u32::from(n));
            n += 1;
        }
        let plain: &dyn Rule = entry.rule;
        weight = weight.wrapping_mul(3) + u32::from(plain.weight());
    }
    v ^ weight
}
