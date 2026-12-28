//! Multiplication and division by a known value without a multiplier or a divider:
//! `MiniIR v2` has neither, and the loops of `arith_helpers` run a step per bit.
//!
//! A product by a known factor is a short chain of shifts, additions and subtractions.
//!
//! A quotient by a known divisor is the product with its reciprocal, which 32 bits hold
//! exactly only for a narrow dividend. For a wide one the product is added up from copies
//! of the dividend shifted right, each of which drops a fraction: the sum is an estimate
//! that is never above the quotient and below it by a bounded count, and what the estimate
//! leaves of the dividend is narrow enough to divide exactly.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

/// One step from `t`, a multiple of `x`, to the next. It starts at `x` itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MulStep {
    /// `t << k`.
    Shl(u32),
    /// `t + x`.
    AddX,
    /// `t - x`.
    SubX,
    /// `t + (t << k)`.
    AddShl(u32),
    /// `(t << k) - t`.
    ShlSub(u32),
    /// `x - t`.
    XSub,
    /// `0 - t`.
    Neg,
}

/// What the steps of a chain cost and which of them it may take.
#[derive(Clone, Copy)]
struct Rules {
    shl: u32,
    add_x: u32,
    subtract: bool,
}

/// A product: every step is a shift, an addition or a subtraction, or two of them.
const PRODUCT: Rules = Rules {
    shl: 1,
    add_x: 1,
    subtract: true,
};

/// An estimate added up from copies shifted right: a shift of the whole sum is only a
/// change of scale, a copy of `x` is shifted before it is added, and a subtraction would
/// let the sum pass what it estimates.
const ESTIMATE: Rules = Rules {
    shl: 0,
    add_x: 2,
    subtract: false,
};

impl Rules {
    fn cost(self, step: MulStep) -> u32 {
        match step {
            MulStep::Shl(_) => self.shl,
            MulStep::AddX | MulStep::SubX => self.add_x,
            MulStep::XSub | MulStep::Neg => 1,
            MulStep::AddShl(_) | MulStep::ShlSub(_) => 2,
        }
    }
}

/// A search for the cheapest chain to a factor.
struct Search {
    rules: Rules,
    /// For a factor, the cost of the cheapest chain found to it, with the last step of
    /// that chain and the factor the step starts from.
    found: HashMap<u128, (u32, Option<(MulStep, u128)>)>,
    /// Factors that may still be split into a product. Every split starts a search of
    /// its own, and a wide factor has more of them than are worth trying.
    splits_left: u32,
}

/// Factors that one search splits into a product.
const MAX_SPLITS: u32 = 2048;

impl Search {
    fn cheapest(&mut self, factor: u128) -> u32 {
        if factor == 1 {
            return 0;
        }
        if let Some(&(cost, _)) = self.found.get(&factor) {
            return cost;
        }
        let mut best: (u32, Option<(MulStep, u128)>) = (u32::MAX, None);
        let mut consider = |search: &mut Search, step: MulStep, rest: u128| {
            let cost = search
                .cheapest(rest)
                .saturating_add(search.rules.cost(step));
            if cost < best.0 {
                best = (cost, Some((step, rest)));
            }
        };
        if factor % 2 == 0 {
            let zeros = factor.trailing_zeros();
            consider(self, MulStep::Shl(zeros), factor >> zeros);
        } else {
            // Either neighbour is even, and at most half of it is left after its shift.
            consider(self, MulStep::AddX, factor - 1);
            if self.rules.subtract {
                consider(self, MulStep::SubX, factor + 1);
            }
            let split = self.splits_left > 0;
            self.splits_left = self.splits_left.saturating_sub(1);
            for k in (1..64).take_while(|k| split && (1u128 << k) - 1 <= factor) {
                let (above, below) = ((1u128 << k) + 1, (1u128 << k) - 1);
                if above <= factor && factor % above == 0 {
                    consider(self, MulStep::AddShl(k), factor / above);
                }
                if self.rules.subtract && k > 1 && factor % below == 0 {
                    consider(self, MulStep::ShlSub(k), factor / below);
                }
            }
        }
        self.found.insert(factor, best);
        best.0
    }
}

fn chain(factor: u64, rules: Rules) -> Vec<MulStep> {
    assert_ne!(factor, 0);
    let mut search = Search {
        rules,
        found: HashMap::new(),
        splits_left: MAX_SPLITS,
    };
    search.cheapest(u128::from(factor));
    let mut steps = Vec::new();
    let mut at = u128::from(factor);
    while let Some(&(_, Some((step, rest)))) = search.found.get(&at) {
        steps.push(step);
        at = rest;
    }
    steps.reverse();
    steps
}

/// What a search found for each key, as the same factors and divisors come up again and
/// again.
type Found<K, V> = LazyLock<Mutex<HashMap<K, V>>>;

fn remembered<K, V>(found: &Found<K, V>, key: K, search: impl FnOnce() -> V) -> V
where
    K: std::hash::Hash + Eq,
    V: Clone,
{
    if let Some(value) = found.lock().unwrap().get(&key) {
        return value.clone();
    }
    let value = search();
    found.lock().unwrap().insert(key, value.clone());
    value
}

/// The chain of one copy of `x` per signed binary digit of `factor`, highest first. A run
/// of ones is the digit above it less the digit at its foot, and a digit past the width
/// is a multiple of `2^bits`.
fn digit_chain(factor: u64, bits: u32) -> Vec<MulStep> {
    let mut digits = Vec::new();
    let mut rest = u128::from(factor);
    for at in 0..bits {
        if rest & 1 == 1 {
            let negative = rest & 3 == 3;
            digits.push((at, negative));
            rest = if negative { rest + 1 } else { rest - 1 };
        }
        rest >>= 1;
    }
    let (mut above, mut negated) = digits.pop().expect("a factor other than zero");
    let mut steps = Vec::new();
    // While only negative digits have come, the sum is held with its sign turned.
    for (at, negative) in digits.into_iter().rev() {
        steps.push(MulStep::Shl(above - at));
        steps.push(match (negated, negative) {
            (false, false) | (true, true) => MulStep::AddX,
            (false, true) => MulStep::SubX,
            (true, false) => MulStep::XSub,
        });
        negated &= negative;
        above = at;
    }
    if above > 0 {
        steps.push(MulStep::Shl(above));
    }
    if negated {
        steps.push(MulStep::Neg);
    }
    steps
}

/// Steps that turn `x` into `x * factor` modulo `2^bits`, for a `factor` below `2^bits`
/// other than zero.
pub fn mul_chain(factor: u64, bits: u32) -> Vec<MulStep> {
    static FOUND: Found<(u64, u32), Vec<MulStep>> = LazyLock::new(Default::default);
    remembered(&FOUND, (factor, bits), || search_mul_chain(factor, bits))
}

fn search_mul_chain(factor: u64, bits: u32) -> Vec<MulStep> {
    let direct = chain(factor, PRODUCT);
    // A factor near the top of the width is a small negative one: `-m` times `x` is zero
    // less `m` times `x`, or `x` less `m + 1` times `x`.
    let magnitude = factor.wrapping_neg() & (u64::MAX >> (64 - bits));
    let then = |factor: Option<u64>, last: MulStep| {
        let mut steps = chain(factor?, PRODUCT);
        steps.push(last);
        Some(steps)
    };
    let negated = then(Some(magnitude), MulStep::Neg);
    let one_less = then(magnitude.checked_add(1), MulStep::XSub);
    let digits = Some(digit_chain(factor, bits));
    let all = [Some(direct), negated, one_less, digits]
        .into_iter()
        .flatten();
    all.min_by_key(|steps| mul_cost(steps))
        .expect("the direct chain")
}

/// Shifts, additions and subtractions that `steps` take as a product.
pub fn mul_cost(steps: &[MulStep]) -> u32 {
    steps.iter().map(|step| PRODUCT.cost(*step)).sum()
}

/// One instruction of a `Program` on 32-bit values. An operand is the value of an earlier
/// instruction, counted from 1, or the argument, value 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Const(u32),
    /// By a distance below 32.
    Shl(usize, u32),
    /// By a distance below 32, filling with zeros.
    Shr(usize, u32),
    Add(usize, usize),
    Sub(usize, usize),
    And(usize, usize),
    /// One where the first is not below the second, else zero.
    GeU(usize, usize),
}

/// Straight-line 32-bit arithmetic on one argument.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Program {
    pub ops: Vec<Op>,
    /// The value that is its result.
    pub result: usize,
}

/// The argument of a `Program`.
const ARG: usize = 0;

/// Correction rounds past which a program that cannot divide its rest exactly is given up.
const MAX_ROUNDS: u64 = 3;

impl Program {
    fn push(&mut self, op: Op) -> usize {
        self.ops.push(op);
        self.ops.len()
    }

    fn shr(&mut self, value: usize, by: u32) -> usize {
        match by {
            0 => value,
            32.. => self.push(Op::Const(0)),
            _ => self.push(Op::Shr(value, by)),
        }
    }

    fn shl(&mut self, value: usize, by: u32) -> usize {
        match by {
            0 => value,
            32.. => self.push(Op::Const(0)),
            _ => self.push(Op::Shl(value, by)),
        }
    }

    /// `value * factor` modulo `2^32`.
    fn mul(&mut self, value: usize, factor: u32) -> usize {
        if factor == 0 {
            return self.push(Op::Const(0));
        }
        let mut t = value;
        for step in mul_chain(u64::from(factor), 32) {
            t = match step {
                MulStep::Shl(k) => self.shl(t, k),
                MulStep::AddX => self.push(Op::Add(t, value)),
                MulStep::SubX => self.push(Op::Sub(t, value)),
                MulStep::AddShl(k) => {
                    let shifted = self.shl(t, k);
                    self.push(Op::Add(t, shifted))
                }
                MulStep::ShlSub(k) => {
                    let shifted = self.shl(t, k);
                    self.push(Op::Sub(shifted, t))
                }
                MulStep::XSub => self.push(Op::Sub(value, t)),
                MulStep::Neg => {
                    let zero = self.push(Op::Const(0));
                    self.push(Op::Sub(zero, t))
                }
            };
        }
        t
    }

    /// `value / divisor`, for a `value` of at most `most`, as the high part of one
    /// product that 32 bits hold, where there is such a product.
    fn exact(&mut self, value: usize, most: u64, divisor: u64) -> Option<usize> {
        if most < divisor {
            return Some(self.push(Op::Const(0)));
        }
        // Without the factors of two of the divisor, both the dividend and the
        // reciprocal are shorter.
        let zeros = divisor.trailing_zeros();
        let whole = Exact::of(most, divisor);
        let halved = Exact::of(most >> zeros, divisor >> zeros).filter(|_| zeros > 0);
        let cost = |exact: &Exact| mul_cost(&mul_chain(exact.multiplier, 32)) + exact.shift.min(1);
        let (pre_shift, exact) = match (whole, halved) {
            (Some(whole), Some(halved)) if cost(&whole) <= cost(&halved) + 1 => (0, whole),
            (_, Some(halved)) => (zeros, halved),
            (Some(whole), None) => (0, whole),
            (None, None) => return None,
        };
        let narrowed = self.shr(value, pre_shift);
        let product = self.mul(narrowed, exact.multiplier as u32);
        Some(self.shr(product, exact.shift))
    }

    /// An estimate of `value / odd` from the first `precision` bits of the reciprocal,
    /// for a `value` of at most `most`, and how far below the quotient it can be. It is
    /// never above.
    fn estimate(
        &mut self,
        value: usize,
        most: u64,
        odd: u64,
        precision: u32,
    ) -> Option<(usize, u64)> {
        let (most, odd) = (u128::from(most), u128::from(odd));
        let multiplier = (1u128 << precision) / odd;
        if multiplier == 0 || multiplier >> 32 != 0 {
            return None;
        }
        let steps = chain(multiplier as u64, ESTIMATE);
        let shifts = steps.iter().map(|step| match step {
            MulStep::Shl(k) | MulStep::AddShl(k) => *k,
            _ => 0,
        });
        let shifts: u32 = shifts.sum();
        // The sum grows to `value * multiplier / 2^scale`, which must stay below `2^32`.
        let scale = (shifts..).find(|scale| (most * multiplier) >> scale >> 32 == 0)?;
        let last_shift = precision.checked_sub(scale).filter(|shift| *shift < 32)?;
        // The sum is `value * (the part of the multiplier added so far) / 2^at`, less
        // what the shifts dropped, which is at most `short`.
        let mut at = scale - shifts;
        let mut sum = self.shr(value, at);
        let mut short = dropped(at);
        for step in steps {
            match step {
                MulStep::Shl(k) => at += k,
                MulStep::AddShl(k) => {
                    let part = self.shr(sum, k);
                    sum = self.push(Op::Add(sum, part));
                    short += (short >> k) + 1 + dropped(k);
                    at += k;
                }
                MulStep::AddX if at < 32 => {
                    let part = self.shr(value, at);
                    sum = self.push(Op::Add(sum, part));
                    short += dropped(at);
                }
                // A copy below one.
                MulStep::AddX => short += ONE,
                _ => unreachable!("an estimate only adds"),
            }
        }
        assert_eq!(at, scale);
        let estimate = self.shr(sum, last_shift);
        // The multiplier is short of the reciprocal as well, by `rest / (odd * 2^precision)`.
        let rest = (1u128 << precision) % odd;
        let reciprocal_short = ((most * rest) << FRACTION).div_ceil(odd << precision);
        let below = reciprocal_short + (short >> last_shift) + 1 + dropped(last_shift);
        // The quotient is a whole number.
        Some((estimate, (below / ONE) as u64))
    }

    /// At most `slack` times, moves a `divisor` from the `rest` to the `quotient` while
    /// the `rest` holds one.
    fn rounds(&mut self, quotient: usize, rest: usize, slack: u64, divisor: u32, remainder: bool) {
        let by = self.push(Op::Const(divisor));
        let (mut quotient, mut rest) = (quotient, rest);
        for round in 0..slack {
            let holds = self.push(Op::GeU(rest, by));
            if !remainder {
                quotient = self.push(Op::Add(quotient, holds));
            }
            if remainder || round + 1 < slack {
                let zero = self.push(Op::Const(0));
                let mask = self.push(Op::Sub(zero, holds));
                let taken = self.push(Op::And(by, mask));
                rest = self.push(Op::Sub(rest, taken));
            }
        }
        self.result = if remainder { rest } else { quotient };
    }

    /// From an `estimate` that is at most `slack` below the quotient of the argument,
    /// which is at most `most`, to the quotient or the remainder.
    fn correct(
        mut self,
        estimate: usize,
        slack: u64,
        divisor: u32,
        most: u64,
        remainder: bool,
    ) -> Option<Program> {
        if slack == 0 && !remainder {
            self.result = estimate;
            return Some(self);
        }
        let covered = self.mul(estimate, divisor);
        let rest = self.push(Op::Sub(ARG, covered));
        if slack == 0 {
            self.result = rest;
            return Some(self);
        }
        let stepped = (slack <= MAX_ROUNDS).then(|| {
            let mut stepped = self.clone();
            stepped.rounds(estimate, rest, slack, divisor, remainder);
            stepped
        });
        // The rest is below `slack + 1` divisors.
        let rest_most = most.min((slack + 1) * u64::from(divisor) - 1);
        let mut divided = self;
        let Some(more) = divided.exact(rest, rest_most, u64::from(divisor)) else {
            return stepped;
        };
        divided.result = if remainder {
            let covered = divided.mul(more, divisor);
            divided.push(Op::Sub(rest, covered))
        } else {
            divided.push(Op::Add(estimate, more))
        };
        match stepped {
            Some(stepped) if stepped.ops.len() <= divided.ops.len() => Some(stepped),
            _ => Some(divided),
        }
    }

    /// The result for argument `x`.
    #[cfg(test)]
    fn eval(&self, x: u32) -> u32 {
        let mut values = [x; 64];
        for (at, op) in self.ops.iter().enumerate() {
            let v = |i: usize| values[i];
            values[at + 1] = match *op {
                Op::Const(c) => c,
                Op::Shl(a, k) => v(a).checked_shl(k).expect("a shift within the width"),
                Op::Shr(a, k) => v(a).checked_shr(k).expect("a shift within the width"),
                Op::Add(a, b) => v(a).wrapping_add(v(b)),
                Op::Sub(a, b) => v(a).wrapping_sub(v(b)),
                Op::And(a, b) => v(a) & v(b),
                Op::GeU(a, b) => u32::from(v(a) >= v(b)),
            };
        }
        values[self.result]
    }
}

/// `(x * multiplier) >> shift` is `x / divisor` for every `x` up to a bound, and the
/// product is below `2^32`.
struct Exact {
    multiplier: u64,
    shift: u32,
}

impl Exact {
    /// For dividends up to a `most` that is not below the `divisor`.
    fn of(most: u64, divisor: u64) -> Option<Exact> {
        let (most, divisor) = (u128::from(most), u128::from(divisor));
        for shift in 0..32 {
            let scale = 1u128 << shift;
            let multiplier = scale.div_ceil(divisor);
            if (multiplier * most) >> 32 != 0 {
                // A closer reciprocal is a larger one.
                return None;
            }
            // The multiplier exceeds the reciprocal by `excess / (divisor * scale)`, which
            // must not carry the product of any dividend past the next multiple.
            let excess = multiplier * divisor - scale;
            if excess * most < scale {
                let multiplier = multiplier as u64;
                return Some(Exact { multiplier, shift });
            }
        }
        None
    }
}

/// Fraction bits of the bounds on what the shifts of an estimate drop, which round up.
const FRACTION: u32 = 40;

const ONE: u128 = 1 << FRACTION;

/// `1 - 2^-k`, the most that a shift right by `k` drops.
fn dropped(k: u32) -> u128 {
    ONE - (ONE >> k.min(FRACTION))
}

/// `x / divisor` or `x % divisor` for every `x` below `2^bits`, with `bits` of at most 32
/// and a `divisor` other than zero.
pub fn div_program(divisor: u32, bits: u32, remainder: bool) -> Option<Program> {
    static FOUND: Found<(u32, u32, bool), Option<Program>> = LazyLock::new(Default::default);
    let key = (divisor, bits, remainder);
    remembered(&FOUND, key, || search_div_program(divisor, bits, remainder))
}

fn search_div_program(divisor: u32, bits: u32, remainder: bool) -> Option<Program> {
    assert!(divisor != 0 && (1..=32).contains(&bits));
    let most = (1u64 << bits) - 1;
    if most < u64::from(divisor) {
        let mut program = Program::default();
        if !remainder {
            program.result = program.push(Op::Const(0));
        }
        return Some(program);
    }
    let mut best: Option<Program> = None;
    let mut offer = |program: Option<Program>| {
        if let Some(program) = program {
            if best
                .as_ref()
                .is_none_or(|b| program.ops.len() < b.ops.len())
            {
                best = Some(program);
            }
        }
    };
    let mut whole = Program::default();
    if let Some(quotient) = whole.exact(ARG, most, u64::from(divisor)) {
        offer(whole.correct(quotient, 0, divisor, most, remainder));
    }
    if most / u64::from(divisor) <= MAX_ROUNDS {
        // So few divisors fit that counting them needs no estimate.
        let mut counted = Program::default();
        let zero = counted.push(Op::Const(0));
        counted.rounds(zero, ARG, most / u64::from(divisor), divisor, remainder);
        offer(Some(counted));
    }
    let zeros = divisor.trailing_zeros();
    let odd = u64::from(divisor >> zeros);
    if odd > 1 {
        for precision in 1..64 {
            let mut program = Program::default();
            let value = program.shr(ARG, zeros);
            let estimate = program.estimate(value, most >> zeros, odd, precision);
            if let Some((estimate, slack)) = estimate {
                offer(program.correct(estimate, slack, divisor, most, remainder));
            }
        }
    }
    best
}

/// The least and the greatest value of a `bits`-wide type whose product with `factor`
/// fits the type, each as the bits of the type.
pub fn fitting_factors(bits: u32, signed: bool, factor: u64) -> (u64, u64) {
    let mask = u64::MAX >> (64 - bits);
    let (min, max, factor) = match signed {
        true => {
            let factor = (factor << (64 - bits)) as i64 >> (64 - bits);
            let max = (1i128 << (bits - 1)) - 1;
            (-max - 1, max, i128::from(factor))
        }
        false => (0, i128::from(mask), i128::from(factor & mask)),
    };
    let floor = |x: i128, by: i128| x / by - i128::from(x % by != 0 && (x < 0) != (by < 0));
    let ceil = |x: i128, by: i128| x / by + i128::from(x % by != 0 && (x < 0) == (by < 0));
    let (least, most) = match factor.signum() {
        0 => (min, max),
        1 => (ceil(min, factor), floor(max, factor)),
        // A negative factor turns the range around.
        _ => (ceil(max, factor), floor(min, factor)),
    };
    let within = |x: i128| x.clamp(min, max) as u64 & mask;
    (within(least), within(most))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed sequence of well-mixed 64-bit values.
    fn mixed(seed: u64) -> impl Iterator<Item = u64> {
        let mut state = seed;
        std::iter::repeat_with(move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
    }

    /// What `steps` make of `x`, modulo `2^64`.
    fn product(steps: &[MulStep], x: u64) -> u64 {
        let shl = |t: u64, k: u32| t.checked_shl(k).unwrap_or(0);
        steps.iter().fold(x, |t, step| match *step {
            MulStep::Shl(k) => shl(t, k),
            MulStep::AddX => t.wrapping_add(x),
            MulStep::SubX => t.wrapping_sub(x),
            MulStep::AddShl(k) => t.wrapping_add(shl(t, k)),
            MulStep::ShlSub(k) => shl(t, k).wrapping_sub(t),
            MulStep::XSub => x.wrapping_sub(t),
            MulStep::Neg => t.wrapping_neg(),
        })
    }

    #[test]
    fn chains_multiply_by_their_factor() {
        let edges = [
            1,
            2,
            3,
            5,
            7,
            10,
            255,
            0x0100_0193,
            1_664_525,
            0x9E37_79B9,
            u64::MAX,
        ];
        let negative = (1..40).map(|m: u64| m.wrapping_neg());
        let small = 1..=512u64;
        let wide = mixed(1).take(200);
        let narrow = mixed(2).take(500).map(|f| f >> 32);
        let all = edges
            .into_iter()
            .chain(negative)
            .chain(small)
            .chain(wide)
            .chain(narrow);
        for factor in all {
            // Every chain with the factor it is for and the width it is right at.
            let mut chains = Vec::new();
            for rules in [PRODUCT, ESTIMATE] {
                chains.push((chain(factor.max(1), rules), factor.max(1), u64::MAX));
            }
            for bits in [8, 16, 32, 64] {
                let mask = u64::MAX >> (64 - bits);
                let factor = (factor & mask).max(1);
                chains.push((mul_chain(factor, bits), factor, mask));
                chains.push((digit_chain(factor, bits), factor, mask));
            }
            let xs = [1, 3, 0xFFFF_FFFF, 0x8000_0000_0000_0001];
            for x in xs.into_iter().chain(mixed(factor).take(4)) {
                for (steps, factor, mask) in &chains {
                    let expected = x.wrapping_mul(*factor) & mask;
                    assert_eq!(
                        product(steps, x) & mask,
                        expected,
                        "{x} * {factor}: {steps:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn chains_are_no_longer_than_one_copy_per_signed_digit() {
        let narrow = mixed(3).take(2000).map(|f| (f >> 32, 32));
        let negative = (1..600u64).map(|m| (m.wrapping_neg(), 64));
        for (factor, bits) in narrow.chain((1..=2048).map(|f| (f, 32))).chain(negative) {
            let factor = factor.max(1);
            // A shift and an addition for each digit, but that the lowest digit may have
            // no shift and the first copy has no addition.
            let (mut copies, mut shifts, mut rest) = (0u32, 0u32, u128::from(factor));
            for digit in 0..bits {
                if rest & 1 == 1 {
                    copies += 1;
                    shifts += u32::from(digit > 0);
                    rest = if rest & 3 == 3 { rest + 1 } else { rest - 1 };
                }
                rest >>= 1;
            }
            // And one more to turn the sign of a sum of negative digits alone.
            let cost = mul_cost(&mul_chain(factor, bits));
            assert!(cost <= copies + shifts, "{factor:#x}: {cost}");
            let direct = mul_cost(&chain(factor, PRODUCT));
            assert!(cost <= direct, "{factor:#x}: {cost} above {direct}");
        }
        // `x - (x << 2)` and `x - (x << 3)`, not a 64-bit chain.
        assert_eq!(mul_cost(&mul_chain(3u64.wrapping_neg(), 64)), 2);
        assert_eq!(mul_cost(&mul_chain(7u64.wrapping_neg(), 64)), 2);
        assert_eq!(mul_cost(&mul_chain(0xFFFF_FFFF, 32)), 1);
    }

    #[test]
    fn repeating_factors_take_a_step_per_doubling() {
        // The reciprocals of 3 and 5 and the factor of a byte spread over a word.
        assert!(mul_cost(&mul_chain(0xAAAA_AAAB, 32)) <= 10);
        assert!(mul_cost(&mul_chain(0xCCCC_CCCD, 32)) <= 12);
        assert_eq!(mul_cost(&mul_chain(0x0101_0101, 32)), 4);
    }

    fn programs(divisor: u32, bits: u32) -> [Program; 2] {
        [false, true].map(|remainder| {
            div_program(divisor, bits, remainder)
                .unwrap_or_else(|| panic!("no program for {divisor} at {bits} bits"))
        })
    }

    fn check(programs: &[Program; 2], divisor: u32, x: u32) {
        assert_eq!(programs[0].eval(x), x / divisor, "{x} / {divisor}");
        assert_eq!(programs[1].eval(x), x % divisor, "{x} % {divisor}");
    }

    #[test]
    fn narrow_quotients_are_exact_for_every_dividend() {
        for divisor in 1..=255 {
            let programs = programs(divisor, 8);
            (0..=255).for_each(|x| check(&programs, divisor, x));
        }
        let fixed = [
            1, 2, 3, 5, 6, 7, 10, 100, 641, 1000, 4096, 12_345, 32_769, 65_535,
        ];
        let random = mixed(6).take(60).map(|d| (d >> 48) as u32 | 1);
        for divisor in fixed.into_iter().chain(random) {
            let programs = programs(divisor, 16);
            (0..=65_535).for_each(|x| check(&programs, divisor, x));
        }
    }

    /// Dividends at which an estimate or a reciprocal that is off fails first.
    fn telling(divisor: u32, count: usize) -> impl Iterator<Item = u32> {
        let edges = [0, 1, divisor - 1, divisor, divisor.wrapping_add(1)];
        let top = (0..40).map(|below| u32::MAX - below);
        let last = u32::MAX / divisor * divisor;
        let around_last = [last.wrapping_sub(1), last, last.wrapping_add(divisor - 1)];
        let multiples = mixed(u64::from(divisor)).take(count).flat_map(move |r| {
            let multiple = (r as u32 / divisor).wrapping_mul(divisor);
            let before = multiple.wrapping_sub(1);
            [before, multiple, multiple.wrapping_add(1), (r >> 32) as u32]
        });
        edges
            .into_iter()
            .chain(top)
            .chain(around_last)
            .chain(multiples)
    }

    #[test]
    fn wide_quotients_are_exact_around_the_multiples_of_the_divisor() {
        let fixed = [
            3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 25, 60, 100, 125, 641, 1000, 3600,
        ];
        let large = [
            65_535,
            65_537,
            1_000_000_007,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
        ];
        let top = [0xFFFF_FFFB, 0xFFFF_FFFE, 0xFFFF_FFFF];
        let random = mixed(4).take(1500).map(|d| (d >> (32 + d % 31)) as u32);
        let all = fixed
            .into_iter()
            .chain(large)
            .chain(top)
            .chain(random)
            .chain(1..1500);
        for divisor in all.filter(|d| *d != 0) {
            let programs = programs(divisor, 32);
            telling(divisor, 60).for_each(|x| check(&programs, divisor, x));
        }
    }

    #[test]
    fn common_divisors_take_few_instructions() {
        let longest = |divisor, bits| programs(divisor, bits).map(|p| p.ops.len())[1];
        assert!(longest(10, 32) <= 20);
        assert!(longest(3, 32) <= 21);
        assert!(longest(1000, 32) <= 32);
        assert!(longest(10, 8) <= 11);
        assert!(longest(7, 16) <= 16);
        // A power of two is one shift, and a divisor above every dividend is no division.
        assert_eq!(programs(16, 32)[0].ops, [Op::Shr(ARG, 4)]);
        assert_eq!(programs(1000, 8)[0].ops, [Op::Const(0)]);
        assert_eq!(programs(1000, 8)[1], Program::default());
    }

    #[test]
    fn products_fit_exactly_between_the_fitting_factors() {
        for factor in 0..=255u64 {
            for x in 0..=255u64 {
                let (least, most) = fitting_factors(8, false, factor);
                let fits = (x as u8).checked_mul(factor as u8).is_some();
                assert_eq!(fits, least <= x && x <= most, "{x} * {factor}");
                let (least, most) = fitting_factors(8, true, factor);
                let fits = (x as i8).checked_mul(factor as i8).is_some();
                let within = least as i8 <= x as i8 && x as i8 <= most as i8;
                assert_eq!(fits, within, "{} * {}", x as i8, factor as i8);
            }
        }
        let wide = [
            0,
            1,
            2,
            3,
            10,
            1 << 20,
            i64::MAX as u64,
            1 << 63,
            u64::MAX,
            u64::MAX - 9,
        ];
        for factor in wide
            .into_iter()
            .chain(mixed(7).take(300).map(|f| f >> (f % 64)))
        {
            let (least, most) = fitting_factors(64, false, factor);
            let (signed_least, signed_most) = fitting_factors(64, true, factor);
            let around = [least, most, signed_least, signed_most];
            let xs = around
                .into_iter()
                .flat_map(|x| [x.wrapping_sub(1), x, x.wrapping_add(1)]);
            for x in xs.chain([0, 1, u64::MAX, 1 << 63, i64::MAX as u64]) {
                let fits = x.checked_mul(factor).is_some();
                assert_eq!(fits, least <= x && x <= most, "{x} * {factor}");
                let (x, factor) = (x as i64, factor as i64);
                let fits = x.checked_mul(factor).is_some();
                let within = signed_least as i64 <= x && x <= signed_most as i64;
                assert_eq!(fits, within, "{x} * {factor}");
            }
        }
    }

    /// Every 32-bit dividend, for a few divisors: minutes, so not part of the usual run.
    #[test]
    #[ignore]
    fn wide_quotients_are_exact_for_every_dividend() {
        std::thread::scope(|scope| {
            for divisor in [3, 7, 10, 641, 1000, 0xFFFF_FFFF] {
                scope.spawn(move || {
                    let programs = programs(divisor, 32);
                    (0..=u32::MAX).for_each(|x| check(&programs, divisor, x));
                });
            }
        });
    }
}
