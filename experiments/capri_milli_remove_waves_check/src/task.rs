//! `(a / b + c) mod 97`: its 903,264 triples, which of them a run trained on, and logarithms modulo 97.

pub const MODULUS: usize = 97;
/// The nonzero residues.
pub const UNITS: usize = MODULUS - 1;
/// The pairs `(a, b)` with `b ≠ 0`.
pub const PAIRS: usize = MODULUS * UNITS;
/// The triples `(a, b, c)` with `b ≠ 0`; triple `i` is that of pair `i / 97` and `c = i mod 97`.
pub const TRIPLES: usize = PAIRS * MODULUS;
/// A number whose powers are all the nonzero residues modulo 97.
const ROOT: usize = 5;

/// The parts of the triples, by index.
pub const SEEN: usize = 0;
pub const HELD: usize = 1;
pub const HIDDEN: usize = 2;
pub const PARTS: [&str; 3] = ["seen", "held-out", "hidden"];

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// `mix64` of `capri_milli_v2.cu`.
pub fn mix(value: u64) -> u64 {
    let mut mixed = value.wrapping_add(GOLDEN);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

/// The operands of pair `pair`: `a = pair / 96`, `b = pair mod 96 + 1`.
pub fn operands(pair: usize) -> (usize, usize) {
    (pair / UNITS, pair % UNITS + 1)
}

/// Logarithms and powers to base 5 modulo 97, and the quotient of every pair.
pub struct Task {
    /// `logarithm[v]` with `5^logarithm[v] = v`; the entry of 0 is unused.
    pub logarithm: [usize; MODULUS],
    pub power: [usize; UNITS],
    pub quotient: Vec<usize>,
    /// The part of every triple.
    pub part: Vec<u8>,
}

impl Task {
    /// The halves that `seed` draws, with `hide_pairs` pairs `(a / b, c)` held out whole.
    pub fn new(seed: u64, hide_pairs: usize) -> Self {
        let (mut logarithm, mut power) = ([usize::MAX; MODULUS], [0; UNITS]);
        let mut value = 1;
        for (exponent, slot) in power.iter_mut().enumerate() {
            assert_eq!(logarithm[value], usize::MAX, "{ROOT} is no primitive root");
            (*slot, logarithm[value]) = (value, exponent);
            value = value * ROOT % MODULUS;
        }
        let quotient: Vec<usize> = (0..PAIRS)
            .map(|pair| {
                let (dividend, divisor) = operands(pair);
                if dividend == 0 { 0 } else { power[(logarithm[dividend] + UNITS - logarithm[divisor]) % UNITS] }
            })
            .collect();
        let part = parts(seed, hide_pairs, &quotient);
        Self { logarithm, power, quotient, part }
    }

    /// The quotient, the summand and the answer of a triple.
    pub fn answer(&self, triple: usize) -> (usize, usize, usize) {
        let (quotient, summand) = (self.quotient[triple / MODULUS], triple % MODULUS);
        (quotient, summand, (quotient + summand) % MODULUS)
    }
}

/// `shuffled_triples` and `hide_pairs` of `capri_milli_v3.cu`, as the part of every triple.
fn parts(seed: u64, hide_pairs: usize, quotient: &[usize]) -> Vec<u8> {
    let mut order: Vec<u32> = (0..TRIPLES as u32).collect();
    let mut state = seed ^ 0x6469_7669_6465_0001;
    for last in (1..TRIPLES).rev() {
        state = state.wrapping_add(1);
        order.swap(last, (mix(state) % (last as u64 + 1)) as usize);
    }
    let chosen = hidden_pairs(seed, hide_pairs);
    let hidden = |&&triple: &&u32| {
        let (pair, summand) = (triple as usize / MODULUS, triple as usize % MODULUS);
        chosen[quotient[pair] * MODULUS + summand]
    };
    let (seen, held) = order.split_at(TRIPLES / 2);
    let mut part = vec![HELD as u8; TRIPLES];
    seen.iter().for_each(|&triple| part[triple as usize] = SEEN as u8);
    // As many held-out triples of other pairs, from the end, take the places of the hidden ones that leave.
    let leaving = seen.iter().filter(hidden).count();
    held.iter()
        .rev()
        .filter(|triple| !hidden(triple))
        .take(leaving)
        .for_each(|&triple| part[triple as usize] = SEEN as u8);
    order.iter().filter(hidden).for_each(|&triple| part[triple as usize] = HIDDEN as u8);
    part
}

/// The first `count` of all pairs `(a / b, c)` in the order the seed draws, marked at `97 (a / b) + c`.
fn hidden_pairs(seed: u64, count: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..MODULUS * MODULUS).collect();
    let mut state = seed ^ 0x6869_6465_7061_6972;
    for last in (1..order.len()).rev() {
        let bound = last as u64 + 1;
        let threshold = bound.wrapping_neg() % bound;
        let value = loop {
            let value = mix(state);
            state = state.wrapping_add(GOLDEN);
            if value >= threshold {
                break value;
            }
        };
        order.swap(last, (value % bound) as usize);
    }
    let mut chosen = vec![false; order.len()];
    order[..count].iter().for_each(|&pair| chosen[pair] = true);
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotients_and_logarithms_are_right() {
        let task = Task::new(0, 0);
        for (pair, quotient) in task.quotient.iter().enumerate() {
            let (dividend, divisor) = operands(pair);
            assert_eq!(quotient * divisor % MODULUS, dividend);
        }
        for value in 1..MODULUS {
            assert_eq!(task.power[task.logarithm[value]], value);
        }
    }

    #[test]
    fn hiding_keeps_the_seen_half_and_hides_whole_pairs() {
        for (seed, hide_pairs) in [(0, 500), (4, 500), (1, 0)] {
            let task = Task::new(seed, hide_pairs);
            let count = |wanted: usize| task.part.iter().filter(|&&part| part as usize == wanted).count();
            assert_eq!((count(SEEN), count(HIDDEN)), (TRIPLES / 2, hide_pairs * UNITS));
            let mut found = vec![[0; 2]; MODULUS * MODULUS];
            for triple in 0..TRIPLES {
                let (quotient, summand, _) = task.answer(triple);
                found[quotient * MODULUS + summand][usize::from(task.part[triple] as usize == HIDDEN)] += 1;
            }
            assert!(found.iter().all(|counts| *counts == [0, UNITS] || *counts == [UNITS, 0]));
        }
    }
}
