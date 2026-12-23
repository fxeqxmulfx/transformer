//! The triples of `(a / b + c) mod 97` and how a run divides them, as `shuffled_triples` and `hide_pairs` of
//! `capri_milli_v3.cu` do for its seed.

pub const MODULUS: usize = 97;
/// The denominators `1, …, 96`.
pub const DENOMINATORS: usize = MODULUS - 1;
/// The triples of one quotient.
pub const TRIPLES_OF_QUOTIENT: usize = DENOMINATORS * MODULUS;
pub const TRIPLES: usize = MODULUS * TRIPLES_OF_QUOTIENT;

/// `a / b = quotient`, so `a = quotient · b`; the answer is `quotient + summand`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Triple {
    pub quotient: u8,
    pub denominator: u8,
    pub summand: u8,
}

impl Triple {
    /// Its place in the order by quotient, denominator and summand.
    pub fn index(self) -> usize {
        usize::from(self.quotient) * TRIPLES_OF_QUOTIENT
            + (usize::from(self.denominator) - 1) * MODULUS
            + usize::from(self.summand)
    }

    fn pair(self) -> usize {
        usize::from(self.quotient) * MODULUS + usize::from(self.summand)
    }
}

/// What a run does with a triple.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    /// Trained on.
    Seen,
    /// Not trained on, though triples of the same pair `(a / b, c)` are.
    HeldOut,
    /// Of a pair `(a / b, c)` of which no triple is trained on.
    Hidden,
}

pub struct Split {
    /// The triples in the program's order: the seen ones, the held-out ones, the hidden ones.
    pub order: Vec<Triple>,
    pub seen: usize,
    pub hidden: usize,
    /// The part of each triple, by [`Triple::index`].
    pub parts: Vec<Part>,
}

/// `mix64` of `capri_milli_v2.cu`: splitmix64.
fn mix(value: u64) -> u64 {
    let mut state = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    state ^ (state >> 31)
}

fn shuffled_triples(seed: u64) -> Vec<Triple> {
    let mut triples = Vec::with_capacity(TRIPLES);
    for numerator in 0..MODULUS {
        for denominator in 1..MODULUS {
            let quotient = (0..MODULUS).find(|quotient| quotient * denominator % MODULUS == numerator);
            let quotient = quotient.expect("97 is prime") as u8;
            for summand in 0..MODULUS as u8 {
                triples.push(Triple { quotient, denominator: denominator as u8, summand });
            }
        }
    }
    let mut state = seed ^ 0x6469_7669_6465_0001;
    for last in (1..triples.len()).rev() {
        state = state.wrapping_add(1);
        triples.swap(last, (mix(state) % (last as u64 + 1)) as usize);
    }
    triples
}

/// The shuffle inside `hide_pairs`, which rejects draws below its threshold.
fn shuffle<Item>(items: &mut [Item], mut state: u64) {
    for last in (1..items.len()).rev() {
        let bound = last as u64 + 1;
        let threshold = bound.wrapping_neg() % bound;
        let value = loop {
            let value = mix(state);
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            if value >= threshold {
                break value;
            }
        };
        items.swap(last, (value % bound) as usize);
    }
}

/// Moves every triple of `pairs` pairs to the end and fills the seen half from the held-out one.
fn hide_pairs(triples: Vec<Triple>, seed: u64, pairs: usize) -> (Vec<Triple>, usize) {
    if pairs == 0 {
        return (triples, 0);
    }
    let mut order: Vec<usize> = (0..MODULUS * MODULUS).collect();
    shuffle(&mut order, seed ^ 0x6869_6465_7061_6972);
    let mut chosen = vec![false; order.len()];
    order[..pairs].iter().for_each(|&pair| chosen[pair] = true);
    let (seen, held_out) = triples.split_at(triples.len() / 2);
    let stays = |triple: &Triple| !chosen[triple.pair()];
    let (mut order, moved): (Vec<Triple>, Vec<Triple>) = seen.iter().partition(|triple| stays(triple));
    let (others, mut hidden): (Vec<Triple>, Vec<Triple>) = held_out.iter().partition(|triple| stays(triple));
    let back = others.len() - moved.len();
    hidden.extend(moved);
    shuffle(&mut hidden, seed ^ 0x6869_6465_7061_6973);
    order.extend(&others[back..]);
    order.extend(&others[..back]);
    order.extend(&hidden);
    (order, hidden.len())
}

impl Split {
    pub fn new(seed: u64, pairs: usize) -> Self {
        let (order, hidden) = hide_pairs(shuffled_triples(seed), seed, pairs);
        let seen = order.len() / 2;
        let mut parts = vec![Part::HeldOut; order.len()];
        order[..seen].iter().for_each(|triple| parts[triple.index()] = Part::Seen);
        order[order.len() - hidden..].iter().for_each(|triple| parts[triple.index()] = Part::Hidden);
        Self { order, seen, hidden, parts }
    }

    /// The triples of a part, in the program's order.
    pub fn triples(&self, part: Part) -> &[Triple] {
        let end = self.order.len() - self.hidden;
        match part {
            Part::Seen => &self.order[..self.seen],
            Part::HeldOut => &self.order[self.seen..end],
            Part::Hidden => &self.order[end..],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_triple_once_and_no_hidden_pair_seen() {
        for (seed, pairs) in [(0, 0), (0, 500), (1, 500)] {
            let split = Split::new(seed, pairs);
            let mut found = vec![false; TRIPLES];
            split.order.iter().for_each(|triple| found[triple.index()] = true);
            assert!(split.order.len() == TRIPLES && found.iter().all(|&found| found));
            assert_eq!((split.seen, split.hidden), (TRIPLES / 2, pairs * DENOMINATORS));
            let mut hidden = vec![false; MODULUS * MODULUS];
            split.triples(Part::Hidden).iter().for_each(|triple| hidden[triple.pair()] = true);
            assert_eq!(hidden.iter().filter(|&&hidden| hidden).count(), pairs);
            assert!(split.triples(Part::Seen).iter().all(|triple| !hidden[triple.pair()]));
            assert!(split.triples(Part::HeldOut).iter().all(|triple| !hidden[triple.pair()]));
        }
    }
}
