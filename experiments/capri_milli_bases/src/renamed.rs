//! What chance gives to a network of this shape that knows no arithmetic: the same network with its numbers renamed.
//!
//! A renaming is a random permutation of the tokens 1 to 96; 0 keeps its name, as it is no denominator. The token `v`
//! then reads the row of the table that `name(v)` had, and every function is read again by the products, quotients and
//! sums of the tokens. The stream has the same rows as before, each at another triple, so what the network makes of its
//! rows stays, and what it had learned about multiplying and adding the numbers is lost.
//!
//! This matters because the mean over the pairs `(a, b)` with one quotient is itself an operation of the group. Of a
//! product `u(a) v(b)` it is `Σ u(x b) v(b)`, a convolution, whose spectrum in characters is the product of the spectra
//! of `u` and `v`, and so less even than that of a random function, also when `u` and `v` are random. A function of
//! `x + c` leans to waves in the same way. If the values of the function are dealt out at random, the null has no such
//! lean and the reading has. A renaming has it too. The rows of an initial table are independent draws of one
//! distribution, so an initial network and its renamings are alike in distribution, and its largest share lies above
//! those of 100 renamings once in 101 readings.

use crate::{
    functions::Function,
    measure::{PAIRS, PAIRS_OF_QUOTIENT, WRITES, for_each},
    model::{STATES, WIDTH},
    spectrum::{Gram, RELABELLINGS, Random, Relabelled},
    split::{DENOMINATORS, MODULUS},
};
use std::{ops::Range, sync::Mutex};

/// The channels that are renamed together, so that the rows of all pairs stay in the cache.
const CHANNELS: usize = 32;
const PARTS: usize = WIDTH / CHANNELS;

pub struct Renaming {
    /// The token whose row each token reads.
    pub names: Vec<usize>,
    /// For each `x` and `b`, the place of the pair `(name(x b), name(b))` in the order by quotient and denominator.
    places: Vec<usize>,
}

/// The functions of `x` at each `c`, of `x` and of `x + c` at the position of `c`.
pub const AT_SUMMAND: [Function; 3] = [Function::Within, Function::Quotient, Function::Answer];

/// The functions of [`AT_SUMMAND`] and that of `x` at `b` under all renamings, by function and state.
pub struct Renamed<'renamings> {
    pub renamings: &'renamings [Renaming],
    found: Vec<(Function, usize, Relabelled)>,
}

impl Renaming {
    pub fn new(random: &mut Random) -> Self {
        let mut names = Vec::from_iter(0..MODULUS);
        random.shuffle(&mut names[1..]);
        let mut inverses = vec![0; MODULUS];
        for left in 1..MODULUS {
            inverses[left] = (1..MODULUS).find(|right| left * right % MODULUS == 1).unwrap();
        }
        let places = (0..PAIRS).map(|place| {
            let (quotient, denominator) = (place / DENOMINATORS, place % DENOMINATORS + 1);
            let [numerator, denominator] = [quotient * denominator % MODULUS, denominator].map(|token| names[token]);
            numerator * inverses[denominator] % MODULUS * DENOMINATORS + denominator - 1
        });
        let places = places.collect();
        Self { names, places }
    }

    /// The mean over `b` of the rows at `(name(x b), name(b))`, for each `x`, of rows by quotient and denominator.
    fn means<const ENTRIES: usize>(&self, rows: &[f32]) -> Vec<f64> {
        let mut means = Vec::with_capacity(MODULUS * ENTRIES);
        for places in self.places.chunks_exact(DENOMINATORS) {
            let mut sum = [0.0f32; ENTRIES];
            for &place in places {
                sum.iter_mut().zip(&rows[place * ENTRIES..][..ENTRIES]).for_each(|(sum, value)| *sum += value);
            }
            means.extend(sum.map(|sum| f64::from(sum) / DENOMINATORS as f64));
        }
        means
    }

    /// The function of `x` at `b` in one state of [`Tally::pairs`].
    pub fn at_denominator(&self, pairs: &[f32], state: usize) -> Gram {
        let size = DENOMINATORS * WIDTH;
        let quotients = pairs.chunks_exact(PAIRS_OF_QUOTIENT);
        let rows = Vec::from_iter(quotients.flat_map(|pairs| &pairs[state * size..(state + 1) * size]).copied());
        Gram::new(&self.means::<WIDTH>(&rows), WIDTH)
    }
}

/// What some channels after one write add to the functions of [`AT_SUMMAND`] under one renaming.
struct Sums {
    within: Gram,
    /// The means over `c` at each `x`, and at each `x + c`.
    quotients: Vec<f64>,
    answers: Vec<f64>,
}

/// The functions of [`AT_SUMMAND`] under each renaming, summed as a tally is taken.
pub struct AtSummand<'renamings> {
    renamings: &'renamings [Renaming],
    /// By write, channels and renaming.
    sums: Vec<Vec<Sums>>,
}

impl<'renamings> AtSummand<'renamings> {
    pub fn new(renamings: &'renamings [Renaming]) -> Self {
        let empty = || vec![0.0; MODULUS * CHANNELS];
        let sums = || Sums { within: Gram::new(&empty(), CHANNELS), quotients: empty(), answers: empty() };
        let sums = (0..WRITES * PARTS).map(|_| Vec::from_iter(renamings.iter().map(|_| sums())));
        Self { renamings, sums: sums.collect() }
    }

    /// Adds the triples of some summands, whose rows `Tally::new` gives.
    pub fn add(&mut self, summands: Range<usize>, stream: &[f32], threads: usize) {
        for_each(threads, self.sums.iter_mut().enumerate(), |(part, sums)| {
            for (place, summand) in summands.clone().enumerate() {
                let at = (part / PARTS * summands.len() + place) * WIDTH + part % PARTS * CHANNELS;
                let pairs = stream.chunks_exact(WRITES * summands.len() * WIDTH);
                let rows = Vec::from_iter(pairs.flat_map(|rows| &rows[at..at + CHANNELS]).copied());
                for (renaming, sums) in self.renamings.iter().zip(sums.iter_mut()) {
                    sums.add(renaming, summand, &rows);
                }
            }
        });
    }

    /// By write and renaming.
    pub fn grams(self) -> Vec<Vec<[Gram; 3]>> {
        let mut parts = self.sums.into_iter();
        let writes = (0..WRITES).map(|_| {
            let mut grams = Vec::from_iter(parts.next().unwrap().into_iter().map(Sums::grams));
            for _ in 1..PARTS {
                for (grams, sums) in grams.iter_mut().zip(parts.next().unwrap()) {
                    grams.iter_mut().zip(sums.grams()).for_each(|(gram, more)| gram.join(&more));
                }
            }
            grams
        });
        writes.collect()
    }
}

impl Sums {
    /// Adds the triples whose summand reads the row of `summand`.
    fn add(&mut self, renaming: &Renaming, summand: usize, rows: &[f32]) {
        let mut found = renaming.means::<CHANNELS>(rows);
        let token = renaming.names.iter().position(|&name| name == summand).unwrap();
        self.within.add(&found, CHANNELS);
        found.iter_mut().for_each(|value| *value /= MODULUS as f64);
        self.quotients.iter_mut().zip(&found).for_each(|(sum, value)| *sum += value);
        for (quotient, row) in found.chunks_exact(CHANNELS).enumerate() {
            let answer = (quotient + token) % MODULUS;
            self.answers[answer * CHANNELS..][..CHANNELS].iter_mut().zip(row).for_each(|(sum, value)| *sum += value);
        }
    }

    fn grams(self) -> [Gram; 3] {
        [self.within, Gram::new(&self.quotients, CHANNELS), Gram::new(&self.answers, CHANNELS)]
    }
}

/// The renamings of every reading.
pub fn renamings() -> Vec<Renaming> {
    let mut random = Random(2);
    (0..RELABELLINGS).map(|_| Renaming::new(&mut random)).collect()
}

impl<'renamings> Renamed<'renamings> {
    /// From the rows at `b` of a tally and what was added up while it was taken.
    pub fn new(at_summand: AtSummand<'renamings>, pairs: &[f32], threads: usize) -> Self {
        let renamings = at_summand.renamings;
        let grams = at_summand.grams();
        let found = Mutex::new(Vec::new());
        for_each(threads, 1..STATES, |state| {
            for (place, function) in AT_SUMMAND.into_iter().enumerate() {
                let relabelled = Relabelled::new(grams[state - 1].iter().map(|grams| &grams[place]));
                found.lock().unwrap().push((function, state, relabelled));
            }
            let at_denominator = renamings.iter().map(|renaming| renaming.at_denominator(pairs, state));
            let relabelled = Relabelled::new(at_denominator);
            found.lock().unwrap().push((Function::QuotientAtDenominator, state, relabelled));
        });
        Self { renamings, found: found.into_inner().unwrap() }
    }

    pub fn of(&self, function: Function, state: usize) -> Option<&Relabelled> {
        let mut found = self.found.iter();
        found.find(|found| (found.0, found.1) == (function, state)).map(|(_, _, relabelled)| relabelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        functions,
        measure::{Tally, tests::drawn_parameters},
        model::{Model, Program},
        spectrum::largest,
    };

    /// Renaming what the network left in the stream is running the network on a table with its rows renamed.
    #[test]
    fn a_renamed_network() {
        let mut parameters = drawn_parameters(Program::Mixed);
        let model = Model::new(&parameters, Program::Mixed);
        let mut random = Random(3);
        let renamings = [(); 2].map(|_| Renaming::new(&mut random));
        let mut at_summand = AtSummand::new(&renamings);
        let pairs = Tally::new(&model, 6, |summands, stream| at_summand.add(summands, stream, 6)).pairs;
        let at_summand = at_summand.grams();
        let table = parameters[..MODULUS * WIDTH].to_vec();
        for (row, &name) in parameters.chunks_exact_mut(WIDTH).zip(&renamings[1].names) {
            row.copy_from_slice(&table[name * WIDTH..(name + 1) * WIDTH]);
        }
        let tally = Tally::new(&Model::new(&parameters, Program::Mixed), 6, |_, _| ());
        for state in 1..STATES {
            let [within, quotient, answer] = &at_summand[state - 1][1];
            let at_denominator = renamings[1].at_denominator(&pairs, state);
            for (function, gram) in [
                (Function::QuotientAtDenominator, &at_denominator),
                (Function::Within, within),
                (Function::Quotient, quotient),
                (Function::Answer, answer),
            ] {
                let (expected, _) = functions::gram(&tally, function, state);
                assert!((gram.spread() / expected.spread() - 1.0).abs() < 1e-4, "{function:?} {state}");
                for (found, expected) in gram.shares().iter().flatten().zip(expected.shares().iter().flatten()) {
                    assert!((found - expected).abs() < 1e-4, "{function:?} {state}: {found} instead of {expected}");
                }
            }
        }
    }

    /// Products `u(a) v(b)` of random functions know no multiplication. In 100 streams of them the largest character
    /// lies above every dealing of the function's values far too often, and above every renaming about once.
    #[test]
    fn random_products() {
        let mut random = Random(5);
        let renamings = Vec::from_iter((0..RELABELLINGS).map(|_| Renaming::new(&mut random)));
        let own = Renaming { names: Vec::from_iter(0..MODULUS), places: Vec::from_iter(0..PAIRS) };
        let counts = Mutex::new([[0; 2]; 2]);
        for_each(6, 0..100, |draw| {
            let mut random = Random(1000 + draw);
            let mut pairs = vec![0.0f32; MODULUS * PAIRS_OF_QUOTIENT];
            for _ in 0..1 << (draw % 6) {
                let [left, right] = [(); 2].map(|_| random.normals(MODULUS, 1.0));
                let direction = random.normals(WIDTH, 1.0);
                for quotient in 0..MODULUS {
                    for denominator in 1..MODULUS {
                        let size = left[quotient * denominator % MODULUS] * right[denominator];
                        let row = &mut pairs[quotient * PAIRS_OF_QUOTIENT + (denominator - 1) * WIDTH..][..WIDTH];
                        row.iter_mut().zip(&direction).for_each(|(value, entry)| *value += size * entry);
                    }
                }
            }
            let mut reading = own.at_denominator(&pairs, 0).read();
            let renamed = renamings.iter().map(|renaming| renaming.at_denominator(&pairs, 0));
            reading.compare(&Relabelled::new(renamed));
            for (basis, spectrum) in [&reading.characters, &reading.waves].into_iter().enumerate() {
                let found = largest(&spectrum.shares);
                let [above_dealt, above_renamed] = &mut *counts.lock().unwrap();
                above_dealt[basis] += u32::from(found > spectrum.nulls[0].largest[1]);
                above_renamed[basis] += u32::from(found > spectrum.nulls[1].largest[1]);
            }
        });
        let [above_dealt, above_renamed] = counts.into_inner().unwrap();
        println!("above every dealing {above_dealt:?}, above every renaming {above_renamed:?}");
        assert!(above_dealt[0] >= 20 && above_renamed.iter().all(|&count| count <= 5));
    }
}
