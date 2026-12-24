//! The functions that are read off a tally: of the stream at `b` and at `c`, and of the scores. Write `x = a / b` for
//! the quotient and `s = x + c` for the answer.
//!
//! The function of a variable is the mean of the stream over all triples (at `b`, over all pairs) with the same value
//! of it, and its share is its variance over that of the stream. At `c` the variables `x`, `c` and `s` are independent
//! in pairs, so their three shares and that of the rest of the function of `(x, c)` add up to the share of `(x, c)`,
//! and what that leaves of 1 depends on `a` and `b` beyond `x`.
//!
//! [`Function::Within`] is a wider reading of `x`: the function of `(x, c)` less its mean over `x` at each `c`. It
//! takes in what `x` does alone, in `s` and in any other way together with `c`. A product of waves `ψ(x) ψ(c)` is a
//! wave of `x` at each `c`, and a product `χ(x) f(c)` a character of it.

use crate::{
    measure::{CELLS_OF_QUOTIENT, PAIRS_OF_QUOTIENT, SCORES_OF_QUOTIENT, Tally, for_each},
    model::{STATES, WIDTH},
    renamed::Renamed,
    spectrum::{Gram, Reading, Relabelled, mean_and_most},
    split::{DENOMINATORS, MODULUS, TRIPLES},
};
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Function {
    /// Of `x` at the position of `b`.
    QuotientAtDenominator,
    /// Of `x`, `c` and `s` at the position of `c`.
    Quotient,
    Summand,
    Answer,
    /// Of `x`, at each `c`.
    Within,
    /// Of the scores in `x`, at each `c` and class.
    Scores,
}

pub const NAMES: [(Function, &str); 6] = [
    (Function::QuotientAtDenominator, "b: x"),
    (Function::Quotient, "c: x"),
    (Function::Within, "c: x at each c"),
    (Function::Summand, "c: c"),
    (Function::Answer, "c: x + c"),
    (Function::Scores, "scores: x at each c, q"),
];

/// A share below this is rounding, and its function is not read.
const LEAST_SHARE: f64 = 1e-6;

pub struct Found {
    pub function: Function,
    pub state: usize,
    /// The share of the stream, or of the scores' mean square.
    pub share: f64,
    pub reading: Option<Reading>,
}

/// The additive clock: the mean score at each distance `q - s` of a class from the answer.
pub struct Clock {
    /// The shares of the scores' mean square: of the value at the answer against a level over the wrong classes, and
    /// of the shape over the wrong classes. Their sum is the share of the clock.
    pub spike: f64,
    pub shape: f64,
    /// The largest waves of the shape.
    pub waves: Vec<usize>,
}

/// The share of the stream at `c` that is a function of `(x, c)`, by state.
pub fn cell_shares(tally: &Tally) -> [f64; STATES] {
    std::array::from_fn(|state| {
        let stream = Stream::at_summand(tally, state);
        let square: f64 = stream.values.iter().map(|value| value * value).sum();
        square * DENOMINATORS as f64 / stream.total
    })
}

/// A function of `(x, second)` less its mean over both, and the variance of the stream times the number of its rows.
struct Stream {
    values: Vec<f64>,
    total: f64,
}

impl Stream {
    fn new(mut values: Vec<f64>, square: f64, rows: usize) -> Self {
        let count = (values.len() / WIDTH) as f64;
        let mut mean = [0.0; WIDTH];
        for row in values.chunks_exact(WIDTH) {
            mean.iter_mut().zip(row).for_each(|(sum, value)| *sum += value / count);
        }
        for row in values.chunks_exact_mut(WIDTH) {
            row.iter_mut().zip(&mean).for_each(|(value, mean)| *value -= mean);
        }
        Self { values, total: square - rows as f64 * mean.iter().map(|mean| mean * mean).sum::<f64>() }
    }

    /// By quotient and denominator.
    fn at_denominator(tally: &Tally, state: usize) -> Self {
        let size = DENOMINATORS * WIDTH;
        let quotients = tally.pairs.chunks_exact(PAIRS_OF_QUOTIENT);
        let values = Vec::from_iter(
            quotients.flat_map(|pairs| &pairs[state * size..(state + 1) * size]).map(|&value| f64::from(value)),
        );
        let square = values.iter().map(|value| value * value).sum();
        Self::new(values, square, MODULUS * DENOMINATORS)
    }

    /// By quotient and summand, the mean over the denominators.
    fn at_summand(tally: &Tally, state: usize) -> Self {
        let size = MODULUS * WIDTH;
        let quotients = tally.cells.chunks_exact(CELLS_OF_QUOTIENT);
        let values = Vec::from_iter(
            quotients.flat_map(|cells| &cells[state * size..(state + 1) * size]).map(|sum| sum / DENOMINATORS as f64),
        );
        Self::new(values, tally.squares[state], TRIPLES)
    }

    /// The means over the places of each value of a variable, which `key` gives for a quotient and a second place.
    fn means(&self, key: impl Fn(usize, usize) -> usize) -> Vec<f64> {
        let seconds = self.values.len() / WIDTH / MODULUS;
        let mut means = vec![0.0; MODULUS * WIDTH];
        for (place, row) in self.values.chunks_exact(WIDTH).enumerate() {
            let value = key(place / seconds, place % seconds);
            let target = &mut means[value * WIDTH..(value + 1) * WIDTH];
            target.iter_mut().zip(row).for_each(|(sum, value)| *sum += value / seconds as f64);
        }
        means
    }

    /// The function of `x + c` with the summands alone renamed: what the network makes of `x` and of `c` stays, and
    /// only their sum is lost. Its share of the stream says how much a function of `x + c` has without any adding. Its
    /// spectrum is no null: where `x` stands in few waves, so does this function, whatever `c` does.
    fn answers(&self, names: &[usize]) -> Gram {
        let mut tokens = vec![0; MODULUS];
        names.iter().enumerate().for_each(|(token, &name)| tokens[name] = token);
        Gram::new(&self.means(|quotient, summand| (quotient + tokens[summand]) % MODULUS), WIDTH)
    }
}

/// A function at a state, and what to multiply its spread with for its share.
pub fn gram(tally: &Tally, function: Function, state: usize) -> (Gram, f64) {
    let rows = (DENOMINATORS * MODULUS) as f64;
    match function {
        Function::QuotientAtDenominator => {
            let stream = Stream::at_denominator(tally, state);
            let means = stream.means(|quotient, _| quotient);
            (Gram::new(&means, WIDTH), DENOMINATORS as f64 / stream.total)
        }
        Function::Within => {
            let stream = Stream::at_summand(tally, state);
            (Gram::new(&stream.values, MODULUS * WIDTH), DENOMINATORS as f64 / stream.total)
        }
        Function::Scores => {
            // The scores are sums over the denominators, so their squares are 96² those of the means.
            (Gram::new(&tally.scores, SCORES_OF_QUOTIENT), 1.0 / DENOMINATORS as f64 / tally.score_square)
        }
        Function::Quotient | Function::Summand | Function::Answer => {
            let stream = Stream::at_summand(tally, state);
            let means = stream.means(|quotient, summand| match function {
                Function::Quotient => quotient,
                Function::Summand => summand,
                _ => (quotient + summand) % MODULUS,
            });
            (Gram::new(&means, WIDTH), rows / stream.total)
        }
    }
}

fn read(tally: &Tally, renamed: Option<&Renamed>, function: Function, state: usize) -> Found {
    let (gram, share_of_spread) = gram(tally, function, state);
    let share = gram.spread() * share_of_spread;
    if share <= LEAST_SHARE {
        return Found { function, state, share, reading: None };
    }
    let mut reading = gram.read();
    if let Some(renamed) = renamed {
        let names = renamed.renamings.iter().map(|renaming| &renaming.names);
        if let Some(relabelled) = renamed.of(function, state) {
            reading.compare(relabelled);
        }
        match function {
            // Of a function of `c` alone, a renaming only deals out the values at 1 to 96.
            Function::Summand => reading.compare(&Relabelled::new(names.map(|names| gram.renamed(names)))),
            Function::Answer => {
                let stream = Stream::at_summand(tally, state);
                reading.spreads.push(mean_and_most(names.map(|names| stream.answers(names).spread())));
            }
            _ => (),
        }
        reading.spreads.iter_mut().flatten().for_each(|spread| *spread *= share_of_spread);
    }
    Found { function, state, share, reading: Some(reading) }
}

/// Every function at every state, in the order of [`NAMES`].
pub fn read_all(tally: &Tally, renamed: Option<&Renamed>, threads: usize) -> Vec<Found> {
    let places = NAMES.iter().flat_map(|&(function, _)| {
        let states = if function == Function::Scores { STATES - 1..STATES } else { 0..STATES };
        states.map(move |state| (function, state))
    });
    let results = Mutex::new(Vec::new());
    for_each(threads, places.enumerate(), |(place, (function, state))| {
        let found = read(tally, renamed, function, state);
        results.lock().unwrap().push((place, found));
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|&(place, _)| place);
    results.into_iter().map(|(_, found)| found).collect()
}

impl Clock {
    /// Of the scores of a tally, less each triple's mean, summed over the denominators.
    pub fn new(scores: &[f64], score_square: f64) -> Self {
        let mut means = [0.0; MODULUS];
        for (place, score) in scores.iter().enumerate() {
            let (quotient, summand, class) = (place / SCORES_OF_QUOTIENT, place / MODULUS % MODULUS, place % MODULUS);
            means[(class + 2 * MODULUS - quotient - summand) % MODULUS] += score / TRIPLES as f64;
        }
        let level = means[1..].iter().sum::<f64>() / DENOMINATORS as f64;
        let share = |square: f64| square * TRIPLES as f64 / score_square;
        let mut shape = means.map(|mean| mean - level);
        shape[0] = 0.0;
        Self {
            spike: share(means[0].powi(2) + DENOMINATORS as f64 * level.powi(2)),
            shape: share(shape.iter().map(|value| value * value).sum()),
            waves: Gram::new(&shape, 1).read().waves.leaders(6),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        renamed::Renaming,
        spectrum::{ORDER, RELABELLINGS, Random, largest, logarithms, ninety},
    };
    use std::f64::consts::TAU;

    fn turn(turns: usize, period: usize) -> [f32; 2] {
        let (sine, cosine) = (TAU * (turns % period) as f64 / period as f64).sin_cos();
        [cosine as f32, sine as f32]
    }

    fn row(entries: &[f32]) -> Vec<f32> {
        let mut row = entries.to_vec();
        row.resize(WIDTH, 0.0);
        row
    }

    /// A stream put together of known functions: at `b`, the character 7 of `x` and a function of `b` as large; at
    /// `c`, the character 45 of `x`, the wave 3 of `c` and the wave 11 of `x + c`, of squares 1, 4 and 9, and a part
    /// of square 2 that depends on `b` alone.
    #[test]
    fn a_stream_of_known_functions() {
        let logarithms = logarithms();
        let character = |frequency: usize, value: usize| {
            if value == 0 { [0.0; 2] } else { turn(frequency * logarithms[value], ORDER) }
        };
        let tally = Tally::of_functions(
            6,
            |quotient, denominator, _| row(&[character(7, quotient), turn(denominator, ORDER)].concat()),
            |quotient, denominator, summand, _| {
                let parts = [
                    character(45, quotient),
                    turn(3 * summand, MODULUS).map(|value| 2.0 * value),
                    turn(11 * (quotient + summand), MODULUS).map(|value| 3.0 * value),
                    turn(denominator, ORDER).map(|value| 2f32.sqrt() * value),
                ];
                row(&parts.concat())
            },
        );
        // The character is 0 at 0, so its mean square is 96/97.
        let (one, all) = (96.0 / 97.0, 96.0 / 97.0 + 15.0);
        let all_found = read_all(&tally, None, 6);
        assert_eq!(all_found.len(), 5 * STATES + 1);
        for found in &all_found {
            let (share, characters, waves): (f64, _, _) = match found.function {
                Function::QuotientAtDenominator => (one / (one + 1.0), Some(7), None),
                Function::Quotient => (one / all, Some(45), None),
                Function::Summand => (4.0 / all, None, Some(3)),
                Function::Answer => (9.0 / all, None, Some(11)),
                Function::Within => ((one + 9.0) / all, None, Some(11)),
                Function::Scores => continue,
            };
            assert!((found.share - share).abs() < 1e-6, "{:?}: {} instead of {share}", found.function, found.share);
            let reading = found.reading.as_ref().unwrap();
            for (spectrum, pure) in [(&reading.characters, characters), (&reading.waves, waves)] {
                let Some(frequency) = pure else { continue };
                assert_eq!(spectrum.leaders(1), [frequency]);
                if found.function != Function::Within {
                    assert!(spectrum.shares[frequency - 1] > 1.0 - 1e-6 && ninety(&spectrum.shares) == 1);
                }
            }
            if found.function == Function::Within {
                // The wave has 9 of the 10 parts, and the character's one is spread evenly over the waves.
                let expected = (9.0 + one / 48.0) / (9.0 + one);
                assert!((largest(&reading.waves.shares) - expected).abs() < 1e-6);
            }
        }
        let cells = cell_shares(&tally);
        assert!(cells.iter().all(|share| (share - (one + 13.0) / all).abs() < 1e-6));
    }

    /// A stream of noise at every triple: the function of `x` has 96 of 9,311 degrees of freedom at `b`, and the
    /// readings of both bases lie where the relabelled function does. Noise of products of a function of `a` and one of
    /// `b` does not; `random_products` in `renamed.rs` has that.
    #[test]
    fn a_stream_of_noise() {
        let noise = |place: usize| Random(place as u64).normals(WIDTH, 1.0);
        let tally = Tally::of_functions(
            6,
            |quotient, denominator, state| noise((quotient * MODULUS + denominator) * STATES + state),
            |_, _, _, _| vec![0.0; WIDTH],
        );
        for state in 0..STATES {
            let found = read(&tally, None, Function::QuotientAtDenominator, state);
            assert!((found.share - 96.0 / 9311.0).abs() < 0.0005, "{}", found.share);
            let reading = found.reading.unwrap();
            for spectrum in [reading.characters, reading.waves] {
                assert!(largest(&spectrum.shares) < 1.15 * spectrum.nulls[0].largest[1]);
                assert!(ninety(&spectrum.shares) as f64 >= spectrum.nulls[0].ninety[1] - 1.0);
            }
        }
    }

    /// Products `u(x) v(c)` of random functions know no addition. In 100 streams of them the largest wave of `x + c`
    /// lies above every dealing of the function's values far too often, but the spread of the function above every
    /// renaming of `c` about once.
    #[test]
    fn random_products_at_the_summand() {
        let mut random = Random(6);
        let renamings = Vec::from_iter((0..RELABELLINGS).map(|_| Renaming::new(&mut random)));
        let (mut above_dealt, mut above_renamed) = ([0; 2], 0);
        for draw in 0..100 {
            let mut values = vec![0.0; MODULUS * MODULUS * WIDTH];
            for _ in 0..1 << (draw % 6) {
                let [left, right] = [(); 2].map(|_| random.normals(MODULUS, 1.0));
                let direction = random.normals(WIDTH, 1.0);
                for (place, row) in values.chunks_exact_mut(WIDTH).enumerate() {
                    let size = left[place / MODULUS] * right[place % MODULUS];
                    row.iter_mut().zip(&direction).for_each(|(value, entry)| *value += f64::from(size * entry));
                }
            }
            let stream = Stream { values, total: 1.0 };
            let gram = stream.answers(&Vec::from_iter(0..MODULUS));
            let reading = gram.read();
            for (basis, spectrum) in [&reading.characters, &reading.waves].into_iter().enumerate() {
                above_dealt[basis] += u32::from(spectrum.stands_out());
            }
            let renamed = renamings.iter().map(|renaming| stream.answers(&renaming.names).spread());
            above_renamed += u32::from(gram.spread() > mean_and_most(renamed)[1]);
        }
        println!("above every dealing {above_dealt:?}, above every renaming {above_renamed}");
        assert!(above_dealt[1] >= 20 && above_dealt[0] <= 5 && above_renamed <= 5);
    }

    /// Scores that are a clock: `spike` at the answer and a wave of `q - s` over the others.
    #[test]
    fn scores_of_a_clock() {
        let value = |step: usize| f64::from(turn(42 * step, MODULUS)[0]) + if step == 0 { 20.0 } else { 0.0 };
        let mean = (0..MODULUS).map(value).sum::<f64>() / MODULUS as f64;
        let mut square = 0.0;
        let scores = Vec::from_iter((0..MODULUS * SCORES_OF_QUOTIENT).map(|place| {
            let (quotient, summand, class) = (place / SCORES_OF_QUOTIENT, place / MODULUS % MODULUS, place % MODULUS);
            let score = value((class + 2 * MODULUS - quotient - summand) % MODULUS) - mean;
            square += DENOMINATORS as f64 * score * score;
            DENOMINATORS as f64 * score
        }));
        let clock = Clock::new(&scores, square);
        assert!((clock.spike + clock.shape - 1.0).abs() < 1e-9, "{} {}", clock.spike, clock.shape);
        assert_eq!(clock.waves[0], 42);
        // With nothing at the answer but the wave itself, the shape is 95 of its 97 halves, less its own mean.
        assert!(clock.shape > 0.08 && clock.shape < 0.12, "{}", clock.shape);
    }
}
