//! `spectral DIR OUT.jsonl UPDATE...`: the spectral analysis of the scores of the models that
//! `recipe --save DIR` wrote at the given updates, one line of JSON for each, so that its terms can
//! be followed through training. It writes the scores as a sum of functions from invariant
//! subspaces of a group, as Diaconis does in “A generalization of spectral analysis with application
//! to ranked data” (Ann. Statist., 1989), where the ANOVA of a balanced table is one case.
//!
//! The scores `z(a, b, c, q)`, less each triple's mean over the 97 candidates `q`, are written as a
//! sum of terms of which every two are orthogonal over the whole table, so that their shares of
//! the scores' mean square add up to 1. Write `x = a / b` for the quotient and `s = x + c` for the
//! answer. First the conditional mean over the 96 pairs `(a, b)` of each quotient, `G(x, c, q)`,
//! splits off what depends on `a` and `b` beyond `x`.
//!
//! `x`, `c` and `q` are independent and uniform over the table, so `G` has a functional ANOVA (the
//! Hoeffding–Sobol' decomposition). With the mean over `q` at 0 it has four terms, and `anova`
//! gives their shares of `G`'s variance, its Sobol' indices: the main effect `q`, the interactions
//! `xq` and `cq`, and `xcq`, that of all three.
//!
//! The ANOVA does not tell a clock from a table of pairs: both are in `xcq`. The Fourier transform on
//! the group `(Z/97)³`, `ψⱼ(x) ψₖ(c) ψₗ(q)`, does, by which of the frequencies `j`, `k` and `l ≠ 0`
//! are tied together. The terms `candidate` (`j = k = 0`), `quotient` (`k = 0`) and `shift`
//! (`j = 0`) are the ANOVA's `q`, `xq` and `cq`, and the others split `xcq`:
//!
//! - `clock`: `j = k = −l`, the functions of `q − s`;
//! - `answer`: `j = k`, the other functions of `s` and `q`;
//! - `dirichlet` and `quotientDifference`: `l = −k`, the other functions of `x` and `q − c`: their
//!   projection by the Reynolds operator, the mean over the group `(Z/97)ˣ` that multiplies `x` and
//!   `q − c` by one number, on its invariants; and the rest of them;
//! - `shiftDifference`: `l = −j`, the other functions of `c` and `q − x`;
//! - `pairs`: all other frequencies. Its Fourier transform in `x` on `(Z/97)ˣ`, by the Dirichlet
//!   characters, splits it further.
//!
//! Beyond the quotient, `numerator` is the functions of `a`, `c` and `q`, `denominator` those of
//! `b`, `c` and `q`, both over `a ≠ 0`, `zero` everything at `a = 0`, and `operands` the rest. These
//! are no terms of one ANOVA with the others: `a`, `b` and `x` are not independent.
//!
//! A term's lift is its mean value at the answer, over the triples trained on, the other hidden
//! ones and those of the hidden pairs `(x, c)`. As each term's mean over the candidates is 0, the
//! lifts add up to the mean lead of the answer over the candidates' mean. `right` is an ablation of
//! the scores, not of the network: the answers of the clock alone, and without it or without
//! `pairs`. `writers` is the direct logit attribution of the clock: the projection on it of the clock
//! that each write into the stream makes through the table's rows.
//!
//! The scores are those of the BF16 recipe, bit for bit what training sees; the streams are the FP32
//! engine's, of a sample of the table.

use crate::Result;
use crate::analysis::{hidden_of, index, logs, shape_of};
use crate::data::{Divide, Row, inverses};
use crate::engine::Engine;
use crate::model::{self, P, Shape};
use crate::recipe::Recipe;
use kernite_cuda::Cuda;
use serde_json::{Value, json};
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

/// The order of the multiplicative group.
pub(crate) const ORDER: usize = P - 1;
/// The frequencies of either basis, each with its mirror.
const FREQUENCIES: usize = ORDER / 2;
/// The triples of the table.
pub(crate) const TRIPLES: usize = P * ORDER * P;
/// Windows of one forward pass of the scores.
const WINDOWS: usize = 8192;
/// Windows of one forward pass of the streams, and the passes: 49,152 triples of the table, which is
/// in a random order, about 507 of each answer.
const STREAM_WINDOWS: usize = 4096;
const STREAM_PASSES: usize = 12;

pub(crate) const PARTS: usize = 13;
pub(crate) const NAMES: [&str; PARTS] = [
    "clock",
    "candidate",
    "quotient",
    "shift",
    "answer",
    "dirichlet",
    "quotientDifference",
    "shiftDifference",
    "pairs",
    "numerator",
    "denominator",
    "zero",
    "operands",
];
pub(crate) const CLOCK: usize = 0;
pub(crate) const TABLE: usize = 8;
/// The triples trained on, the other hidden ones, and those of the hidden pairs.
const SETS: [&str; 3] = ["seen", "held", "pairs"];

/// The parts, as tables of the coordinates each depends on.
pub(crate) struct Spectrum {
    pub(crate) clock: Vec<f64>,
    candidate: Vec<f64>,
    quotient: Vec<f64>,
    shift: Vec<f64>,
    answer: Vec<f64>,
    dirichlet: Vec<f64>,
    quotient_difference: Vec<f64>,
    shift_difference: Vec<f64>,
    /// `G(x, c, q)`.
    mean: Vec<f64>,
    numerator: Vec<f64>,
    denominator: Vec<f64>,
}

/// Calls `work` on each remainder, on every core, and returns the results in their order.
pub(crate) fn over_values<T: Send>(work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(8, |count| count.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<(usize, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let value = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if value >= P {
                            return done;
                        }
                        done.push((value, work(value)));
                    }
                })
            })
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    results.sort_by_key(|(value, _)| *value);
    results.into_iter().map(|(_, result)| result).collect()
}

/// The row of candidates of triple `(a, b, c)`.
pub(crate) fn candidates(scores: &[f32], a: usize, b: usize, c: usize) -> &[f32] {
    &scores[index(a, b, c) * P..][..P]
}

impl Spectrum {
    pub(crate) fn new(scores: &[f32], inverse: &[u32]) -> Self {
        // Over the 96 denominators, every quotient of a numerator `a ≠ 0` comes once.
        let mut mean = vec![0.0; P * P * P];
        for (x, by_shift) in over_quotients(scores, inverse).into_iter().enumerate() {
            mean[x * P * P..(x + 1) * P * P].copy_from_slice(&by_shift);
        }
        let cells = (P * P) as f64;
        let each = P as f64;
        let mut spectrum = Spectrum {
            clock: vec![0.0; P],
            candidate: vec![0.0; P],
            quotient: vec![0.0; P * P],
            shift: vec![0.0; P * P],
            answer: vec![0.0; P * P],
            dirichlet: vec![0.0; P * P],
            quotient_difference: vec![0.0; P * P],
            shift_difference: vec![0.0; P * P],
            mean,
            numerator: Vec::new(),
            denominator: Vec::new(),
        };
        for x in 0..P {
            for c in 0..P {
                let s = (x + c) % P;
                for q in 0..P {
                    let value = spectrum.mean[(x * P + c) * P + q];
                    spectrum.clock[(q + P - s) % P] += value / cells;
                    spectrum.candidate[q] += value / cells;
                    spectrum.quotient[x * P + q] += value / each;
                    spectrum.shift[c * P + q] += value / each;
                    spectrum.answer[s * P + q] += value / each;
                    spectrum.quotient_difference[x * P + (q + P - c) % P] += value / each;
                    spectrum.shift_difference[c * P + (q + P - x) % P] += value / each;
                }
            }
        }
        // Of `x` and `q − c`, what is a function of `q − c` alone belongs to `shift`, and of `c` and
        // `q − x`, what is one of `q − x` alone to `quotient`.
        let column = |table: &[f64], difference: usize| {
            (0..P).map(|remainder| table[remainder * P + difference]).sum::<f64>() / each
        };
        let of_difference: Vec<f64> =
            (0..P).map(|difference| column(&spectrum.quotient_difference, difference)).collect();
        let of_rest: Vec<f64> = (0..P).map(|difference| column(&spectrum.shift_difference, difference)).collect();
        for remainder in 0..P {
            for difference in 0..P {
                let at = remainder * P + difference;
                let clock = spectrum.clock[(difference + P - remainder) % P];
                spectrum.quotient[at] -= spectrum.candidate[difference];
                spectrum.shift[at] -= spectrum.candidate[difference];
                spectrum.answer[at] -= spectrum.candidate[difference] + clock;
                spectrum.quotient_difference[at] -= of_difference[difference] + clock;
                spectrum.shift_difference[at] -= of_rest[difference] + clock;
            }
        }
        // The Dirichlet clock: the mean over the 96 common multiples of `x` and `q − c`.
        for x in 0..P {
            for difference in 0..P {
                let table = &spectrum.quotient_difference;
                spectrum.dirichlet[x * P + difference] =
                    (1..P).map(|scale| table[scale * x % P * P + scale * difference % P]).sum::<f64>() / ORDER as f64;
            }
        }
        spectrum.quotient_difference.iter_mut().zip(&spectrum.dirichlet).for_each(|(all, part)| *all -= part);
        // Beyond the quotient, over `a ≠ 0`.
        let beyond = |a: usize, b: usize, means: &mut [f64]| {
            let x = a * inverse[b] as usize % P;
            for c in 0..P {
                for (q, &z) in candidates(scores, a, b, c).iter().enumerate() {
                    means[c * P + q] += (f64::from(z) - spectrum.mean[(x * P + c) * P + q]) / ORDER as f64;
                }
            }
        };
        let mean_over = |first: bool| {
            let tables = over_values(|value| {
                let mut means = vec![0.0; P * P];
                if value > 0 {
                    (1..P).for_each(|other| {
                        if first { beyond(value, other, &mut means) } else { beyond(other, value, &mut means) }
                    });
                }
                means
            });
            tables.concat()
        };
        let (numerator, denominator) = (mean_over(true), mean_over(false));
        Spectrum { numerator, denominator, ..spectrum }
    }

    /// The part `pairs` at `(x, c, q)`.
    fn pair_table(&self, x: usize, c: usize, q: usize) -> f64 {
        let simple = self.of_quotient(x, c, q);
        self.mean[(x * P + c) * P + q] - simple.iter().sum::<f64>()
    }

    /// The parts of two coordinates or fewer, the first eight, at `(x, c, q)`.
    fn of_quotient(&self, x: usize, c: usize, q: usize) -> [f64; TABLE] {
        let s = (x + c) % P;
        let (by_shift, by_quotient) = ((q + P - c) % P, (q + P - x) % P);
        [
            self.clock[(q + P - s) % P],
            self.candidate[q],
            self.quotient[x * P + q],
            self.shift[c * P + q],
            self.answer[s * P + q],
            self.dirichlet[x * P + by_shift],
            self.quotient_difference[x * P + by_shift],
            self.shift_difference[c * P + by_quotient],
        ]
    }

    /// Every part of the score `z` of candidate `q` on the triple `(a, b, c)` of quotient `x`.
    pub(crate) fn parts(&self, [a, b, c, x]: [usize; 4], q: usize, z: f64) -> [f64; PARTS] {
        let mut parts = [0.0; PARTS];
        parts[..TABLE].copy_from_slice(&self.of_quotient(x, c, q));
        let mean = self.mean[(x * P + c) * P + q];
        parts[TABLE] = mean - parts[..TABLE].iter().sum::<f64>();
        let beyond = z - mean;
        if a == 0 {
            parts[11] = beyond;
        } else {
            parts[9] = self.numerator[(a * P + c) * P + q];
            parts[10] = self.denominator[(b * P + c) * P + q];
            parts[12] = beyond - parts[9] - parts[10];
        }
        parts
    }

    /// The share of `total`, the scores' sum of squares, that each character of `x` carries of the
    /// part `pairs`: first the values at `x = 0`, then the frequencies 0 to 48, with their mirrors.
    fn by_character(&self, total: f64, log: &[usize]) -> Vec<f64> {
        let table: Vec<f64> = (0..P * P * P).map(|at| self.pair_table(at / (P * P), at / P % P, at % P)).collect();
        let square = |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>();
        let mut shares = vec![ORDER as f64 * square(&table[..P * P]) / total];
        for frequency in 0..=FREQUENCIES {
            let (mut real, mut imaginary) = (vec![0.0; P * P], vec![0.0; P * P]);
            for x in 1..P {
                let angle = TAU * (frequency * log[x] % ORDER) as f64 / ORDER as f64;
                let (cosine, sine) = (angle.cos(), angle.sin());
                for (at, value) in table[x * P * P..(x + 1) * P * P].iter().enumerate() {
                    real[at] += value * cosine;
                    imaginary[at] += value * sine;
                }
            }
            let mirrors = if frequency == 0 || frequency == FREQUENCIES { 1.0 } else { 2.0 };
            // 96 pairs of each quotient, and Parseval over the 96 quotients.
            shares.push(mirrors * (square(&real) + square(&imaginary)) / total);
        }
        shares
    }

    /// The share of `total` that each pair of additive frequencies, `k` of `c` and `l` of `q`, with
    /// its mirror, carries of the part `pairs`: `shares[k · 97 + l]` for `l` from 1 to 48.
    fn by_additive(&self, total: f64) -> Vec<f64> {
        let turn: Vec<(f64, f64)> = (0..P).map(|step| (TAU * step as f64 / P as f64).sin_cos()).collect();
        let powers = over_values(|x| {
            // The transform over `q`, of each `c`.
            let mut of_candidates = vec![(0.0, 0.0); P * (FREQUENCIES + 1)];
            for c in 0..P {
                for q in 0..P {
                    let value = self.pair_table(x, c, q);
                    for l in 1..=FREQUENCIES {
                        let (sine, cosine) = turn[l * q % P];
                        let sum = &mut of_candidates[c * (FREQUENCIES + 1) + l];
                        *sum = (sum.0 + value * cosine, sum.1 + value * sine);
                    }
                }
            }
            let mut powers = vec![0.0; P * P];
            for k in 0..P {
                for l in 1..=FREQUENCIES {
                    let (mut real, mut imaginary) = (0.0, 0.0);
                    for c in 0..P {
                        let ((sine, cosine), value) = (turn[k * c % P], of_candidates[c * (FREQUENCIES + 1) + l]);
                        real += value.0 * cosine - value.1 * sine;
                        imaginary += value.0 * sine + value.1 * cosine;
                    }
                    // 96 pairs of the quotient, the mirror, and Parseval over `c` and `q`.
                    powers[k * P + l] = 2.0 * ORDER as f64 * (real * real + imaginary * imaginary) / (P * P) as f64;
                }
            }
            powers
        });
        let mut shares = vec![0.0; P * P];
        powers.iter().for_each(|one| shares.iter_mut().zip(one).for_each(|(sum, power)| *sum += power / total));
        shares
    }
}

/// `G(x, ·, ·)` of each quotient `x`.
fn over_quotients(scores: &[f32], inverse: &[u32]) -> Vec<Vec<f64>> {
    over_values(|x| {
        let mut mean = vec![0.0; P * P];
        // The pairs of quotient `x`: `a = x b`.
        for b in 1..P {
            let a = x * b % P;
            debug_assert_eq!(a * inverse[b] as usize % P, x);
            for c in 0..P {
                for (sum, &z) in mean[c * P..(c + 1) * P].iter_mut().zip(candidates(scores, a, b, c)) {
                    *sum += f64::from(z) / ORDER as f64;
                }
            }
        }
        mean
    })
}

/// What one value of `a` adds to the readings.
#[derive(Clone)]
struct Tally {
    squares: [f64; PARTS],
    total: f64,
    lifts: [[f64; PARTS]; 3],
    /// Over the triples trained on, each part at the answer less its mean under the model's own
    /// probabilities: how fast the training loss falls as the part grows.
    pull: [f64; PARTS],
    counts: [usize; 3],
    losses: [f64; 3],
    /// The mean score at each distance `q − s` from the answer, summed.
    clocks: [[f64; P]; 3],
    /// Right answers of: all the parts, the clock alone, all but the clock, all but `pairs`.
    right: [[usize; 4]; 3],
}

impl Tally {
    fn new() -> Self {
        Tally {
            squares: [0.0; PARTS],
            total: 0.0,
            lifts: [[0.0; PARTS]; 3],
            pull: [0.0; PARTS],
            counts: [0; 3],
            losses: [0.0; 3],
            clocks: [[0.0; P]; 3],
            right: [[0; 4]; 3],
        }
    }

    fn add(&mut self, other: &Tally) {
        let add = |sums: &mut [f64], values: &[f64]| sums.iter_mut().zip(values).for_each(|(sum, value)| *sum += value);
        add(&mut self.squares, &other.squares);
        add(&mut self.pull, &other.pull);
        add(&mut self.losses, &other.losses);
        self.total += other.total;
        for set in 0..3 {
            add(&mut self.lifts[set], &other.lifts[set]);
            add(&mut self.clocks[set], &other.clocks[set]);
            self.counts[set] += other.counts[set];
            self.right[set].iter_mut().zip(&other.right[set]).for_each(|(sum, value)| *sum += value);
        }
    }
}

/// The readings of the scores; `sets` says of each triple which of [`SETS`] it is in.
fn tally(scores: &[f32], spectrum: &Spectrum, sets: &[u8], inverse: &[u32]) -> Tally {
    let tallies = over_values(|a| {
        let mut tally = Tally::new();
        for b in 1..P {
            let x = a * inverse[b] as usize % P;
            for c in 0..P {
                let (s, set) = ((x + c) % P, usize::from(sets[index(a, b, c)]));
                let row = candidates(scores, a, b, c);
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f64> = row.iter().map(|&z| f64::from(z - top).exp()).collect();
                let sum: f64 = weights.iter().sum();
                tally.counts[set] += 1;
                tally.losses[set] += sum.ln() + f64::from(top) - f64::from(row[s]);
                // For each of the four readings, the answer's score and the best of the others.
                let (mut own, mut best) = ([0.0; 4], [f64::NEG_INFINITY; 4]);
                for (q, &z) in row.iter().enumerate() {
                    let z = f64::from(z);
                    let parts = spectrum.parts([a, b, c, x], q, z);
                    tally.total += z * z;
                    tally.clocks[set][(q + P - s) % P] += z;
                    let readings = [z, parts[CLOCK], z - parts[CLOCK], z - parts[TABLE]];
                    for part in 0..PARTS {
                        tally.squares[part] += parts[part] * parts[part];
                        if set == 0 {
                            tally.pull[part] += (f64::from(u8::from(q == s)) - weights[q] / sum) * parts[part];
                        }
                        if q == s {
                            tally.lifts[set][part] += parts[part];
                        }
                    }
                    for (reading, &value) in readings.iter().enumerate() {
                        if q == s {
                            own[reading] = value;
                        } else {
                            best[reading] = best[reading].max(value);
                        }
                    }
                }
                for reading in 0..4 {
                    tally.right[set][reading] += usize::from(own[reading] > best[reading]);
                }
            }
        }
        tally
    });
    let mut all = Tally::new();
    tallies.iter().for_each(|one| all.add(one));
    all
}

/// The power of the clock at each frequency from 1 to 48, with its mirror, as a share of `total`.
fn clock_frequencies(clock: &[f64], total: f64) -> Vec<f64> {
    (1..=FREQUENCIES)
        .map(|frequency| {
            let (mut real, mut imaginary) = (0.0, 0.0);
            for (distance, value) in clock.iter().enumerate() {
                let angle = TAU * (frequency * distance % P) as f64 / P as f64;
                real += value * angle.cos();
                imaginary += value * angle.sin();
            }
            TRIPLES as f64 * 2.0 * (real * real + imaginary * imaginary) / P as f64 / total
        })
        .collect()
}

/// The centered scores of every triple, by the BF16 recipe.
pub(crate) fn scored(cuda: &Cuda, weights: &[f32], shape: Shape, table: &[Row]) -> Result<Vec<f32>> {
    let mut recipe = Recipe::new(cuda, shape, weights, 512, WINDOWS, 1)?;
    let mut scores = vec![0f32; TRIPLES * P];
    for rows in table.chunks(WINDOWS) {
        let windows: Vec<[u32; 3]> = rows.iter().map(|&[a, b, c, _]| [a, b, c]).collect();
        for (row, logits) in rows.iter().zip(recipe.last_logits(&windows)?.chunks(P)) {
            let mean = logits.iter().map(|&z| f64::from(z)).sum::<f64>() / P as f64;
            let at = index(row[0] as usize, row[1] as usize, row[2] as usize) * P;
            scores[at..at + P].iter_mut().zip(logits).for_each(|(out, &z)| *out = (f64::from(z) - mean) as f32);
        }
    }
    Ok(scores)
}

/// At position `c`, of a sample of `table` by the FP32 engine: the mean of each write into the
/// stream over the triples of each answer, `writes[i][s · width..]`, and the root mean square of
/// what each block\x27s SiLU reads.
fn streams(cuda: &Cuda, weights: &[f32], shape: Shape, table: &[Row]) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    let mut engine = Engine::new(cuda, shape, weights, STREAM_WINDOWS)?;
    let mut writes = vec![vec![0.0; P * shape.width]; 2 * shape.layers + 1];
    let mut inputs = vec![0.0; shape.layers];
    let (mut counts, mut read) = ([0usize; P], 0);
    for rows in table.chunks(STREAM_WINDOWS).take(STREAM_PASSES) {
        engine.forward(rows)?;
        read += rows.len();
        rows.iter().for_each(|row| counts[row[3] as usize] += 1);
        let states = engine.read_last_states(rows.len())?;
        for (write, sums) in writes.iter_mut().enumerate() {
            for (window, row) in rows.iter().enumerate() {
                let range = window * shape.width..(window + 1) * shape.width;
                let sums = &mut sums[row[3] as usize * shape.width..][..shape.width];
                for (channel, (sum, value)) in sums.iter_mut().zip(&states[write][range.clone()]).enumerate() {
                    let before = if write > 0 { states[write - 1][range.start + channel] } else { 0.0 };
                    *sum += f64::from(value - before);
                }
            }
        }
        for (l, sum) in inputs.iter_mut().enumerate() {
            *sum += engine.read_last_inputs(l, rows.len())?.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>();
        }
    }
    for sums in &mut writes {
        for (sums, &count) in sums.chunks_mut(shape.width).zip(&counts) {
            sums.iter_mut().for_each(|sum| *sum /= count as f64);
        }
    }
    Ok((writes, inputs.iter().map(|sum| (sum / (read * shape.ffn) as f64).sqrt()).collect()))
}

/// Each write's share of the clock: the clock of the write alone, projected on the whole.
fn clock_writers(writes: &[Vec<f64>], rows: &[Vec<f64>], clock: &[f64], width: usize) -> Vec<f64> {
    let power: f64 = clock.iter().map(|value| value * value).sum();
    writes
        .iter()
        .map(|by_answer| {
            let mut own = vec![0.0; P];
            for s in 0..P {
                let state = &by_answer[s * width..(s + 1) * width];
                let dots: Vec<f64> =
                    rows.iter().map(|row| row.iter().zip(state).map(|(weight, value)| weight * value).sum()).collect();
                let mean = dots.iter().sum::<f64>() / P as f64;
                dots.iter().enumerate().for_each(|(q, dot)| own[(q + P - s) % P] += (dot - mean) / P as f64);
            }
            own.iter().zip(clock).map(|(own, all)| own * all).sum::<f64>() / power
        })
        .collect()
}

/// The root mean square of each group of weights: the table, then Q, K, V, Out, Up and Down of each
/// block.
fn sizes(weights: &[f32], shape: Shape) -> Value {
    let size = |from: usize, to: usize| {
        (weights[from..to].iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>() / (to - from) as f64).sqrt()
    };
    let blocks: Vec<Value> = (0..shape.layers)
        .map(|l| {
            json!({"query": size(shape.q(l), shape.k(l)), "key": size(shape.k(l), shape.v(l)),
                   "value": size(shape.v(l), shape.out(l)), "out": size(shape.out(l), shape.up(l)),
                   "up": size(shape.up(l), shape.down(l)), "down": size(shape.down(l), shape.q(l + 1)),
                   "gains": &weights[shape.gains() + l * shape.heads..][..shape.heads]})
        })
        .collect();
    json!({"table": size(0, shape.q(0)), "all": size(0, shape.gains()), "blocks": blocks})
}

/// The line of the model of `weights` at `update`.
fn read(cuda: &Cuda, weights: &[f32], shape: Shape, update: usize, table: &[Row], sets: &[u8]) -> Result<Value> {
    let (log, inverse) = (logs(), inverses());
    let scores = scored(cuda, weights, shape, table)?;
    let (writes, inputs) = streams(cuda, weights, shape, table)?;
    let spectrum = Spectrum::new(&scores, &inverse);
    let tally = tally(&scores, &spectrum, sets, &inverse);
    let total = tally.total;
    let named = |values: &[f64]| {
        NAMES.iter().zip(values).map(|(name, &value)| (name.to_string(), json!(value))).collect::<Value>()
    };
    let of_sets = |value: &dyn Fn(usize) -> Value| -> Value {
        (0..3).filter(|&set| tally.counts[set] > 0).map(|set| (SETS[set].to_string(), value(set))).collect()
    };
    let shares: Vec<f64> = tally.squares.iter().map(|square| square / total).collect();
    let quotient: f64 = shares[..=TABLE].iter().sum();
    let wide: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
    let spike = spectrum.clock[0].powi(2) * P as f64 / ORDER as f64 * TRIPLES as f64 / total;
    let best = spectrum.clock[1..].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok(json!({
        "update": update,
        "meanSquare": total / (TRIPLES * P) as f64,
        "shares": named(&shares),
        "sum": shares.iter().sum::<f64>(),
        // The ANOVA of `G` by its terms: `candidate`, `quotient`, `shift`, and the six of `xcq`.
        "anova": {"q": shares[1] / quotient, "xq": shares[2] / quotient, "cq": shares[3] / quotient,
                  "xcq": (shares[CLOCK] + shares[4..=TABLE].iter().sum::<f64>()) / quotient, "of": quotient},
        "clock": {
            "frequencies": clock_frequencies(&spectrum.clock, total),
            "spike": spike,
            "margin": spectrum.clock[0] - best,
            "writers": clock_writers(&writes, &model::rows(&wide, shape), &spectrum.clock, shape.width),
            "values": spectrum.clock,
            // The same mean over the triples of each set apart: what a hidden pair gets of the clock.
            "ofSets": of_sets(&|set| {
                let count = tally.counts[set] as f64;
                json!(tally.clocks[set].iter().map(|sum| sum / count).collect::<Vec<_>>())
            }),
        },
        "pairsByCharacter": spectrum.by_character(total, &log),
        "pairsByAdditive": spectrum.by_additive(total),
        "lifts": of_sets(&|set| {
            let count = tally.counts[set] as f64;
            named(&tally.lifts[set].iter().map(|lift| lift / count).collect::<Vec<_>>())
        }),
        "pull": named(&tally.pull.iter().map(|pull| pull / tally.counts[0] as f64).collect::<Vec<_>>()),
        "losses": of_sets(&|set| json!(tally.losses[set] / tally.counts[set] as f64)),
        "right": of_sets(&|set| {
            let share = |reading: usize| tally.right[set][reading] as f64 / tally.counts[set] as f64;
            json!({"all": share(0), "clockAlone": share(1), "withoutClock": share(2), "withoutPairs": share(3)})
        }),
        "siluInputs": inputs,
        "sizes": sizes(weights, shape),
    }))
}

pub fn spectral(args: &[String]) -> Result<()> {
    let [dir, out, updates @ ..] = args else {
        return Err("usage: spectral DIR OUT.jsonl UPDATE...".into());
    };
    let dir = Path::new(dir);
    let (shape, seed) = shape_of(dir)?;
    let data = Divide::hiding(seed, hidden_of(dir)?);
    let mut sets = vec![0u8; TRIPLES];
    let mut mark = |rows: &[Row], set: u8| {
        rows.iter().for_each(|row| sets[index(row[0] as usize, row[1] as usize, row[2] as usize)] = set);
    };
    mark(&data.held, 1);
    mark(&data.hidden, 2);
    let table: Vec<Row> = data.seen.iter().chain(&data.held).copied().collect();
    let cuda = Cuda::new()?;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    for update in updates {
        let update: usize = update.parse()?;
        let bytes = std::fs::read(dir.join(format!("weights-{update}.f32")))?;
        let weights: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&word| f32::from_le_bytes(word)).collect();
        if weights.len() != shape.parameters() {
            return Err(
                format!("weights-{update}.f32 holds {} weights, not {}", weights.len(), shape.parameters()).into()
            );
        }
        writeln!(file, "{}", read(&cuda, &weights, shape, update, &table, &sets)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shares of the scores `value(a, b, c, q)`, less their means over `q`, and their sum.
    fn shares(value: impl Fn(usize, usize, usize, usize) -> f64) -> ([f64; PARTS], Spectrum, f64) {
        let inverse = inverses();
        let mut scores = vec![0f32; TRIPLES * P];
        for a in 0..P {
            for b in 1..P {
                for c in 0..P {
                    let row: Vec<f64> = (0..P).map(|q| value(a, b, c, q)).collect();
                    let mean = row.iter().sum::<f64>() / P as f64;
                    let at = index(a, b, c) * P;
                    scores[at..at + P].iter_mut().zip(row).for_each(|(out, value)| *out = (value - mean) as f32);
                }
            }
        }
        let spectrum = Spectrum::new(&scores, &inverse);
        let tally = tally(&scores, &spectrum, &vec![0; TRIPLES], &inverse);
        (tally.squares.map(|square| square / tally.total), spectrum, tally.total)
    }

    /// A number that looks random, the same for the same `seed`.
    fn noise(seed: usize) -> f64 {
        crate::data::mix64(seed as u64) as f64 / u64::MAX as f64 - 0.5
    }

    /// The parts of scores without structure add up to all of them: every two are orthogonal.
    #[test]
    fn the_shares_add_up_to_one() {
        let inverse = inverses();
        let (shares, spectrum, total) = shares(|a, b, c, q| {
            let x = a * inverse[b] as usize % P;
            noise(((a * P + b) * P + c) * P + q)
                + noise(1 << 40 | (x * P + c) * P + q)
                + noise(2 << 40 | (a * P + q))
                + noise(3 << 40 | (b * P + q))
                + 3.0 * noise(4 << 40 | (q + 2 * P - x - c) % P)
                + noise(5 << 40 | (x * P + (q + P - c) % P))
        });
        assert!((shares.iter().sum::<f64>() - 1.0).abs() < 1e-6, "{shares:?}");
        assert!(shares.iter().all(|&share| share > 0.0), "{shares:?}");
        let by_frequency: f64 = clock_frequencies(&spectrum.clock, total).iter().sum();
        assert!((by_frequency - shares[CLOCK]).abs() < 1e-9);
        let by_character: f64 = spectrum.by_character(total, &logs()).iter().sum();
        assert!((by_character - shares[TABLE]).abs() < 1e-6, "{by_character} {}", shares[TABLE]);
        let by_additive: f64 = spectrum.by_additive(total).iter().sum();
        assert!((by_additive - shares[TABLE]).abs() < 1e-6, "{by_additive} {}", shares[TABLE]);
    }

    /// Scores made of one part land in it.
    #[test]
    fn each_part_finds_its_own() {
        let (log, inverse) = (logs(), inverses());
        let quotient = |a: usize, b: usize| a * inverse[b] as usize % P;
        let lands = |name: &str, least: f64, value: &dyn Fn(usize, usize, usize, usize) -> f64| {
            let part = NAMES.iter().position(|other| *other == name).unwrap();
            let shares = shares(value).0;
            assert!(shares[part] > least, "{name}: {shares:?}");
        };
        let wave = |phase: usize| (TAU * (phase % P) as f64 / P as f64).cos();
        lands("clock", 1.0 - 1e-9, &|a, b, c, q| wave(5 * (q + 2 * P - quotient(a, b) - c)));
        lands("candidate", 1.0 - 1e-9, &|_, _, _, q| noise(q));
        lands("quotient", 1.0 - 1e-9, &|a, b, _, q| wave(3 * quotient(a, b) + 7 * q));
        lands("shift", 1.0 - 1e-9, &|_, _, c, q| wave(3 * c + 7 * q));
        lands("answer", 1.0 - 1e-9, &|a, b, c, q| wave(3 * (quotient(a, b) + c) + 7 * q));
        lands("shiftDifference", 1.0 - 1e-9, &|a, b, c, q| wave(3 * c + 7 * (q + P - quotient(a, b))));
        lands("pairs", 1.0 - 1e-9, &|a, b, c, q| wave(3 * quotient(a, b) + 5 * c + 7 * q));
        // A Dirichlet clock: a character of (q − c) / x, where both are nonzero.
        lands("dirichlet", 0.95, &|a, b, c, q| match (quotient(a, b), (q + P - c) % P) {
            (0, _) | (_, 0) => 0.0,
            (x, y) => (TAU * (7 * (log[y] + ORDER - log[x]) % ORDER) as f64 / ORDER as f64).cos(),
        });
        // Characters of a and of b that the quotient does not make.
        let character = |value: usize, k: usize| (TAU * (k * log[value] % ORDER) as f64 / ORDER as f64).cos();
        lands("numerator", 1.0 - 1e-9, &|a, _, _, q| if a == 0 { 0.0 } else { character(a, 3) * wave(q) });
        lands("denominator", 1.0 - 1e-9, &|a, b, _, q| if a == 0 { 0.0 } else { character(b, 3) * wave(q) });
        lands("zero", 1.0 - 1e-9, &|a, b, _, q| if a == 0 { character(b, 3) * wave(q) } else { 0.0 });
        let product = |a: usize, b: usize| (TAU * ((log[a] + log[b]) % ORDER) as f64 / ORDER as f64).cos();
        lands("operands", 1.0 - 1e-9, &|a, b, _, q| if a == 0 { 0.0 } else { product(a, b) * wave(q) });
    }
}
