//! Is the clock with real weights the cheapest layer that leads at the seen pairs of a recorded split? A search.
//!
//!     certificate squares RANDOM_STARTS SEED...
//!     certificate pairs RANDOM_STARTS SEED...
//!
//! A certificate gives weights, zero or more, to the leads of seen pairs over single wrong candidates, or to their lifts.
//! If a unit with real weights gets at most `most` times its three sizes out of them, a layer that leads by `1` at the seen
//! pairs costs at least the sum of the weights over `most`. The clock costs `96 √194`.
//!
//! `squares`: the weights are on `(x, c, d)`, `d ≠ 0`, for the lead of `(x, c)` over the candidate `x + c + 2 d`. A clock is
//! at the bound only if no single wave gains by a small change, and that asks for two things. For each `d` the weights with
//! one `x`, with one `c` and with one answer `x + c` add up to `1`. And each pair has the same sum in each of the four
//! places `(x, c)`, `(x + d, c)`, `(x, c + d)`, `(x + d, c + d)` of the square of a weight. So no corner may be hidden. The
//! weights are found by iterative scaling, in rounding arithmetic.
//!
//! `pairs`: weights on the pairs, `0` at the hidden ones, with the same sum on each line.
//!
//! The clock itself leads at the seen pairs, so no certificate proves more than one clock, and one of `squares` proves
//! exactly one if no unit gets more than a wave does. The most that a unit gets is searched by taking its best left, right
//! and output factor in turn, from starts moved off each wave, from mixes of two waves, from blocks and from random ones.
//! So it is a lower bound of `most`, and nothing here is a proof.

use stays_right::task::{PRIME, hidden};

const PAIRS: usize = PRIME * PRIME;
const HIDDEN: usize = 500;

/// Numbers in a fixed order that look random (SplitMix64).
struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((value ^ (value >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A vector of size one. With `few` it has at most four numbers that are not zero.
    fn direction(&mut self, few: bool) -> Vec<f64> {
        let mut vector = vec![0.0; PRIME];
        for step in 0..if few { 4 } else { PRIME } {
            let place = if few { (self.uniform() * PRIME as f64) as usize } else { step };
            let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
            vector[place] = radius * (std::f64::consts::TAU * self.uniform()).cos();
        }
        to_size_one(&mut vector);
        vector
    }
}

fn to_size_one(vector: &mut [f64]) -> f64 {
    let size = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if size > 0.0 {
        vector.iter_mut().for_each(|value| *value /= size);
    }
    size
}

fn wave(frequency: usize, phase: f64) -> Vec<f64> {
    let turn = std::f64::consts::TAU * frequency as f64 / PRIME as f64;
    let mut vector: Vec<f64> = (0..PRIME).map(|value| (turn * value as f64 - phase).cos()).collect();
    to_size_one(&mut vector);
    vector
}

/// The frequency that most of the square of a vector of size one lies at, and the part that lies there.
fn frequency(vector: &[f64]) -> (usize, f64) {
    let part = |frequency: usize| {
        let turn = std::f64::consts::TAU * frequency as f64 / PRIME as f64;
        let along = |shift: f64| {
            let terms = vector.iter().enumerate().map(|(value, entry)| entry * (turn * value as f64 - shift).cos());
            terms.sum::<f64>()
        };
        (along(0.0).powi(2) + along(std::f64::consts::FRAC_PI_2).powi(2)) * 2.0 / PRIME as f64
    };
    (1..=PRIME / 2)
        .map(|frequency| (frequency, part(frequency)))
        .fold((0, 0.0), |most, next| if next.1 > most.1 { next } else { most })
}

/// The left, the right and the output factor of a unit.
type Unit = [Vec<f64>; 3];

/// What a certificate gives a unit, as `[x][c][candidate]` in one list.
struct Certificate {
    entries: Vec<f64>,
    sum: f64,
}

impl Certificate {
    fn row(&self, pair: usize) -> &[f64] {
        &self.entries[pair * PRIME..][..PRIME]
    }

    /// The value that a unit reaches from these factors, and its factors there.
    fn climb(&self, [mut left, mut right, mut output]: Unit) -> (f64, Unit) {
        let mut reached = 0.0;
        for _ in 0..400 {
            let written: Vec<f64> = (0..PAIRS)
                .map(|pair| self.row(pair).iter().zip(&output).map(|(entry, value)| entry * value).sum())
                .collect();
            left = (0..PRIME).map(|x| (0..PRIME).map(|c| written[x * PRIME + c] * right[c]).sum()).collect();
            to_size_one(&mut left);
            right = (0..PRIME).map(|c| (0..PRIME).map(|x| written[x * PRIME + c] * left[x]).sum()).collect();
            to_size_one(&mut right);
            output = vec![0.0; PRIME];
            for pair in 0..PAIRS {
                let factor = left[pair / PRIME] * right[pair % PRIME];
                output.iter_mut().zip(self.row(pair)).for_each(|(value, entry)| *value += factor * entry);
            }
            let now = to_size_one(&mut output);
            if (now - reached).abs() < 1e-12 {
                return (now, [left, right, output]);
            }
            reached = now;
        }
        (reached, [left, right, output])
    }

    /// Prints the most that a unit was found to get, in units of what a wave gets out of even weights, `√(97 / 2)`.
    ///
    /// The equations make each wave a point where the climb stands still, so a start at a wave says nothing. The starts near
    /// the waves are moved off them by half their size, in each factor and in a random direction.
    fn search(&self, random_starts: usize, random: &mut Random) {
        let even = (PRIME as f64 / 2.0).sqrt();
        let clock = 96.0 * 194f64.sqrt();
        let mut found = 0.0f64;
        let mut report = |name: &str, starts: &[Unit]| {
            let ends: Vec<(f64, Unit)> = starts.iter().map(|start| self.climb(start.clone())).collect();
            let most = ends.iter().map(|end| end.0).fold(0.0, f64::max);
            let least = ends.iter().map(|end| end.0).fold(f64::INFINITY, f64::min);
            let same = ends.iter().zip(starts).filter(|(end, start)| frequency(&end.1[0]).0 == frequency(&start[0]).0);
            let waves = ends.iter().filter(|end| end.1.iter().all(|factor| frequency(factor).1 > 1.0 - 1e-6)).count();
            println!(
                "  {:>4} {name:<34} end from {:.9} to {:.9}, {waves:>4} of them at a wave, {:>4} at the wave most of the start is",
                starts.len(),
                least / even,
                most / even,
                same.count()
            );
            found = found.max(most);
        };
        let mut moved = Vec::new();
        for frequency in 1..=PRIME / 2 {
            for _ in 0..4 {
                let (first, second) = (random.uniform() * 7.0, random.uniform() * 7.0);
                let mut off = |phase| {
                    let step = random.direction(false);
                    let mut factor: Vec<f64> =
                        wave(frequency, phase).iter().zip(step).map(|(value, step)| value + step / 2.0).collect();
                    to_size_one(&mut factor);
                    factor
                };
                moved.push([off(first), off(second), off(first + second)]);
            }
        }
        report("near a wave, half its size off", &moved);
        let mut mixes = Vec::new();
        for _ in 0..random_starts / 4 {
            let mut place = || 1 + (random.uniform() * (PRIME / 2) as f64) as usize;
            let frequencies = [place(), place()];
            let phases: [f64; 4] = std::array::from_fn(|_| random.uniform() * 7.0);
            let mix = |phases: [f64; 2]| {
                let (first, second) = (wave(frequencies[0], phases[0]), wave(frequencies[1], phases[1]));
                let mut factor: Vec<f64> = first.iter().zip(second).map(|(first, second)| first + second).collect();
                to_size_one(&mut factor);
                factor
            };
            mixes.push([
                mix([phases[0], phases[1]]),
                mix([phases[2], phases[3]]),
                mix([phases[0] + phases[2], phases[1] + phases[3]]),
            ]);
        }
        report("mixes of two waves", &mixes);
        let blocks: Vec<Unit> = (0..random_starts / 4)
            .map(|_| {
                let mut whole = |most: usize| (random.uniform() * most as f64) as usize;
                let (step, length) = (1 + whole(PRIME - 1), 1 + whole(PRIME - 1));
                std::array::from_fn(|_| {
                    let start = whole(PRIME);
                    let mut factor = vec![0.0; PRIME];
                    (0..length).for_each(|place| factor[(start + place * step) % PRIME] = 1.0);
                    to_size_one(&mut factor);
                    factor
                })
            })
            .collect();
        report("blocks of equal numbers", &blocks);
        let full: Vec<Unit> = (0..random_starts).map(|_| std::array::from_fn(|_| random.direction(false))).collect();
        report("random", &full);
        let few: Vec<Unit> = (0..random_starts).map(|_| std::array::from_fn(|_| random.direction(true))).collect();
        report("random, at most four numbers each", &few);
        println!("  if none gets more, they prove {:.6} clocks", self.sum / found / clock);
    }
}

/// Weights on the pairs, zero at the hidden ones, with the sum 97 on each line, by iterative scaling.
fn on_pairs(hidden: &[bool]) -> Certificate {
    let line = |family: usize, pair: usize| [pair / PRIME, pair % PRIME, (pair / PRIME + pair % PRIME) % PRIME][family];
    let mut weights: Vec<f64> = hidden.iter().map(|&hidden| if hidden { 0.0 } else { 1.0 }).collect();
    for sweep in 0..3_000 {
        let family = sweep % 3;
        let mut sums = [0.0; PRIME];
        weights.iter().enumerate().for_each(|(pair, weight)| sums[line(family, pair)] += weight);
        weights.iter_mut().enumerate().for_each(|(pair, weight)| *weight *= PRIME as f64 / sums[line(family, pair)]);
    }
    let mut entries = vec![0.0; PAIRS * PRIME];
    for (pair, weight) in weights.iter().enumerate() {
        entries[pair * PRIME..][..PRIME].iter_mut().for_each(|entry| *entry = -weight / PRIME as f64);
        entries[pair * PRIME + line(2, pair)] += weight;
    }
    Certificate { entries, sum: weights.iter().sum::<f64>() * (1.0 - 1.0 / PRIME as f64) }
}

/// The weights on squares with no hidden corner.
fn on_squares(hidden: &[bool]) -> Certificate {
    let corner = |place: usize, pair: usize, step: usize| {
        let (x, c) = (pair / PRIME, pair % PRIME);
        let moved = |value: usize, by: bool| if by { (value + step) % PRIME } else { value };
        moved(x, place % 2 == 1) * PRIME + moved(c, place >= 2)
    };
    let line = |family: usize, pair: usize| [pair / PRIME, pair % PRIME, (pair / PRIME + pair % PRIME) % PRIME][family];
    let mut weights = vec![0.0f64; PRIME * PAIRS];
    for step in 1..PRIME {
        for pair in 0..PAIRS {
            if (0..4).all(|place| !hidden[corner(place, pair, step)]) {
                weights[step * PAIRS + pair] = 1.0 / PRIME as f64;
            }
        }
    }
    let mut worst = f64::INFINITY;
    for _ in 0..500 {
        worst = 0.0f64;
        for family in 0..3 {
            for of_step in weights.as_chunks_mut::<PAIRS>().0.iter_mut().skip(1) {
                let mut sums = [0.0; PRIME];
                of_step.iter().enumerate().for_each(|(pair, weight)| sums[line(family, pair)] += weight);
                sums.iter().for_each(|sum| worst = worst.max((sum - 1.0f64).abs()));
                of_step.iter_mut().enumerate().for_each(|(pair, weight)| *weight /= sums[line(family, pair)]);
            }
        }
        let mut sums = vec![[0.0f64; PAIRS]; 4];
        for (place, sums) in sums.iter_mut().enumerate() {
            for step in 1..PRIME {
                (0..PAIRS).for_each(|pair| sums[corner(place, pair, step)] += weights[step * PAIRS + pair]);
            }
        }
        let mean = |pair: usize| sums.iter().map(|sums| sums[pair]).sum::<f64>() / 4.0;
        let gap = |pair: usize| sums.iter().map(|sums| (sums[pair] - mean(pair)).abs()).fold(0.0, f64::max);
        worst = (0..PAIRS).map(gap).fold(worst, f64::max);
        if worst < 1e-12 {
            break;
        }
        for step in 1..PRIME {
            for pair in 0..PAIRS {
                let weight = &mut weights[step * PAIRS + pair];
                if *weight > 0.0 {
                    let ratio = |place| mean(corner(place, pair, step)) / sums[place][corner(place, pair, step)];
                    *weight *= (0..4).map(ratio).product::<f64>();
                }
            }
        }
    }
    let used = || weights.iter().copied().filter(|&weight| weight > 0.0);
    let (least, largest) = (used().fold(f64::INFINITY, f64::min), used().fold(0.0, f64::max));
    println!(
        "  {} squares, weights from {:.3} to {:.3} of 1/97, the equations hold up to {worst:.0e}",
        used().count(),
        least * PRIME as f64,
        largest * PRIME as f64
    );
    let mut entries = vec![0.0; PAIRS * PRIME];
    for step in 1..PRIME {
        for pair in 0..PAIRS {
            let answer = line(2, pair);
            entries[pair * PRIME + answer] += weights[step * PAIRS + pair];
            entries[pair * PRIME + (answer + 2 * step) % PRIME] -= weights[step * PAIRS + pair];
        }
    }
    Certificate { entries, sum: weights.iter().sum() }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [kind, random_starts, seeds @ ..] = arguments.as_slice() else {
        panic!("usage: certificate squares|pairs RANDOM_STARTS SEED...");
    };
    let random_starts = random_starts.parse().expect("a number of starts");
    for seed in seeds {
        println!("seed {seed}, {kind}");
        let hidden = hidden(seed.parse().expect("a seed"), HIDDEN);
        let certificate = if kind == "pairs" { on_pairs(&hidden) } else { on_squares(&hidden) };
        certificate.search(random_starts, &mut Random(7));
    }
}
