//! The forward pass of `../capri_milli_mixed/src/model.rs` in binary64, for many `c` at once. The attention is causal, so the
//! first position depends on `a` alone and the second on `a` and `b`; only the third is computed for each triple.

use crate::task::{HALF, PRIME, Triple};

const WIDTH: usize = 128;
const HEADS: usize = 4;
const HEAD: usize = WIDTH / HEADS;
const BANDS: usize = HEAD / 2;
const LAYERS: usize = 4;
/// The questions of a pack, which go through the third position together.
pub const LANES: usize = 8;
const ROW_EPSILON: f64 = 1e-5;
const HEAD_EPSILON: f64 = 1.0 / 8_388_608.0;
/// No corrected direction of AdamW with `β = (0.9, 0.98)` is larger (`native_original_direction_ceiling`).
const LARGEST_DIRECTION: f64 = 1.7;
const DECAYED: usize = PRIME * WIDTH + LAYERS * 6 * WIDTH * WIDTH;
pub const PARAMETERS: usize = DECAYED + LAYERS * HEADS + BANDS;

pub type Lanes = [f64; LANES];
pub type Rows = Vec<Lanes>;

/// The numbers of a weight file.
pub struct Weights(pub Vec<f64>);

/// What a weight file says of the seen half.
#[derive(Clone, Copy, Default)]
pub struct Reading {
    /// The sum of the cross-entropies of the seen triples, over `log 2`.
    pub loss_in_triples: f64,
    /// The seen triples whose answer has not the strictly largest score.
    pub wrong: usize,
    pub largest_gain: f64,
    pub largest_offset: f64,
    pub largest_decayed: f64,
}

impl Weights {
    pub fn read(path: &std::path::Path) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        assert_eq!(bytes.len(), 4 * PARAMETERS, "{}: not 405,664 numbers", path.display());
        let number = |four: &[u8]| f64::from(f32::from_le_bytes([four[0], four[1], four[2], four[3]]));
        Ok(Self(bytes.chunks_exact(4).map(number).collect()))
    }

    /// The matrix `part` of a block: `0..4` are the queries, keys, values and `Out`, `4` is `Up` and `5` is `Down`.
    fn matrix(&self, block: usize, part: usize) -> &[f64] {
        let first = PRIME * WIDTH + (block * 6 + part) * WIDTH * WIDTH;
        &self.0[first..first + WIDTH * WIDTH]
    }

    fn gain(&self, block: usize, head: usize) -> f64 {
        self.0[DECAYED + block * HEADS + head]
    }

    fn largest(numbers: &[f64]) -> f64 {
        numbers.iter().fold(0.0, |largest, number| number.abs().max(largest))
    }

    /// The penalty `Σ h(x)` of the table and the matrices, `h(x) = -|x| - log(1 - decay |x|) / decay`; `0` without decay.
    pub fn penalty(&self, decay: f64) -> f64 {
        if decay == 0.0 {
            return 0.0;
        }
        self.0[..DECAYED].iter().map(|number| -number.abs() - (-decay * number.abs()).ln_1p() / decay).sum()
    }

    /// `V3.seedPenaltySpeed`: how much the penalty `Σ h` can fall while the rates of the updates add up to `1`. It is the sum
    /// of the slopes `decay |x| / (1 - decay |x|)` times `decay |x| + 1.7`.
    pub fn penalty_speed(&self, decay: f64) -> f64 {
        let scaled = self.0[..DECAYED].iter().map(|number| decay * number.abs());
        scaled.map(|scaled| scaled / (1.0 - scaled) * (scaled + LARGEST_DIRECTION)).sum()
    }
}

/// `matrix · rows`, for a matrix stored output by input.
fn apply(matrix: &[f64], rows: &[Lanes], written: &mut [Lanes]) {
    const TOGETHER: usize = 4;
    for (group, outputs) in written.chunks_exact_mut(TOGETHER).enumerate() {
        let lines: [&[f64]; TOGETHER] = std::array::from_fn(|line| {
            let first = (group * TOGETHER + line) * WIDTH;
            &matrix[first..first + WIDTH]
        });
        let mut sums = [[0.0; LANES]; TOGETHER];
        for (input, row) in rows[..WIDTH].iter().enumerate() {
            for (sum, line) in sums.iter_mut().zip(&lines) {
                let entry = line[input];
                for lane in 0..LANES {
                    sum[lane] = entry.mul_add(row[lane], sum[lane]);
                }
            }
        }
        outputs.copy_from_slice(&sums);
    }
}

fn normalize(rows: &mut [Lanes], epsilon: f64) {
    let mut squares = [0.0; LANES];
    for row in rows.iter() {
        for lane in 0..LANES {
            squares[lane] = row[lane].mul_add(row[lane], squares[lane]);
        }
    }
    let scale = squares.map(|square| (square / rows.len() as f64 + epsilon).sqrt().recip());
    for row in rows {
        for lane in 0..LANES {
            row[lane] *= scale[lane];
        }
    }
}

fn add_scaled(stream: &mut [Lanes], write: &[Lanes]) {
    let scale = 1.0 / (2.0 * LAYERS as f64).sqrt();
    for (row, addition) in stream.iter_mut().zip(write) {
        for lane in 0..LANES {
            row[lane] = scale.mul_add(addition[lane], row[lane]);
        }
    }
}

/// The normalized and turned keys and the values of one position in each block, the same in all lanes.
#[derive(Clone)]
pub struct Seen {
    keys: Vec<Rows>,
    values: Vec<Rows>,
}

/// A checkpoint with its normalized table and its turns.
pub struct Network<'a> {
    weights: &'a Weights,
    table: Vec<Vec<f64>>,
    turns: Vec<Vec<(f64, f64)>>,
}

impl<'a> Network<'a> {
    pub fn new(weights: &'a Weights) -> Self {
        let table = (0..PRIME)
            .map(|token| {
                let row = &weights.0[token * WIDTH..(token + 1) * WIDTH];
                let square = row.iter().map(|number| number * number).sum::<f64>() / WIDTH as f64;
                row.iter().map(|number| number / (square + ROW_EPSILON).sqrt()).collect()
            })
            .collect();
        let offsets = &weights.0[DECAYED + LAYERS * HEADS..];
        let turns = (0..3)
            .map(|position| {
                let angle = |band: usize| {
                    position as f64 * 10_000f64.powf(-2.0 * band as f64 / HEAD as f64) * offsets[band].exp()
                };
                (0..BANDS).map(|band| angle(band).sin_cos()).collect()
            })
            .collect();
        Self { weights, table, turns }
    }

    fn turned(&self, block: usize, part: usize, position: usize, stream: &[Lanes]) -> Rows {
        let mut projected = vec![[0.0; LANES]; WIDTH];
        apply(self.weights.matrix(block, part), stream, &mut projected);
        for head in projected.chunks_exact_mut(HEAD) {
            normalize(head, HEAD_EPSILON);
            let (first, second) = head.split_at_mut(BANDS);
            for ((left, right), &(sine, cosine)) in first.iter_mut().zip(second).zip(&self.turns[position]) {
                for lane in 0..LANES {
                    let (old_left, old_right) = (left[lane], right[lane]);
                    left[lane] = old_left * cosine - old_right * sine;
                    right[lane] = old_right * cosine + old_left * sine;
                }
            }
        }
        projected
    }

    /// The last stream of a position whose tokens are `tokens`, after the positions `before`, and what later ones see of it.
    pub fn position(&self, tokens: &[usize; LANES], before: &[&Seen]) -> (Rows, Seen) {
        let position = before.len();
        let mut stream: Rows =
            (0..WIDTH).map(|channel| std::array::from_fn(|lane| self.table[tokens[lane]][channel])).collect();
        let mut own = Seen { keys: Vec::new(), values: Vec::new() };
        let mut write = vec![[0.0; LANES]; WIDTH];
        let mut units = vec![[0.0; LANES]; WIDTH];
        for block in 0..LAYERS {
            let queries = self.turned(block, 0, position, &stream);
            own.keys.push(self.turned(block, 1, position, &stream));
            let mut values = vec![[0.0; LANES]; WIDTH];
            apply(self.weights.matrix(block, 2), &stream, &mut values);
            own.values.push(values);
            let visible: Vec<&Seen> = before.iter().copied().chain([&own]).collect();
            let mut mixed = vec![[0.0; LANES]; WIDTH];
            for head in 0..HEADS {
                let channels = head * HEAD..(head + 1) * HEAD;
                let factor = self.weights.gain(block, head) * (position as f64 + std::f64::consts::E).ln()
                    / (HEAD as f64).sqrt();
                let mut shares: Vec<Lanes> = visible
                    .iter()
                    .map(|seen| {
                        let mut score = [0.0; LANES];
                        for channel in channels.clone() {
                            for lane in 0..LANES {
                                score[lane] += queries[channel][lane] * seen.keys[block][channel][lane];
                            }
                        }
                        score.map(|sum| sum * factor)
                    })
                    .collect();
                for lane in 0..LANES {
                    let top = shares.iter().map(|share| share[lane]).fold(f64::NEG_INFINITY, f64::max);
                    shares.iter_mut().for_each(|share| share[lane] = (share[lane] - top).exp());
                    let total: f64 = shares.iter().map(|share| share[lane]).sum();
                    shares.iter_mut().for_each(|share| share[lane] /= total);
                }
                for (share, seen) in shares.iter().zip(&visible) {
                    for channel in channels.clone() {
                        for lane in 0..LANES {
                            mixed[channel][lane] += share[lane] * seen.values[block][channel][lane];
                        }
                    }
                }
            }
            apply(self.weights.matrix(block, 3), &mixed, &mut write);
            normalize(&mut write, ROW_EPSILON);
            add_scaled(&mut stream, &write);
            apply(self.weights.matrix(block, 4), &stream, &mut units);
            units.iter_mut().for_each(|unit| *unit = unit.map(|input| input / (1.0 + (-input).exp())));
            apply(self.weights.matrix(block, 5), &units, &mut write);
            normalize(&mut write, ROW_EPSILON);
            add_scaled(&mut stream, &write);
        }
        (stream, own)
    }

    /// The 97 scores at the last position of up to eight questions `(a, b, c)` with the same `a` and `b`.
    pub fn scores(&self, summands: &[usize; LANES], before: &[&Seen]) -> Vec<Lanes> {
        let (stream, _) = self.position(summands, before);
        let score = |row: &Vec<f64>| {
            let mut sum = [0.0; LANES];
            for (entry, channel) in row.iter().zip(&stream) {
                for lane in 0..LANES {
                    sum[lane] = entry.mul_add(channel[lane], sum[lane]);
                }
            }
            sum
        };
        self.table.iter().map(score).collect()
    }

    /// The seen triples of the numerators `numerators`: the sum of their cross-entropies and how many are wrong.
    fn numerators(&self, triples: &[Vec<(usize, usize)>], numerators: impl Iterator<Item = usize>) -> (f64, usize) {
        let (mut total, mut wrong) = (0.0, 0);
        for numerator in numerators {
            let (_, first) = self.position(&[numerator; LANES], &[]);
            for denominator in 1..PRIME {
                let (_, second) = self.position(&[denominator; LANES], &[&first]);
                for pack in triples[numerator * PRIME + denominator].chunks(LANES) {
                    let summands = std::array::from_fn(|lane| pack.get(lane).unwrap_or(&pack[0]).0);
                    let scores = self.scores(&summands, &[&first, &second]);
                    for (lane, &(_, answer)) in pack.iter().enumerate() {
                        let right = scores[answer][lane];
                        let others = || (0..PRIME).filter(|&class| class != answer).map(|class| scores[class][lane]);
                        wrong += usize::from(others().any(|score| score >= right));
                        // `log (1 + Σ exp (other - right))`, which keeps its digits when it is small.
                        let top = others().fold(f64::NEG_INFINITY, f64::max) - right;
                        let odds: f64 = others().map(|score| (score - right - top).exp()).sum();
                        total += if top > 0.0 { top + ((-top).exp() + odds).ln() } else { (top.exp() * odds).ln_1p() };
                    }
                }
            }
        }
        (total, wrong)
    }

    /// The loss on the seen half and the largest numbers of the file, on `threads` threads, with only every `every`-th
    /// numerator. A cross-entropy is never negative, so the sums are then lower bounds.
    pub fn reading(&self, triples: &[Vec<(usize, usize)>], threads: usize, every: usize) -> Reading {
        let parts: Vec<(f64, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|thread| {
                    let numerators = (0..PRIME).step_by(every).skip(thread).step_by(threads);
                    scope.spawn(move || self.numerators(triples, numerators))
                })
                .collect();
            handles.into_iter().map(|handle| handle.join().expect("a thread stopped")).collect()
        });
        Reading {
            loss_in_triples: parts.iter().map(|part| part.0).sum::<f64>() / std::f64::consts::LN_2,
            wrong: parts.iter().map(|part| part.1).sum(),
            largest_gain: Weights::largest(&self.weights.0[DECAYED..DECAYED + LAYERS * HEADS]),
            largest_offset: Weights::largest(&self.weights.0[DECAYED + LAYERS * HEADS..]),
            largest_decayed: Weights::largest(&self.weights.0[..DECAYED]),
        }
    }
}

/// The seen triples by `a` and `b`, each as `c` and its answer.
pub fn by_quotient(triples: &[Triple]) -> Vec<Vec<(usize, usize)>> {
    assert_eq!(triples.len(), HALF);
    let mut sorted = vec![Vec::new(); PRIME * PRIME];
    for &[numerator, denominator, summand, answer] in triples {
        sorted[numerator * PRIME + denominator].push((summand, answer));
    }
    sorted
}
