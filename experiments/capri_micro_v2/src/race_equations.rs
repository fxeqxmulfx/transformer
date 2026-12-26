//! The equations of the race of the frequencies (`waves/equations.md`): the drives of the 48
//! multiplicative frequencies, their gradient, the true gradient of a one-block network to hold them
//! against, and a run of the closed equations from the weights of a checkpoint.
//!
//! The rows of the units are `r_t = c + Re Σ_k e_k ω^{kt}` over the discrete log `t`. Unit `i` reads
//! `û = U_i·e_k` and `v̂ = U_i·J e_k` and writes `ŵ = D_i·e_k`, and the drive of `k` is
//! `S_k = Re Σ_i û conj(v̂ ŵ) / 8`.

use crate::data::{P, Row, Split};
use crate::engine::State;
use crate::model::{self, Shape};
use crate::spectrum::discrete_log;
use std::f64::consts::TAU;

mod late;
mod start;

const ORDER: usize = P - 1;
pub const WAVES: usize = ORDER / 2;
/// The paths through which the cells pull: `⟨r_a, r_q⟩`, `⟨J r_b, r_q⟩`, the block through the odd and
/// through the even part of the activation at a fixed scale, and the block's scale `s`.
pub const PATHS: usize = 5;

/// `target += factor · source`.
fn add(target: &mut [f64], factor: f64, source: &[f64]) {
    target.iter_mut().zip(source).for_each(|(sum, value)| *sum += factor * value);
}

fn product(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(first, second)| first * second).sum()
}

/// The weights with one row for each number, for each unit's reading and for each unit's writing.
#[derive(Clone, Debug)]
pub struct Weights {
    pub width: usize,
    pub table: Vec<f64>,
    pub up: Vec<f64>,
    pub down: Vec<f64>,
}

impl Weights {
    pub fn of(params: &[f32], shape: Shape) -> Self {
        let Shape { width, hidden, .. } = shape;
        let value = |place: usize| f64::from(params[place]);
        Self {
            width,
            table: (0..P * width).map(value).collect(),
            up: (0..hidden * width).map(|at| value(shape.up(0) + (at % width) * hidden + at / width)).collect(),
            down: (0..hidden * width).map(|at| value(shape.down(0) + at)).collect(),
        }
    }

    /// The weights in the layout of a checkpoint.
    pub fn params(&self) -> Vec<f32> {
        let hidden = self.up.len() / self.width;
        let up = (0..self.up.len()).map(|at| self.up[at % hidden * self.width + at / hidden]);
        self.table.iter().copied().chain(up).chain(self.down.iter().copied()).map(|value| value as f32).collect()
    }

    pub fn zeros(&self) -> Self {
        let empty = |part: &Vec<f64>| vec![0.0; part.len()];
        Self { width: self.width, table: empty(&self.table), up: empty(&self.up), down: empty(&self.down) }
    }

    pub fn parts(&self) -> [&[f64]; 3] {
        [&self.table, &self.up, &self.down]
    }

    pub fn parts_mut(&mut self) -> [&mut Vec<f64>; 3] {
        [&mut self.table, &mut self.up, &mut self.down]
    }

    pub fn dot(&self, other: &Self) -> f64 {
        self.parts().iter().zip(other.parts()).map(|(first, second)| product(first, second)).sum()
    }

    pub fn accumulate(&mut self, factor: f64, other: &Self) {
        self.parts_mut().into_iter().zip(other.parts()).for_each(|(sum, part)| add(sum, factor, part));
    }

    /// The normalized rows and the root mean square of each row before.
    fn rows(&self) -> (Vec<f64>, Vec<f64>) {
        let scales: Vec<f64> = self
            .table
            .chunks(self.width)
            .map(|row| (product(row, row) / self.width as f64 + model::RMS_EPS).sqrt())
            .collect();
        let rows = self.table.iter().enumerate().map(|(place, value)| value / scales[place / self.width]).collect();
        (rows, scales)
    }
}

/// Turns a gradient in the normalized rows into one in the table.
fn through_the_norm(gradient: &mut [f64], rows: &[f64], scales: &[f64], width: usize) {
    for ((gradient, row), scale) in gradient.chunks_mut(width).zip(rows.chunks(width)).zip(scales) {
        let along = product(gradient, row) / width as f64;
        gradient.iter_mut().zip(row).for_each(|(value, part)| *value = (*value - along * part) / scale);
    }
}

/// `x J` for each row `x`, so that `(x J)·y = x·(J y)`.
fn turned(rows: &[f64]) -> Vec<f64> {
    rows.chunks(2).flat_map(|pair| [pair[1], -pair[0]]).collect()
}

/// The waves of time `0..96` and the numbers they stand for.
pub struct Clock {
    /// `cos(2π k t / 96)` and `sin`, by `t`, then by `k = 1..=48`.
    circle: [Vec<f64>; 2],
    /// The number whose discrete log is each of `0..96`, and the log of each number.
    numbers: Vec<usize>,
    log: Vec<usize>,
}

impl Clock {
    pub fn new() -> Self {
        let angles: Vec<f64> = (0..ORDER)
            .flat_map(|time| (1..=WAVES).map(move |wave| TAU * ((time * wave) % ORDER) as f64 / ORDER as f64))
            .collect();
        let circle =
            [angles.iter().map(|angle| angle.cos()).collect(), angles.iter().map(|angle| angle.sin()).collect()];
        let (_, log) = discrete_log();
        let mut numbers = vec![0; ORDER];
        (1..P).for_each(|number| numbers[log[number]] = number);
        Self { circle, numbers, log }
    }
}

/// The share of a coefficient of the wave `k = place + 1`: 48 is its own conjugate.
fn weight(place: usize) -> f64 {
    let conjugates = if place + 1 == WAVES { 1.0 } else { 2.0 };
    conjugates / ORDER as f64
}

/// `e_k` of 97 rows, for `k = 1..=48`: the real parts, then the imaginary ones, one row of channels each.
fn waves_of(rows: &[f64], width: usize, clock: &Clock) -> [Vec<f64>; 2] {
    let mut waves = [vec![0.0; WAVES * width], vec![0.0; WAVES * width]];
    for (time, &number) in clock.numbers.iter().enumerate() {
        let row = &rows[number * width..][..width];
        for place in 0..WAVES {
            let at = time * WAVES + place;
            add(&mut waves[0][place * width..][..width], weight(place) * clock.circle[0][at], row);
            add(&mut waves[1][place * width..][..width], -weight(place) * clock.circle[1][at], row);
        }
    }
    waves
}

/// The waves of the rows and the drives.
pub struct Waves {
    /// `e_k` for `k = 1..=48`: the real parts, then the imaginary ones, one row of channels each.
    waves: [Vec<f64>; 2],
    /// `û`, `v̂`, `ŵ`: real and imaginary parts, by unit, then by frequency.
    amplitudes: [[Vec<f64>; 2]; 3],
    rows: Vec<f64>,
    scales: Vec<f64>,
    /// `V = U J`.
    turned: Vec<f64>,
    pub drives: Vec<f64>,
}

impl Waves {
    pub fn of(weights: &Weights, clock: &Clock) -> Self {
        let width = weights.width;
        let (rows, scales) = weights.rows();
        let waves = waves_of(&rows, width, clock);
        let turned = turned(&weights.up);
        let read = |units: &[f64]| -> [Vec<f64>; 2] {
            [0, 1].map(|part| {
                let mut columns = vec![0.0; WAVES * width];
                for (place, value) in waves[part].iter().enumerate() {
                    columns[(place % width) * WAVES + place / width] = *value;
                }
                let mut out = vec![0.0; units.len() / width * WAVES];
                for (unit, out) in units.chunks(width).zip(out.chunks_mut(WAVES)) {
                    unit.iter().zip(columns.chunks(WAVES)).for_each(|(&value, column)| add(out, value, column));
                }
                out
            })
        };
        let amplitudes = [read(&weights.up), read(&turned), read(&weights.down)];
        let mut drives = vec![0.0; WAVES];
        for place in 0..amplitudes[0][0].len() {
            let [u, v, w] = [0, 1, 2].map(|role| (amplitudes[role][0][place], amplitudes[role][1][place]));
            let read = (v.0 * w.0 - v.1 * w.1, v.0 * w.1 + v.1 * w.0);
            drives[place % WAVES] += (u.0 * read.0 + u.1 * read.1) / 8.0;
        }
        Self { waves, amplitudes, rows, scales, turned, drives }
    }

    /// The share of each frequency in the power of the units' rows.
    pub fn shares(&self, width: usize) -> Vec<f64> {
        (0..WAVES)
            .map(|place| {
                let part = |part: usize| self.waves[part][place * width..][..width].iter().map(|x| x * x).sum::<f64>();
                (part(0) + part(1)) / (if place + 1 == WAVES { 1.0 } else { 2.0 } * width as f64)
            })
            .collect()
    }

    /// The slopes of `Σ_k pull_k S_k` in `û`, `v̂` and `ŵ`.
    fn slopes(&self, pull: &[f64]) -> [[Vec<f64>; 2]; 3] {
        let count = self.amplitudes[0][0].len();
        let mut slopes = [0, 1, 2].map(|_| [vec![0.0; count], vec![0.0; count]]);
        for place in 0..count {
            let factor = pull[place % WAVES] / 8.0;
            if factor == 0.0 {
                continue;
            }
            let [u, v, w] = [0, 1, 2].map(|role| (self.amplitudes[role][0][place], self.amplitudes[role][1][place]));
            let of = [
                (v.0 * w.0 - v.1 * w.1, v.0 * w.1 + v.1 * w.0),
                (u.0 * w.0 + u.1 * w.1, u.1 * w.0 - u.0 * w.1),
                (u.0 * v.0 + u.1 * v.1, u.1 * v.0 - u.0 * v.1),
            ];
            for (slope, (real, imaginary)) in slopes.iter_mut().zip(of) {
                slope[0][place] = factor * real;
                slope[1][place] = factor * imaginary;
            }
        }
        slopes
    }

    /// `|∇S_k|²` for every `k`, but for the part of the table's gradient along its own rows, which the norm
    /// takes away.
    fn squares(&self, weights: &Weights) -> Vec<f64> {
        let width = weights.width;
        let slopes = self.slopes(&[1.0; WAVES]);
        let units = [&weights.up, &self.turned, &weights.down];
        let scale = self.scales[1..].iter().map(|scale| scale * scale).sum::<f64>() / ORDER as f64;
        (0..WAVES)
            .map(|place| {
                let waves = [0, 1].map(|part| &self.waves[part][place * width..][..width]);
                let turned =
                    waves.map(|wave| -> Vec<f64> { wave.chunks(2).flat_map(|pair| [-pair[1], pair[0]]).collect() });
                let mut back = [vec![0.0; width], vec![0.0; width]];
                let mut square = 0.0;
                for unit in 0..weights.up.len() / width {
                    let at = unit * WAVES + place;
                    let (mut reading, mut writing) = (vec![0.0; width], vec![0.0; width]);
                    for part in 0..2 {
                        add(&mut reading, slopes[0][part][at], waves[part]);
                        add(&mut reading, slopes[1][part][at], &turned[part]);
                        add(&mut writing, slopes[2][part][at], waves[part]);
                        for role in 0..3 {
                            add(&mut back[part], slopes[role][part][at], &units[role][unit * width..][..width]);
                        }
                    }
                    square += product(&reading, &reading) + product(&writing, &writing);
                }
                square + weight(place) * (product(&back[0], &back[0]) + product(&back[1], &back[1])) / scale
            })
            .collect()
    }

    /// The gradient of `Σ_k pull_k S_k` in the weights.
    pub fn gradient(&self, weights: &Weights, pull: &[f64], clock: &Clock) -> Weights {
        let width = weights.width;
        let slopes = self.slopes(pull);
        let units = [&weights.up, &self.turned, &weights.down];
        let mut unit_gradients = [0, 1, 2].map(|_| vec![0.0; weights.up.len()]);
        let mut wave_gradients = [vec![0.0; WAVES * width], vec![0.0; WAVES * width]];
        for role in 0..3 {
            for part in 0..2 {
                for (place, &slope) in slopes[role][part].iter().enumerate() {
                    if slope != 0.0 {
                        let (unit, wave) = (place / WAVES * width, place % WAVES * width);
                        add(&mut unit_gradients[role][unit..][..width], slope, &self.waves[part][wave..][..width]);
                        add(&mut wave_gradients[part][wave..][..width], slope, &units[role][unit..][..width]);
                    }
                }
            }
        }
        let [mut up, through_turn, down] = unit_gradients;
        // The gradient in `V = U J` goes back by the inverse turn.
        for (pair, back) in up.chunks_mut(2).zip(through_turn.chunks(2)) {
            pair[0] -= back[1];
            pair[1] += back[0];
        }
        let mut table = vec![0.0; P * width];
        for (time, &number) in clock.numbers.iter().enumerate() {
            let row = &mut table[number * width..][..width];
            for place in 0..WAVES {
                let at = time * WAVES + place;
                add(row, weight(place) * clock.circle[0][at], &wave_gradients[0][place * width..][..width]);
                add(row, -weight(place) * clock.circle[1][at], &wave_gradients[1][place * width..][..width]);
            }
        }
        through_the_norm(&mut table, &self.rows, &self.scales, width);
        Weights { width, table, up, down }
    }
}

/// What the cells pull the weights by.
pub struct Pull {
    /// Minus the gradient of the mean cross-entropy, by path: they add up to it.
    pub paths: [Weights; PATHS],
    /// `q_k`: the slope of minus the loss in the amplitude of the clock, `(g/s) cos k(α−β−γ)`.
    pub clock: Vec<f64>,
    pub loss: f64,
    pub right: usize,
    /// The mean of `g / s`.
    pub gain: f64,
}

impl Pull {
    pub fn gradient(&self) -> Weights {
        let mut sum = self.paths[0].zeros();
        self.paths.iter().for_each(|path| sum.accumulate(1.0, path));
        sum
    }
}

/// `f'`, and the slope of its odd part.
fn slopes(shape: Shape, value: f64) -> (f64, f64) {
    let gate = 1.0 / (1.0 + (-value).exp());
    let (line, slope) = match shape.bound {
        Some(bound) => (model::bounded(shape.bound, value), 1.0 - (value / bound).tanh().powi(2)),
        None => (value, 1.0),
    };
    (slope * gate + line * gate * (1.0 - gate), slope / 2.0)
}

/// The true pull of `cells`, in binary64.
pub fn pull(weights: &Weights, shape: Shape, cells: &[Row], clock: &Clock) -> Pull {
    let width = weights.width;
    let hidden = weights.up.len() / width;
    let (rows, scales) = weights.rows();
    let columns = |matrix: &[f64]| -> Vec<f64> {
        let count = matrix.len() / width;
        (0..matrix.len()).map(|place| matrix[(place % count) * width + place / count]).collect()
    };
    let (up_columns, row_columns, down_columns) = (columns(&weights.up), columns(&rows), columns(&weights.down));
    let gain = shape.gain();
    let mut paths = [0; PATHS].map(|_| weights.zeros());
    let mut slopes_of_waves = vec![0.0; WAVES];
    let (mut loss, mut right, mut gains) = (0.0, 0, 0.0);
    let times = |matrix: &[f64], vector: &[f64], count: usize| -> Vec<f64> {
        let mut out = vec![0.0; count];
        vector.iter().zip(matrix.chunks(count)).for_each(|(&value, column)| add(&mut out, value, column));
        out
    };
    let weighted = |values: &[f64], factor: f64, matrix: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; width];
        values.iter().zip(matrix.chunks(width)).for_each(|(&value, row)| add(&mut out, factor * value, row));
        out
    };
    let spread = |matrix: &mut [f64], values: &[f64], row: &[f64]| {
        values.iter().zip(matrix.chunks_mut(width)).for_each(|(&value, target)| add(target, value, row));
    };
    for &[numerator, divisor, answer] in cells {
        let [numerator, divisor, answer] = [numerator, divisor, answer].map(|value| value as usize);
        let (first, second) = (&rows[numerator * width..][..width], &rows[divisor * width..][..width]);
        let second: Vec<f64> = second.chunks(2).flat_map(|pair| [-pair[1], pair[0]]).collect();
        let input: Vec<f64> = first.iter().zip(&second).map(|(first, second)| first + second).collect();
        let sums = times(&up_columns, &input, hidden);
        let active: Vec<f64> = sums.iter().map(|&sum| shape.activate(sum)).collect();
        let mut write = weighted(&active, 1.0, &weights.down);
        let scale = (product(&write, &write) / width as f64 + model::RMS_EPS).sqrt();
        write.iter_mut().for_each(|value| *value /= scale);
        gains += gain / scale;
        let mut state = input.clone();
        add(&mut state, gain, &write);
        let logits = times(&row_columns, &state, P);
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let powers: Vec<f64> = logits.iter().map(|logit| (logit - top).exp()).collect();
        let total: f64 = powers.iter().sum();
        loss += top - logits[answer] + total.ln();
        right +=
            usize::from(logits.iter().enumerate().all(|(other, logit)| other == answer || *logit < logits[answer]));
        let mut rest: Vec<f64> = powers.iter().map(|power| -power / total).collect();
        rest[answer] += 1.0;
        if numerator != 0 {
            for candidate in 1..P {
                let time = (clock.log[numerator] + 2 * ORDER - clock.log[divisor] - clock.log[candidate]) % ORDER;
                add(&mut slopes_of_waves, gain / scale * rest[candidate], &clock.circle[0][time * WAVES..][..WAVES]);
            }
        }
        // The path past the block, `⟨x₀, r_q⟩`, in its two terms.
        let back = weighted(&rest, 1.0, &rows);
        spread(&mut paths[0].table, &rest, first);
        spread(&mut paths[1].table, &rest, &second);
        add(&mut paths[0].table[numerator * width..][..width], 1.0, &back);
        add(&mut paths[1].table[divisor * width..][..width], 1.0, &turned(&back));
        // The block, `dw = g (dy − y (y·dy) / W) / s`: the first term at a fixed scale, the second the scale's.
        let along = product(&back, &write) / width as f64;
        let through: Vec<f64> = back.iter().map(|value| gain * value / scale).collect();
        let shrink: Vec<f64> = write.iter().map(|value| -gain * along * value / scale).collect();
        let whole: Vec<(f64, f64)> = sums.iter().map(|&sum| slopes(shape, sum)).collect();
        let odd: Vec<f64> = sums.iter().map(|&sum| model::bounded(shape.bound, sum) / 2.0).collect();
        let even: Vec<f64> = active.iter().zip(&odd).map(|(whole, odd)| whole - odd).collect();
        let odd_slopes: Vec<f64> = whole.iter().map(|slope| slope.1).collect();
        let even_slopes: Vec<f64> = whole.iter().map(|slope| slope.0 - slope.1).collect();
        let slopes: Vec<f64> = whole.iter().map(|slope| slope.0).collect();
        for (path, dwrite, values, slopes) in
            [(2, &through, &odd, &odd_slopes), (3, &through, &even, &even_slopes), (4, &shrink, &active, &slopes)]
        {
            let gradient = &mut paths[path];
            if path < 4 {
                let part = weighted(values, gain / scale, &weights.down);
                spread(&mut gradient.table, &rest, &part);
            }
            spread(&mut gradient.down, values, dwrite);
            let mut before = times(&down_columns, dwrite, hidden);
            before.iter_mut().zip(slopes).for_each(|(value, slope)| *value *= slope);
            spread(&mut gradient.up, &before, &input);
            let back = weighted(&before, 1.0, &weights.up);
            add(&mut gradient.table[numerator * width..][..width], 1.0, &back);
            add(&mut gradient.table[divisor * width..][..width], 1.0, &turned(&back));
        }
    }
    let count = cells.len() as f64;
    for path in &mut paths {
        through_the_norm(&mut path.table, &rows, &scales, width);
        path.parts_mut().into_iter().flatten().for_each(|value| *value /= count);
    }
    slopes_of_waves.iter_mut().for_each(|value| *value /= count);
    // The waves of 48 are signs: `u v w / 2` is not halved twice in their mean (`waves.rs`).
    slopes_of_waves[WAVES - 1] *= 4.0;
    Pull { paths, clock: slopes_of_waves, loss: loss / count, right, gain: gains / count }
}

/// The seed in the name of a run, which is the seed of its split.
pub fn seed_of(run: &str) -> Option<u32> {
    run.split('-').find_map(|part| part.strip_prefix('s')?.parse().ok())
}

pub const PULL_HEADER: &str = "seed,epoch,frequency,drive,share,clock,square,foretold,true,adamw,past_numerator,past_divisor,odd,even,scale,heldout_true,true_table,true_up,true_down";

/// For each frequency of a checkpoint: its drive, its share of the rows, `q_k` and `|∇S_k|²`; then, along
/// `∇S_k` and over `|∇S_k|²`, the diagonal pull foretold by `q` and the true pull of the training half;
/// the velocity of AdamW at that moment over its rate along `∇S_k` (not divided); the true pull by path
/// (`PATHS`), and that of the other half. The second value is for people.
pub fn pull_rows(run: &str, epoch: usize, state: &State, shape: Shape) -> (Vec<String>, String) {
    let clock = Clock::new();
    let weights = Weights::of(&state.params, shape);
    let seed = seed_of(run).expect("a seed");
    let split = Split::new(seed);
    let truth = pull(&weights, shape, &split.train, &clock);
    let heldout = pull(&weights, shape, &split.heldout, &clock);
    let (gradient, hidden_gradient) = (truth.gradient(), heldout.gradient());
    let waves = Waves::of(&weights, &clock);
    let shares = waves.shares(shape.width);
    let diagonal = waves.gradient(&weights, &truth.clock, &clock);
    let velocity = velocity(state, shape);
    let mut out = Vec::new();
    for place in 0..WAVES {
        let mut alone = vec![0.0; WAVES];
        alone[place] = 1.0;
        let slope = waves.gradient(&weights, &alone, &clock);
        let square = slope.dot(&slope);
        let mut values = vec![
            waves.drives[place],
            shares[place],
            truth.clock[place],
            square,
            diagonal.dot(&slope) / square,
            gradient.dot(&slope) / square,
            velocity.dot(&slope),
        ];
        values.extend(truth.paths.iter().map(|path| path.dot(&slope) / square));
        values.push(hidden_gradient.dot(&slope) / square);
        values.extend(gradient.parts().iter().zip(slope.parts()).map(|(pull, slope)| product(pull, slope)));
        let values: Vec<String> = values.iter().map(|value| format!("{value:.6e}")).collect();
        out.push(format!("{seed},{epoch},{},{}", place + 1, values.join(",")));
    }
    let cosine = gradient.dot(&diagonal) / (gradient.dot(&gradient) * diagonal.dot(&diagonal)).sqrt();
    let speed = (velocity.dot(&velocity) / state.params.len() as f64).sqrt();
    let text = format!(
        "{seed} {epoch}: loss {:.4}, right {}, held out {}, cosine with the diagonal pull {cosine:.4}, speed {speed:.4}",
        truth.loss, truth.right, heldout.right
    );
    (out, text)
}

/// AdamW's step over its rate, without the decay: `m̂ / √v̂`, in the layout of `Weights`.
fn velocity(state: &State, shape: Shape) -> Weights {
    let steps = state.step as i32;
    let (first, second) = (1.0 - 0.9f64.powi(steps), 1.0 - 0.98f64.powi(steps));
    let step = |(&moment, &variance): (&f32, &f32)| {
        let root = (f64::from(variance) / second).sqrt() + 1e-8;
        if steps == 0 { 0.0 } else { (-f64::from(moment) / first / root) as f32 }
    };
    let steps: Vec<f32> = state.moments.iter().zip(&state.variances).map(step).collect();
    Weights::of(&steps, shape)
}

/// What the closed run takes from other networks: means over the frequencies, functions of the epoch.
#[derive(Clone, Copy, Debug, Default)]
pub struct Order {
    pub epoch: f64,
    /// The mean of `q_k`, and the part of the diagonal pull that the even part of `f` gives.
    pub clock: f64,
    pub survival: f64,
    /// The median of `1 / √v̂` over the rows of the units, `Up` and `Down`. (Not the mean: the row of 0 has
    /// next to no gradient, and its inverse roots would be all of it.)
    pub roots: [f64; 3],
    /// The root mean square of the raw rows of the units, and the share of their constant.
    pub size: f64,
    pub constant: f64,
    /// `g / s`, the mean over the training half.
    pub gain: f64,
    /// `Λ`: what all paths but the even part of `f` take from the drives, over the drives.
    pub cost: f64,
}

impl Order {
    fn values(&self) -> [f64; 10] {
        let [table, up, down] = self.roots;
        [self.epoch, self.clock, self.survival, table, up, down, self.size, self.constant, self.gain, self.cost]
    }

    fn of(values: [f64; 10]) -> Self {
        let [epoch, clock, survival, table, up, down, size, constant, gain, cost] = values;
        Self { epoch, clock, survival, roots: [table, up, down], size, constant, gain, cost }
    }

    /// Between two epochs of a list in the order of time; logarithms of all but the epoch.
    fn at(list: &[Self], epoch: f64) -> Self {
        let next = list.iter().position(|order| order.epoch >= epoch).unwrap_or(list.len() - 1).max(1);
        let (before, after) = (&list[next - 1], &list[next]);
        let part = ((epoch - before.epoch) / (after.epoch - before.epoch)).clamp(0.0, 1.0);
        let (before, after) = (before.values(), after.values());
        let mut out = [epoch; 10];
        for place in 1..10 {
            out[place] = (before[place].max(1e-12).ln() * (1.0 - part) + after[place].max(1e-12).ln() * part).exp();
        }
        Self::of(out)
    }
}

pub const ORDER_HEADER: &str =
    "seed,epoch,clock,survival,root_table,root_up,root_down,size,constant,gain,cost,gaussian";

/// One line of `Order` for a checkpoint; the last column is `2 E f''(h)` for a Gaussian `h` of the
/// variance of the units' sums. The second value is the correlation, over the frequencies, of the measured
/// `q_k` with the one computed from the drives by `shared_pull`.
fn order_row(run: &str, epoch: usize, state: &State, shape: Shape) -> (String, [f64; 2]) {
    let clock = Clock::new();
    let weights = Weights::of(&state.params, shape);
    let seed = seed_of(run).expect("a seed");
    let cells = Split::new(seed).train;
    let truth = pull(&weights, shape, &cells, &clock);
    let waves = Waves::of(&weights, &clock);
    let diagonal = waves.gradient(&weights, &truth.clock, &clock);
    let steps = state.step as i32;
    let second = 1.0 - 0.98f64.powi(steps);
    let inverse: Vec<f32> = state
        .variances
        .iter()
        .map(|&variance| if steps == 0 { 0.0 } else { (1.0 / ((f64::from(variance) / second).sqrt() + 1e-8)) as f32 })
        .collect();
    let inverse = Weights::of(&inverse, shape);
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let (_, scales) = weights.rows();
    let shares: f64 = waves.shares(shape.width).iter().sum();
    let variance: f64 = waves.amplitudes[..2].iter().flatten().flatten().map(|value| value * value / 2.0).sum::<f64>()
        / (weights.up.len() / shape.width) as f64;
    let gaussian = gaussian_survival(shape, variance);
    let mut others = truth.gradient();
    others.accumulate(-1.0, &truth.paths[3]);
    let cost = -others.dot(&waves.gradient(&weights, &[1.0; WAVES], &clock)) / waves.drives.iter().sum::<f64>();
    let average = mean(&truth.clock[..WAVES - 1]);
    let order = Order {
        epoch: epoch as f64,
        clock: average,
        survival: truth.paths[3].dot(&diagonal) / diagonal.dot(&diagonal),
        roots: [&inverse.table[shape.width..], &inverse.up, &inverse.down].map(median),
        size: (scales[1..].iter().map(|scale| scale * scale).sum::<f64>() / ORDER as f64).sqrt(),
        constant: 1.0 - shares,
        gain: truth.gain,
        cost,
    };
    let foretold = shared_pull(&waves.drives, order.gain * order.survival.max(0.0), &clock);
    let values: Vec<String> = order.values()[1..].iter().map(|value| format!("{value:.6e}")).collect();
    let spread = |values: &[f64]| {
        let middle = mean(values);
        (values.iter().map(|value| (value - middle).powi(2)).sum::<f64>() / values.len() as f64).sqrt() / middle
    };
    (
        format!("{seed},{epoch},{},{gaussian:.4}", values.join(",")),
        [correlation(&truth.clock[..WAVES - 1], &foretold[..WAVES - 1]), spread(&truth.clock[..WAVES - 1])],
    )
}

/// `2 E f''(h)` for `h` Gaussian with this variance: by parts it is `2 E f(h) (h² − σ²) / σ⁴`, what is left of
/// the product `u v / 2` when the activation is not a parabola.
fn gaussian_survival(shape: Shape, variance: f64) -> f64 {
    let deviation = variance.sqrt();
    let (mut sum, mut mass) = (0.0, 0.0);
    for step in -800..=800 {
        let value = f64::from(step) / 100.0;
        let density = (-value * value / 2.0).exp();
        mass += density;
        sum += density * shape.activate(deviation * value) * (value * value - 1.0);
    }
    2.0 * sum / mass / variance
}

fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn correlation(left: &[f64], right: &[f64]) -> f64 {
    let count = left.len() as f64;
    let mean = |values: &[f64]| values.iter().sum::<f64>() / count;
    let (first, second) = (mean(left), mean(right));
    let along = |one: &[f64], one_mean: f64, two: &[f64], two_mean: f64| -> f64 {
        one.iter().zip(two).map(|(one, two)| (one - one_mean) * (two - two_mean)).sum()
    };
    along(left, first, right, second) / (along(left, first, left, first) * along(right, second, right, second)).sqrt()
}

/// Spearman's: the correlation of the places in the order.
fn rank_correlation(left: &[f64], right: &[f64]) -> f64 {
    let places = |values: &[f64]| -> Vec<f64> {
        values.iter().map(|value| values.iter().filter(|other| *other < value).count() as f64).collect()
    };
    correlation(&places(left), &places(right))
}

/// `1 − ⟨cos kγ⟩` over the softmax of the clock `gain · Σ_k S_k cos kγ`, divided by its mean over `k`: how the
/// pull is shared among the frequencies.
fn shared_pull(drives: &[f64], gain: f64, clock: &Clock) -> Vec<f64> {
    let face: Vec<f64> = clock.circle[0]
        .chunks(WAVES)
        .map(|row| gain * (product(row, drives) + 3.0 * row[WAVES - 1] * drives[WAVES - 1]))
        .collect();
    let top = face.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut pull = vec![0.0; WAVES];
    // The label itself, `γ = 0`, pulls nothing.
    for (row, value) in clock.circle[0].chunks(WAVES).zip(&face).skip(1) {
        let power = (value - top).exp();
        pull.iter_mut().zip(row).for_each(|(sum, cosine)| *sum += power * (1.0 - cosine));
    }
    let mean = pull.iter().sum::<f64>() / WAVES as f64;
    pull.iter_mut().for_each(|value| *value /= mean);
    pull
}

/// What a closed run leaves out.
#[derive(Clone, Copy, Debug, Default)]
pub struct Without {
    /// The budget of the rows: their size and the share of their constant are not kept.
    pub budget: bool,
    /// The softmax: every frequency is pulled alike.
    pub softmax: bool,
    /// The cost `Λ`.
    pub cost: bool,
}

/// AdamW's rate, its updates in an epoch, and the updates that one step of a closed run stands for.
const RATE: f64 = 0.001;
const UPDATES: f64 = 10.0;
const STRIDE: f64 = 5.0;

/// The closed equations from the weights of a checkpoint at `epoch`: the weights move along
/// `Σ_k (q_k − Λ S_k / |∇S_k|²) ∇S_k`, at AdamW's rate over the root of the pull's square and the noise's, and the
/// rows keep their budget. No cell, half or batch enters. The drives at each of the epochs `marks`.
pub fn closed_run(weights: &Weights, epoch: f64, marks: &[f64], orders: &[Order], without: Without) -> Vec<Vec<f64>> {
    let clock = Clock::new();
    let width = weights.width;
    let mut weights = weights.clone();
    let mut now = epoch;
    let mut out = Vec::new();
    for &mark in marks {
        while now < mark - 1e-9 {
            let order = Order::at(orders, now);
            let waves = Waves::of(&weights, &clock);
            let shares = match without.softmax {
                true => vec![1.0; WAVES],
                false => shared_pull(&waves.drives, order.gain * order.survival, &clock),
            };
            let mut pull: Vec<f64> = shares.iter().map(|share| share * order.clock * order.survival).collect();
            pull[WAVES - 1] *= 4.0;
            if !without.cost {
                let squares = waves.squares(&weights);
                for ((pull, drive), square) in pull.iter_mut().zip(&waves.drives).zip(squares) {
                    *pull -= order.cost * drive / square;
                }
            }
            let gradient = waves.gradient(&weights, &pull, &clock);
            for ((part, slope), root) in weights.parts_mut().into_iter().zip(gradient.parts()).zip(order.roots) {
                // AdamW's root holds the pull itself beside the noise: no weight moves by more than the rate.
                part.iter_mut().zip(slope).for_each(|(value, slope)| {
                    *value += RATE * STRIDE * slope / (slope * slope + 1.0 / (root * root)).sqrt();
                });
            }
            now += STRIDE / UPDATES;
            if !without.budget {
                keep_the_budget(&mut weights.table, width, &Order::at(orders, now));
            }
        }
        out.push(Waves::of(&weights, &clock).drives);
    }
    out
}

/// Scales the waves of the units' rows against their constant to the share `order.constant`, and each row to
/// the size `order.size`.
fn keep_the_budget(table: &mut [f64], width: usize, order: &Order) {
    let units = &mut table[width..];
    let normalize = |units: &mut [f64]| {
        for row in units.chunks_mut(width) {
            let scale = order.size / (product(row, row) / width as f64).sqrt();
            row.iter_mut().for_each(|value| *value *= scale);
        }
    };
    normalize(units);
    let mut middle = vec![0.0; width];
    units.chunks(width).for_each(|row| add(&mut middle, 1.0 / ORDER as f64, row));
    let constant = product(&middle, &middle) / width as f64 / (order.size * order.size);
    let factor = ((1.0 - order.constant) / (1.0 - constant)).sqrt();
    let lift = (order.constant / constant).sqrt();
    for row in units.chunks_mut(width) {
        row.iter_mut().zip(&middle).for_each(|(value, middle)| *value = factor * (*value - middle) + lift * middle);
    }
    normalize(units);
}

/// The means of the lines of `equations order` over the networks, by epoch.
fn read_orders(file: &str) -> crate::Result<Vec<Order>> {
    let mut sums: Vec<(usize, f64, [f64; 10])> = Vec::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let values: Vec<f64> = line.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let epoch = values[1] as usize;
        let place = sums.iter().position(|sum| sum.0 == epoch).unwrap_or_else(|| {
            sums.push((epoch, 0.0, [0.0; 10]));
            sums.len() - 1
        });
        sums[place].1 += 1.0;
        sums[place].2.iter_mut().zip(&values[1..]).for_each(|(sum, value)| *sum += value);
    }
    sums.sort_by_key(|sum| sum.0);
    Ok(sums.into_iter().map(|(_, count, sum)| Order::of(sum.map(|value| value / count))).collect())
}

/// The drives by network, epoch and frequency, and the count of main frequencies, from the lines of `waves`
/// with the seed in place of the run's name.
type Real = std::collections::HashMap<(u32, usize), (Vec<f64>, usize)>;

fn read_waves(file: &str) -> crate::Result<Real> {
    let mut real = Real::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let words: Vec<&str> = line.split(',').collect();
        let entry = real.entry((start::seed_in(words[0])?, words[1].parse()?)).or_insert_with(|| (vec![0.0; WAVES], 0));
        entry.0[words[2].parse::<usize>()? - 1] = words[4].parse()?;
        entry.1 += words[9].parse::<usize>()?;
    }
    Ok(real)
}

/// The `count` frequencies of the largest drives.
fn strongest(drives: &[f64], count: usize) -> Vec<usize> {
    let mut places: Vec<usize> = (0..drives.len()).collect();
    places.sort_by(|&first, &second| drives[second].total_cmp(&drives[first]));
    places.truncate(count);
    places
}

fn shared(left: &[f64], right: &[f64], count: usize) -> f64 {
    let right = strongest(right, count);
    strongest(left, count).iter().filter(|place| right.contains(place)).count() as f64 / count as f64
}

/// `median [low, high]`, the ends the tenth and the ninetieth percentile.
fn summary(mut values: Vec<f64>) -> String {
    values.sort_by(f64::total_cmp);
    let at = |part: f64| values[((values.len() - 1) as f64 * part).round() as usize];
    format!("{:.3} [{:.3}, {:.3}]", at(0.5), at(0.1), at(0.9))
}

/// Of two checkpoints of one network: the slope, over the units, of the log of how far `Up_i` moved between
/// them on the log of the unit's strength at the first, `(Σ_k |û|²)^½ (Σ_k |v̂|²)^½ (Σ_k |ŵ|²)^½`; the same slope
/// for the pull `|Σ_k ∂S_k/∂Up_i|` of the clock, as gradient flow would move it; and the root mean square move of a
/// weight of `Up` over the rate and the updates between them.
fn speed_row(before: &State, after: &State, shape: Shape) -> [f64; 3] {
    let clock = Clock::new();
    let (first, second) = (Weights::of(&before.params, shape), Weights::of(&after.params, shape));
    let waves = Waves::of(&first, &clock);
    let gradient = waves.gradient(&first, &[1.0; WAVES], &clock);
    let units = first.up.len() / shape.width;
    let (mut strengths, mut moves, mut pulls) = (Vec::new(), Vec::new(), Vec::new());
    for unit in 0..units {
        let square = |role: usize| -> f64 {
            let part = |part: usize| {
                product(
                    &waves.amplitudes[role][part][unit * WAVES..][..WAVES],
                    &waves.amplitudes[role][part][unit * WAVES..][..WAVES],
                )
            };
            part(0) + part(1)
        };
        strengths.push((square(0) * square(1) * square(2)).sqrt().ln());
        let (old, new) =
            (&first.up[unit * shape.width..][..shape.width], &second.up[unit * shape.width..][..shape.width]);
        moves.push(old.iter().zip(new).map(|(old, new)| (old - new).powi(2)).sum::<f64>().sqrt().ln());
        let pull = &gradient.up[unit * shape.width..][..shape.width];
        pulls.push(product(pull, pull).sqrt().ln());
    }
    let slope = |values: &[f64]| {
        let spread = |values: &[f64]| {
            let mean = values.iter().sum::<f64>() / units as f64;
            values.iter().map(|value| (value - mean).powi(2)).sum::<f64>().sqrt()
        };
        correlation(&strengths, values) * spread(values) / spread(&strengths)
    };
    let mean = moves.iter().map(|value| (2.0 * value).exp()).sum::<f64>() / first.up.len() as f64;
    [slope(&moves), slope(&pulls), mean.sqrt() / RATE / f64::from(after.step - before.step)]
}

pub const JUDGE_HEADER: &str =
    "seed,start,epoch,winners,rank,rank_of_start,hits,hits_of_start,chance,sum_over_real,log_correlation";

/// Holds the drives of closed runs (`equations run`) against the real ones: for each network and epoch the
/// rank correlation and the share of the real winners among the run's strongest, and the same for the order of
/// the real drives at the start of the run.
fn judge(run: &str, waves: &str) -> crate::Result<Vec<String>> {
    let real = read_waves(waves)?;
    let mut foretold: std::collections::BTreeMap<(usize, usize, u32), Vec<f64>> = Default::default();
    for line in std::fs::read_to_string(run)?.lines().skip(1) {
        let words: Vec<&str> = line.split(',').collect();
        let key = (words[1].parse()?, words[2].parse()?, words[0].parse()?);
        foretold.entry(key).or_default().push(words[4].parse()?);
    }
    let mut lines = vec![JUDGE_HEADER.to_string()];
    let mut groups: std::collections::BTreeMap<(usize, usize), Vec<[f64; 8]>> = Default::default();
    for ((start, epoch, seed), drives) in &foretold {
        let (Some((truth, count)), Some((first, _))) = (real.get(&(*seed, *epoch)), real.get(&(*seed, *start))) else {
            continue;
        };
        let logs = |values: &[f64]| values.iter().map(|value| value.max(1e-3).ln()).collect::<Vec<f64>>();
        let values = [
            *count as f64,
            rank_correlation(drives, truth),
            rank_correlation(first, truth),
            shared(drives, truth, *count),
            shared(first, truth, *count),
            *count as f64 / WAVES as f64,
            drives.iter().sum::<f64>() / truth.iter().sum::<f64>(),
            correlation(&logs(drives), &logs(truth)),
        ];
        let words: Vec<String> = values.iter().map(|value| format!("{value:.4}")).collect();
        lines.push(format!("{seed},{start},{epoch},{}", words.join(",")));
        groups.entry((*start, *epoch)).or_default().push(values);
    }
    for ((start, epoch), values) in groups {
        let column = |place: usize| summary(values.iter().map(|values| values[place]).collect());
        println!(
            "{start} -> {epoch}, {} networks: winners {}; rank {} (order at the start {}); hits {} (start {}, chance {}); sum over real {}; log correlation {}",
            values.len(),
            column(0),
            column(1),
            column(2),
            column(3),
            column(4),
            column(5),
            column(6),
            column(7)
        );
    }
    Ok(lines)
}

/// The scalar law of the race on one interval: `S' = pull · q̄ · S^exponent − cost · S`, `q̄` the share of the pull
/// by the softmax of the drives themselves (`shared_pull`), or 1.
#[derive(Clone, Copy, Debug)]
struct Law {
    exponent: f64,
    shared: bool,
    pull: f64,
    cost: f64,
}

/// Below this a drive is noise about 0, and the law, which has no drift, takes it for this.
const FLOOR: f64 = 1e-3;

impl Law {
    fn carry(self, drives: &[f64], from: &Order, to: &Order, clock: &Clock) -> Vec<f64> {
        let steps = 20;
        let step = (to.epoch - from.epoch) / f64::from(steps);
        let mut drives: Vec<f64> = drives.iter().map(|drive| drive.max(FLOOR)).collect();
        for index in 0..steps {
            let order = Order::at(&[*from, *to], from.epoch + (f64::from(index) + 0.5) * step);
            let shares = match self.shared {
                true => shared_pull(&drives, order.gain * order.survival, clock),
                false => vec![1.0; WAVES],
            };
            for (drive, share) in drives.iter_mut().zip(shares) {
                let pace = self.pull * share * drive.powf(self.exponent - 1.0) - self.cost;
                *drive = (*drive * (pace * step).clamp(-1.0, 1.0).exp()).max(FLOOR);
            }
        }
        drives
    }
}

fn error(foretold: &[f64], truth: &[f64]) -> f64 {
    let square = |(foretold, truth): (&f64, &f64)| (foretold.max(FLOOR).ln() - truth.max(FLOOR).ln()).powi(2);
    foretold.iter().zip(truth).map(square).sum::<f64>() / truth.len() as f64
}

/// Fits `pull` and `cost` on each interval to the seeds up to 1050 and carries the drives of every later seed
/// from the epoch `start` to 300: the lines of a closed run, for `judge`.
fn scalar(exponent: f64, shared: bool, start: usize, orders: &[Order], real: &Real) -> Vec<String> {
    let clock = Clock::new();
    let marks: Vec<usize> = [45, 70, 100, 150, 200, 300].into_iter().filter(|&mark| mark >= start).collect();
    let order = |mark: usize| orders.iter().find(|order| order.epoch as usize == mark).expect("an order at each mark");
    let mut seeds: Vec<u32> = real.keys().filter(|key| key.1 == 300).map(|key| key.0).collect();
    seeds.sort_unstable();
    let mut carried: Vec<(u32, Vec<f64>)> = seeds
        .iter()
        .filter(|&&seed| seed > 1050 && real.contains_key(&(seed, start)))
        .map(|&seed| (seed, real[&(seed, start)].0.clone()))
        .collect();
    let mut lines = vec!["seed,start,epoch,frequency,drive".to_string()];
    for pair in marks.windows(2) {
        let known: Vec<(&[f64], &[f64])> = seeds
            .iter()
            .filter(|&&seed| seed <= 1050)
            .map(|&seed| (&real[&(seed, pair[0])].0[..], &real[&(seed, pair[1])].0[..]))
            .collect();
        let (from, to) = (order(pair[0]), order(pair[1]));
        let length = to.epoch - from.epoch;
        let score = |law: Law| -> f64 {
            known.iter().map(|(before, after)| error(&law.carry(before, from, to, &clock), after)).sum::<f64>()
                / known.len() as f64
        };
        let mut best = (f64::INFINITY, Law { exponent, shared, pull: 0.0, cost: 0.0 });
        let (mut middle, mut width) = ([4.0 / length, 2.0 / length], [4.0 / length, 2.0 / length]);
        for _ in 0..6 {
            for first in -3..=3 {
                for second in -3..=3 {
                    let pull = (middle[0] + width[0] * f64::from(first) / 3.0).max(0.0);
                    let law = Law { exponent, shared, pull, cost: middle[1] + width[1] * f64::from(second) / 3.0 };
                    let score = score(law);
                    if score < best.0 {
                        best = (score, law);
                    }
                }
            }
            middle = [best.1.pull, best.1.cost];
            width = width.map(|width| width / 2.0);
        }
        let threshold =
            if exponent > 1.0 { (best.1.cost.max(0.0) / best.1.pull).powf(1.0 / (exponent - 1.0)) } else { 0.0 };
        let mut errors = Vec::new();
        for (seed, drives) in &mut carried {
            *drives = best.1.carry(drives, from, to, &clock);
            errors.push(error(drives, &real[&(*seed, pair[1])].0).sqrt());
            lines.extend(
                drives
                    .iter()
                    .enumerate()
                    .map(|(place, drive)| format!("{seed},{start},{},{},{drive:.6e}", pair[1], place + 1)),
            );
        }
        println!(
            "exponent {exponent:.3}, shared {shared}, {} -> {}: pull {:.4}, cost {:.4} an epoch, threshold {threshold:.4}; error of ln S on the {} known networks {:.3} (one interval), on the others, carried from {start}, {}",
            pair[0],
            pair[1],
            best.1.pull,
            best.1.cost,
            known.len(),
            best.0.sqrt(),
            summary(errors)
        );
    }
    lines
}

/// The slopes of the two-variable least squares of `target` on `first` and `second`, all taken from their means.
fn two_slopes(first: &[f64], second: &[f64], target: &[f64]) -> [f64; 2] {
    let centered = |values: &[f64]| -> Vec<f64> {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        values.iter().map(|value| value - mean).collect()
    };
    let [first, second, target] = [first, second, target].map(centered);
    let (one, both, two) = (product(&first, &first), product(&first, &second), product(&second, &second));
    let (left, right) = (product(&first, &target), product(&second, &target));
    let determinant = one * two - both * both;
    [(left * two - right * both) / determinant, (right * one - left * both) / determinant]
}

/// What the lines of `waves` say of the race, printed: the elasticity of the drives to the row powers at epoch 0 and
/// their memory of the drives at 0; how well each epoch foretells the winners at 300; the slopes of `ln S` on `ln S`
/// one checkpoint before, with the one before that as the instrument; and the growth by size.
fn early(file: &str) -> crate::Result<Vec<String>> {
    let real = read_waves(file)?;
    let mut shares: Real = Real::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let words: Vec<&str> = line.split(',').collect();
        let entry =
            shares.entry((start::seed_in(words[0])?, words[1].parse()?)).or_insert_with(|| (vec![0.0; WAVES], 0));
        entry.0[words[2].parse::<usize>()? - 1] = words[3].parse()?;
    }
    let mut seeds: Vec<u32> =
        real.keys().filter(|key| key.1 == 300 && real.contains_key(&(key.0, 0))).map(|key| key.0).collect();
    seeds.sort_unstable();
    let whole: Vec<u32> = seeds.iter().copied().filter(|&seed| real.contains_key(&(seed, 20))).collect();
    let mut lines = vec!["reading".to_string()];
    // The wave of 48 has half the degrees of freedom of the others and is left out of all fits.
    let known = WAVES - 1;
    for epoch in [1, 2, 3, 5, 8, 12, 20, 30, 45, 70, 100] {
        let mut explained = Vec::new();
        let slopes: Vec<[f64; 2]> = whole
            .iter()
            .map(|&seed| {
                let relative = |values: &[f64]| -> Vec<f64> {
                    let mean = values[..known].iter().sum::<f64>() / known as f64;
                    values[..known].iter().map(|value| value / mean).collect()
                };
                let drives = &real[&(seed, epoch)].0;
                let mean = drives[..known].iter().sum::<f64>() / known as f64;
                let first: Vec<f64> = real[&(seed, 0)].0[..known].iter().map(|drive| drive / mean).collect();
                let power = relative(&shares[&(seed, 0)].0);
                let gain: Vec<f64> =
                    drives[..known].iter().zip(&real[&(seed, 0)].0).map(|(now, then)| now - then).collect();
                explained.push(correlation(&power, &gain).powi(2));
                two_slopes(&power, &first, &relative(drives))
            })
            .collect();
        let column = |place: usize| summary(slopes.iter().map(|slope| slope[place]).collect());
        lines.push(format!(
            "epoch {epoch}, {} networks: elasticity to P(0) {}, mean {}; memory of S(0) {}; P(0) explains {} of the variance of the gain; summed drive {}",
            whole.len(),
            column(0),
            start::spread(slopes.iter().map(|slope| slope[0]).collect()),
            column(1),
            summary(explained),
            summary(whole.iter().map(|&seed| real[&(seed, epoch)].0.iter().sum()).collect())
        ));
    }
    for (name, read) in [("drive", &real), ("row power", &shares)] {
        for epoch in [0, 45, 70, 100, 150, 200] {
            let held: Vec<[f64; 3]> = seeds
                .iter()
                .filter_map(|&seed| {
                    let (truth, count) = &real[&(seed, 300)];
                    let before = &read.get(&(seed, epoch))?.0;
                    Some([rank_correlation(before, truth), shared(before, truth, *count), *count as f64 / WAVES as f64])
                })
                .collect();
            let column = |place: usize| summary(held.iter().map(|values| values[place]).collect());
            lines.push(format!(
                "{name} at {epoch} for 300, {} networks: rank {}, hits {}, chance {}",
                held.len(),
                column(0),
                column(1),
                column(2)
            ));
        }
    }
    let marks = [20, 45, 70, 100, 150, 200, 300];
    for (name, least) in [("all", 0.0), ("above 5% of the sum", 0.05)] {
        for triple in marks.windows(3) {
            let slopes: Vec<f64> = whole
                .iter()
                .filter_map(|&seed| {
                    let [before, first, second] = [0, 1, 2].map(|place| &real[&(seed, triple[place])].0);
                    let sum: f64 = first[..known].iter().sum();
                    let kept: Vec<usize> = (0..known)
                        .filter(|&place| {
                            [before, first, second].iter().all(|drives| drives[place] > 1e-3)
                                && first[place] > least * sum
                        })
                        .collect();
                    let logs = |drives: &[f64]| kept.iter().map(|&place| drives[place].ln()).collect::<Vec<f64>>();
                    let (instrument, first, second) = (logs(before), logs(first), logs(second));
                    let mean = instrument.iter().sum::<f64>() / kept.len() as f64;
                    let along = |values: &[f64]| {
                        instrument.iter().zip(values).map(|(one, two)| (one - mean) * two).sum::<f64>()
                    };
                    (kept.len() >= 4).then(|| along(&second) / along(&first))
                })
                .collect();
            if slopes.is_empty() {
                continue;
            }
            let above = slopes.iter().filter(|&&slope| slope > 1.0).count() as f64 / slopes.len() as f64;
            lines.push(format!(
                "{} -> {}, {name}, {} networks: slope {}, above 1 in {:.0}%",
                triple[1],
                triple[2],
                slopes.len(),
                summary(slopes.clone()),
                100.0 * above
            ));
        }
    }
    for pair in marks.windows(2) {
        let mut growth: Vec<(f64, f64)> = whole
            .iter()
            .flat_map(|&seed| {
                let (before, after) = (&real[&(seed, pair[0])].0, &real[&(seed, pair[1])].0);
                before[..known].iter().copied().zip(after[..known].iter().copied()).collect::<Vec<_>>()
            })
            .collect();
        growth.sort_by(|first, second| first.0.total_cmp(&second.0));
        let edges = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 1.0].map(|edge| (edge * growth.len() as f64) as usize);
        let bins: Vec<String> = edges
            .windows(2)
            .map(|edge| {
                let part = &growth[edge[0]..edge[1]];
                let sums = part.iter().fold((0.0, 0.0), |sums, values| (sums.0 + values.0, sums.1 + values.1));
                format!("{:.4} x{:.2}", sums.0 / part.len() as f64, sums.1 / sums.0)
            })
            .collect();
        lines.push(format!("growth {} -> {} by size: {}", pair[0], pair[1], bins.join(" | ")));
    }
    lines.iter().skip(1).for_each(|line| println!("{line}"));
    // The file is text, one reading a line.
    Ok(lines)
}

/// Runs `work` on every file, three at a time, in order.
fn each<T: Send>(files: &[String], work: impl Fn(&str, usize, &State) -> T + Sync) -> crate::Result<Vec<T>> {
    let mut out = Vec::with_capacity(files.len());
    for files in files.chunks(3) {
        let read = |file: &String| -> crate::Result<T> {
            let path = std::path::Path::new(file);
            let epoch = path.file_stem().and_then(|name| name.to_str()).and_then(|name| name.strip_prefix('e'));
            let run = path.parent().and_then(std::path::Path::file_name).and_then(|name| name.to_str()).unwrap_or("");
            Ok(work(run, epoch.ok_or("e*.bin")?.parse()?, &State::load(path)?))
        };
        let blocks: Vec<crate::Result<T>> = std::thread::scope(|scope| {
            let workers: Vec<_> = files.iter().map(|file| scope.spawn(|| read(file))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker reads its file")).collect()
        });
        for block in blocks {
            out.push(block?);
        }
    }
    Ok(out)
}

/// `equations WHAT WIDTH 1 HIDDEN OUT.csv FILE...`: the pull on the drives by path (`pull`), what a closed run takes
/// from other networks (`order`), the closed run (`run:ORDERS.csv`), the scalar law (`scalar:EXPONENT:shared:START`),
/// their judgement (`judge`), the speed of the units (`speeds`) and the readings of the race (`early`).
pub fn command(args: &[String], variant: model::Variant) -> crate::Result<()> {
    let [what, width, depth, hidden, out, files @ ..] = args else {
        return Err("usage: equations WHAT WIDTH 1 HIDDEN OUT.csv FILE... (`race_equations::command`)".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    if shape.depth != 1 || variant.input_norm {
        return Err("the equations are those of one block under mask 643".into());
    }
    let mut lines = Vec::new();
    match what.as_str() {
        "pull" => {
            lines.push(PULL_HEADER.to_string());
            for (rows, text) in each(files, |run, epoch, state| pull_rows(run, epoch, state, shape))? {
                println!("{text}");
                lines.extend(rows);
            }
        }
        "order" => {
            lines.push(ORDER_HEADER.to_string());
            for (row, [correlation, spread]) in each(files, |run, epoch, state| order_row(run, epoch, state, shape))? {
                println!("{row} | shares of the pull: correlation {correlation:.3}, relative spread {spread:.3}");
                lines.push(row);
            }
        }
        "speeds" => {
            lines.push("slope_of_moves,slope_of_pulls,move_over_rate".to_string());
            let mut rows = Vec::new();
            for pair in files.chunks(2) {
                let [before, after] = [&pair[0], &pair[1]].map(|file| State::load(std::path::Path::new(file)));
                rows.push(speed_row(&before?, &after?, shape));
            }
            let column = |place: usize| summary(rows.iter().map(|row| row[place]).collect());
            println!(
                "{} networks: slope of the moves {}, of the pulls {}, move over rate {}",
                rows.len(),
                column(0),
                column(1),
                column(2)
            );
            lines.extend(rows.iter().map(|[moves, pulls, mean]| format!("{moves:.4},{pulls:.4},{mean:.4}")));
        }
        "early" => {
            let [waves] = files else {
                return Err("equations early WIDTH 1 HIDDEN OUT.txt WAVES.csv".into());
            };
            lines = early(waves)?;
        }
        "judge" => {
            let [run, waves] = files else {
                return Err("equations judge WIDTH 1 HIDDEN OUT.csv RUN.csv WAVES.csv".into());
            };
            lines = judge(run, waves)?;
        }
        what if what.starts_with("first") || what.starts_with("start:") || what.starts_with("exchange") => {
            // The last three write one line a checkpoint; `start` and `exchange` also write weights beside OUT.
            let directory = std::path::Path::new(out).with_extension("");
            let directory = directory.to_str().ok_or("a name in Unicode")?;
            let kind = what.split_once(':').map_or("", |words| words.1);
            let header = match what {
                "first" => start::FIRST_HEADER,
                "exchange" => late::EXCHANGE_HEADER,
                _ => start::START_HEADER,
            };
            lines.push(header.to_string());
            for rows in each(files, |run, epoch, state| -> crate::Result<Vec<String>> {
                match what {
                    "first" => Ok(start::first_rows(run, state, shape)),
                    "exchange" => Ok(vec![late::exchange(run, epoch, state, shape, directory)?]),
                    _ => Ok(vec![start::write_start(run, state, shape, kind, directory)?]),
                }
            })? {
                lines.extend(rows?);
            }
        }
        what if what.starts_with("paces:") || what.starts_with("agree:") || what.starts_with("fates:") => {
            let (what, order) = what.split_once(':').expect("a colon");
            let (file, epoch) = order.rsplit_once('@').ok_or("ORDERS.csv@EPOCH")?;
            let roots = Order::at(&read_orders(file)?, epoch.parse()?).roots;
            lines = match what {
                "paces" => start::paces(files.first().ok_or("FIRST.csv")?, roots)?,
                "agree" => start::agreement(files, roots)?,
                _ => late::fates(files, roots)?,
            };
            lines.iter().for_each(|line| println!("{line}"));
        }
        "persistence" => {
            lines = late::persistence(&read_waves(files.first().ok_or("WAVES.csv")?)?);
            lines.iter().for_each(|line| println!("{line}"));
        }
        "paths" => {
            lines = late::paths(files.first().ok_or("PULL.csv")?)?;
            lines.iter().for_each(|line| println!("{line}"));
        }
        "states" => {
            let [pull, orders, waves] = files else {
                return Err("equations states WIDTH 1 HIDDEN OUT.txt PULL.csv ORDERS.csv WAVES.csv".into());
            };
            lines = late::states(pull, &read_waves(waves)?, &read_orders(orders)?)?;
            lines.iter().for_each(|line| println!("{line}"));
        }
        what if what.starts_with("straight:") => {
            let start = what.trim_start_matches("straight:").parse()?;
            lines = late::straight(start, &read_waves(files.first().ok_or("WAVES.csv")?)?);
        }
        what if what.starts_with("scalar:") => {
            let words: Vec<&str> = what.split(':').skip(1).collect();
            let ([exponent, shared, start], [orders, waves]) = (&words[..], files) else {
                return Err(
                    "equations scalar:EXPONENT:shared|alike:START WIDTH 1 HIDDEN OUT.csv ORDERS.csv WAVES.csv".into()
                );
            };
            let parts: Vec<f64> = exponent.split('/').map(str::parse).collect::<Result<_, _>>()?;
            let exponent = parts[0] / parts.get(1).unwrap_or(&1.0);
            lines = scalar(exponent, *shared == "shared", start.parse()?, &read_orders(orders)?, &read_waves(waves)?);
        }
        what if what.starts_with("run:") => {
            let mut words = what.split(':').skip(1);
            let orders = read_orders(words.next().ok_or("run:ORDERS.csv")?)?;
            let left = words.next().unwrap_or("");
            let without = Without { budget: left == "budget", softmax: left == "softmax", cost: left == "cost" };
            lines.push("seed,start,epoch,frequency,drive".to_string());
            let marks = [45.0, 70.0, 100.0, 150.0, 200.0, 300.0];
            for rows in each(files, |run, epoch, state| {
                let (start, seed) = (epoch as f64, seed_of(run).expect("a seed"));
                let marks: Vec<f64> = marks.into_iter().filter(|&mark| mark >= start).collect();
                let drives = closed_run(&Weights::of(&state.params, shape), start, &marks, &orders, without);
                let rows = marks.iter().zip(drives).flat_map(|(mark, drives)| {
                    let row =
                        move |(place, drive): (usize, f64)| format!("{seed},{epoch},{mark},{},{drive:.6e}", place + 1);
                    drives.into_iter().enumerate().map(row)
                });
                rows.collect::<Vec<String>>()
            })? {
                lines.extend(rows);
            }
        }
        _ => return Err("equations: pull, order, early, judge, speeds, scalar:... or run:ORDERS.csv".into()),
    }
    std::fs::write(out, lines.join("\n") + "\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    fn small() -> (Vec<f32>, Shape) {
        let mut shape = Shape::new(12, 1, 16);
        shape.bound = Some(6.0);
        (data::initial(11, 12, 1, 16), shape)
    }

    /// The drives and the shares are those of `waves::strengths`, but for the epsilon of the norm.
    #[test]
    fn the_drives_are_those_of_waves() {
        let (params, shape) = small();
        let waves = Waves::of(&Weights::of(&params, shape), &Clock::new());
        let shares = waves.shares(shape.width);
        for ((drive, share), strength) in waves.drives.iter().zip(shares).zip(crate::waves::strengths(&params, shape)) {
            assert!((drive - strength.drive).abs() < 1e-9 && (share - strength.table).abs() < 1e-5);
        }
    }

    /// The two gradients are the slopes of what they are gradients of, by central differences.
    #[test]
    fn the_gradients_are_slopes() {
        let (params, shape) = small();
        let clock = Clock::new();
        let weights = Weights::of(&params, shape);
        let force: Vec<f64> = (0..WAVES).map(|place| 1.0 + (place % 5) as f64).collect();
        let cells = &Split::new(3).train[..40];
        let of_drives = Waves::of(&weights, &clock).gradient(&weights, &force, &clock);
        // `squares` leaves out a part of the table's: near, and never below.
        let waves = Waves::of(&weights, &clock);
        let mut alone = vec![0.0; WAVES];
        alone[6] = 1.0;
        let slope = waves.gradient(&weights, &alone, &clock);
        let square = waves.squares(&weights)[6] / slope.dot(&slope);
        assert!((0.99..1.3).contains(&square), "{square}");
        let of_loss = pull(&weights, shape, cells, &clock).gradient();
        for part in 0..3 {
            for place in [0, 5, 14, 31, 100, 191] {
                let moved = |by: f64| {
                    let mut weights = weights.clone();
                    weights.parts_mut()[part][place] += by;
                    let drives = Waves::of(&weights, &clock).drives;
                    (product(&drives, &force), -pull(&weights, shape, cells, &clock).loss)
                };
                let (above, below) = (moved(1e-5), moved(-1e-5));
                let slopes = ((above.0 - below.0) / 2e-5, (above.1 - below.1) / 2e-5);
                assert!(
                    (slopes.0 - of_drives.parts()[part][place]).abs() < 1e-6 * (1.0 + slopes.0.abs()),
                    "{part} {place}"
                );
                assert!(
                    (slopes.1 - of_loss.parts()[part][place]).abs() < 1e-4 * (1.0 + slopes.1.abs()),
                    "{part} {place}"
                );
            }
        }
    }

    /// Without drives every frequency is pulled alike, and a frequency that already answers is pulled less
    /// than the others; `2 E f''` is 1 for small sums, those of the parabola.
    #[test]
    fn the_softmax_shares_the_pull() {
        let clock = Clock::new();
        assert!(shared_pull(&[0.0; WAVES], 1.0, &clock).iter().all(|share| (share - 1.0).abs() < 0.03));
        let mut drives = [0.0; WAVES];
        drives[6] = 4.0;
        let shares = shared_pull(&drives, 1.0, &clock);
        assert!(shares.iter().enumerate().all(|(place, &share)| place == 6 || share > shares[6]));
        let (_, shape) = small();
        assert!((gaussian_survival(shape, 1e-4) - 1.0).abs() < 1e-3);
        assert!(gaussian_survival(shape, 2.0) < 0.7);
    }

    /// A closed run raises the summed drive, and its rows keep the size and the constant they are given.
    #[test]
    fn the_closed_run_keeps_the_budget() {
        let (params, shape) = small();
        let weights = Weights::of(&params, shape);
        let order = |epoch: f64| Order {
            epoch,
            clock: 1.0,
            survival: 0.5,
            roots: [30.0; 3],
            size: 0.1,
            constant: 0.4,
            gain: 1.0,
            cost: 0.0,
        };
        let orders = [order(0.0), order(20.0)];
        let drives = closed_run(&weights, 0.0, &[0.0, 10.0, 20.0], &orders, Without::default());
        let sums: Vec<f64> = drives.iter().map(|drives| drives.iter().sum()).collect();
        assert!(sums[0] < sums[1] && sums[1] < sums[2], "{sums:?}");
        let mut table = weights.table.clone();
        (0..20).for_each(|_| keep_the_budget(&mut table, shape.width, &orders[0]));
        let after = Weights { table, ..weights };
        let shares: f64 = Waves::of(&after, &Clock::new()).shares(shape.width).iter().sum();
        assert!((1.0 - shares - 0.4).abs() < 0.02, "{shares}");
    }

    /// The two slopes are those of a plane, the constant left aside.
    #[test]
    fn the_slopes_are_those_of_a_plane() {
        let first = [1.0, 2.0, 4.0, 7.0];
        let second = [3.0, -1.0, 0.5, 2.0];
        let target: Vec<f64> = first.iter().zip(second).map(|(one, two)| 5.0 + 3.0 * one - 0.5 * two).collect();
        let [one, two] = two_slopes(&first, &second, &target);
        assert!((one - 3.0).abs() < 1e-9 && (two + 0.5).abs() < 1e-9);
        assert_eq!(strongest(&[0.1, 3.0, 2.0], 2), [1, 2]);
        assert!((rank_correlation(&[1.0, 2.0, 9.0], &[0.0, 5.0, 6.0]) - 1.0).abs() < 1e-9);
    }

    /// The loss is that of the reference network.
    #[test]
    fn the_loss_is_that_of_the_model() {
        let (params, shape) = small();
        let cells = &Split::new(3).train[..40];
        let wide: Vec<f64> = params.iter().map(|&value| f64::from(value)).collect();
        let loss = pull(&Weights::of(&params, shape), shape, cells, &Clock::new()).loss;
        assert!((loss - model::loss(&wide, shape, cells)).abs() < 1e-9);
    }
}
