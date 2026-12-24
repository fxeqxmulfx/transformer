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
        let circle = [angles.iter().map(|angle| angle.cos()).collect(), angles.iter().map(|angle| angle.sin()).collect()];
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
        let mut waves = [vec![0.0; WAVES * width], vec![0.0; WAVES * width]];
        for (time, &number) in clock.numbers.iter().enumerate() {
            let row = &rows[number * width..][..width];
            for place in 0..WAVES {
                let at = time * WAVES + place;
                add(&mut waves[0][place * width..][..width], weight(place) * clock.circle[0][at], row);
                add(&mut waves[1][place * width..][..width], -weight(place) * clock.circle[1][at], row);
            }
        }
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

    /// The gradient of `Σ_k pull_k S_k` in the weights.
    pub fn gradient(&self, weights: &Weights, pull: &[f64], clock: &Clock) -> Weights {
        let width = weights.width;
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
    let (mut loss, mut right) = (0.0, 0);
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
        let mut state = input.clone();
        add(&mut state, gain, &write);
        let logits = times(&row_columns, &state, P);
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let powers: Vec<f64> = logits.iter().map(|logit| (logit - top).exp()).collect();
        let total: f64 = powers.iter().sum();
        loss += top - logits[answer] + total.ln();
        right += usize::from(logits.iter().enumerate().all(|(other, logit)| other == answer || *logit < logits[answer]));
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
    Pull { paths, clock: slopes_of_waves, loss: loss / count, right }
}

/// The seed in the name of a run, which is the seed of its split.
pub fn seed_of(run: &str) -> Option<u32> {
    run.split('-').find_map(|part| part.strip_prefix('s')?.parse().ok())
}

pub const PULL_HEADER: &str = "seed,epoch,frequency,drive,share,clock,square,foretold,true,adamw,past_numerator,past_divisor,odd,even,scale,heldout_true";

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

/// `equations pull WIDTH 1 HIDDEN OUT.csv FILE.bin...`: `pull_rows` of every checkpoint.
pub fn command(args: &[String], variant: model::Variant) -> crate::Result<()> {
    let [what, width, depth, hidden, out, files @ ..] = args else {
        return Err("usage: equations pull WIDTH 1 HIDDEN OUT.csv FILE.bin...".into());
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
        _ => return Err("equations: pull".into()),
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
                assert!((slopes.0 - of_drives.parts()[part][place]).abs() < 1e-6 * (1.0 + slopes.0.abs()), "{part} {place}");
                assert!((slopes.1 - of_loss.parts()[part][place]).abs() < 1e-4 * (1.0 + slopes.1.abs()), "{part} {place}");
            }
        }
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
