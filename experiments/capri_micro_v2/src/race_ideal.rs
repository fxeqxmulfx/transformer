//! The ideal race of the waves (`waves/ideal.md`): the model that is solved by hand, its closed form, and a
//! CPU copy of the network whose ingredients come off one at a time.
//!
//! While the logits are small, gradient flow on `z_q(a,b) = c Σ_i u_i(a) v_i(b) w_i(q)` is, for each unit and
//! each frequency by itself, `û' = (c/N) v̂ ŵ`, `v̂' = (c/N) û conj(ŵ)`, `ŵ' = (c/N) û conj(v̂)`, and
//! `x = |û|²` runs on `x'² = (2c/N)² Q(x)`, `Q(x) = x (x − p)(x − r) − I²`: an elliptic function of time.

use crate::data::{self, P, Row, Sampler, Split};
use crate::engine::State;
use crate::model::RMS_EPS;
use crate::neurons;
use crate::spectrum::discrete_log;
use std::f64::consts::TAU;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

mod early;
mod judge;

const ORDER: usize = P - 1;
const FREQUENCIES: usize = ORDER / 2;
const WIDTH: usize = 128;
const HIDDEN: usize = 128;
/// The 97 classes, filled up to a multiple of a panel.
const CLASSES: usize = 128;
const PANEL: usize = 32;
const TABLE: usize = P * WIDTH;
const SQUARE: usize = WIDTH * HIDDEN;
/// The waves of a unit that hold less of the units' strength than this are not main (`explain`).
const MAIN_SHARE: f64 = 0.05;

pub type Complex = (f64, f64);

fn times(left: Complex, right: Complex) -> Complex {
    (left.0 * right.0 - left.1 * right.1, left.0 * right.1 + left.1 * right.0)
}

fn conjugate(value: Complex) -> Complex {
    (value.0, -value.1)
}

fn power(value: Complex) -> f64 {
    value.0 * value.0 + value.1 * value.1
}

fn root(value: Complex) -> Complex {
    let size = value.0.hypot(value.1);
    let real = ((size + value.0) / 2.0).max(0.0).sqrt();
    (real, ((size - value.0) / 2.0).max(0.0).sqrt().copysign(value.1))
}

/// Carlson's `R_F` by duplication, for arguments that are real or a conjugate pair.
fn carlson(mut arguments: [Complex; 3]) -> f64 {
    for _ in 0..60 {
        let roots = arguments.map(root);
        let pairs = [(0, 1), (1, 2), (2, 0)].map(|(first, second)| times(roots[first], roots[second]));
        let shift = pairs.iter().fold((0.0, 0.0), |sum, pair| (sum.0 + pair.0, sum.1 + pair.1));
        arguments = arguments.map(|value| ((value.0 + shift.0) / 4.0, (value.1 + shift.1) / 4.0));
    }
    // After 60 duplications the three agree to rounding, and `R_F(m, m, m) = 1/√m`.
    (arguments.iter().map(|value| value.0).sum::<f64>() / 3.0).sqrt().recip()
}

/// One wave of one unit under the flow above, its invariants and its turning point.
#[derive(Clone, Copy, Debug)]
pub struct ThreeWaves {
    start: f64,
    roots: [Complex; 3],
    growing: bool,
}

impl ThreeWaves {
    pub fn new(reads: Complex, divides: Complex, writes: Complex) -> Self {
        let product = times(reads, conjugate(times(divides, writes)));
        let start = power(reads);
        let (first, second) = (start - power(divides), start - power(writes));
        let constant = product.1 * product.1;
        // `Q` is convex and increasing from its largest root on, so Newton from `x(0)` falls onto it.
        let mut turning = start;
        for _ in 0..200 {
            let value = turning * (turning - first) * (turning - second) - constant;
            let slope = (turning - first) * (turning - second) + turning * (2.0 * turning - first - second);
            if slope <= 0.0 || value <= 0.0 {
                break;
            }
            let next = turning - value / slope;
            if next >= turning {
                break;
            }
            turning = next;
        }
        let half = (first + second - turning) / 2.0;
        let discriminant = half * half - (first * second + turning * (turning - first - second));
        let spread = discriminant.abs().sqrt();
        let others = if discriminant >= 0.0 {
            [(half + spread, 0.0), (half - spread, 0.0)]
        } else {
            [(half, spread), (half, -spread)]
        };
        Self { start, roots: [(turning, 0.0), others[0], others[1]], growing: product.0 >= 0.0 }
    }

    /// `∫ dx/√Q` from `level` to infinity.
    fn rest(&self, level: f64) -> f64 {
        2.0 * carlson(self.roots.map(|(real, imaginary)| ((level - real).max(0.0), -imaginary)))
    }

    /// The time at which `|û|²` reaches `level` (infinity: the blow-up), with `rate = c / N`.
    pub fn time(&self, level: f64, rate: f64) -> f64 {
        let after = if level.is_finite() { self.rest(level) } else { 0.0 };
        let from_start = self.rest(self.start);
        let whole = if self.growing { from_start } else { 2.0 * self.rest(self.roots[0].0) - from_start };
        (whole - after) / (2.0 * rate)
    }
}

/// `out += left · right`, `left[row · row_step + inner · inner_step]`, the rows of `right` and `out` of
/// `columns` numbers, a multiple of 32.
fn product(
    out: &mut [f32],
    (left, row_step, inner_step): (&[f32], usize, usize),
    right: &[f32],
    (rows, inner, columns): (usize, usize, usize),
) {
    assert!(columns.is_multiple_of(PANEL));
    let mut packed = [[0.0_f32; PANEL]; 128];
    for begin in (0..inner).step_by(128) {
        let count = (inner - begin).min(128);
        for column in (0..columns).step_by(PANEL) {
            for (place, line) in packed[..count].iter_mut().enumerate() {
                line.copy_from_slice(&right[(begin + place) * columns + column..][..PANEL]);
            }
            for row in 0..rows {
                let target: &mut [f32; PANEL] = (&mut out[row * columns + column..][..PANEL]).try_into().unwrap();
                let mut sums = *target;
                let from = &left[row * row_step + begin * inner_step..];
                for (place, line) in packed[..count].iter().enumerate() {
                    let factor = from[place * inner_step];
                    for (sum, value) in sums.iter_mut().zip(line) {
                        *sum = value.mul_add(factor, *sum);
                    }
                }
                *target = sums;
            }
        }
    }
}

fn transposed(matrix: &[f32], rows: usize, columns: usize, padded: usize) -> Vec<f32> {
    let mut out = vec![0.0; columns * padded];
    for row in 0..rows {
        for column in 0..columns {
            out[column * padded + row] = matrix[row * columns + column];
        }
    }
    out
}

/// What a unit does with `u + v`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    /// `6 tanh(h/6) sigmoid(h)`.
    BoundedSilu,
    /// Its even half, `3 tanh(h/6) tanh(h/2)`; the odd one is `3 tanh(h/6)`, about `h/2`.
    EvenHalf,
    /// `u v / 2`, the product that the even half makes.
    Product,
}

/// What is done to the first table before training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FirstTable {
    Drawn,
    /// The 48 waves get equal powers.
    EqualPowers,
    /// A random change of the same size that leaves every power as it was.
    KeptPowers,
    /// `r → −r`: every power, amplitude and self copy stays, every drive turns its sign.
    Negated,
}

/// Which part of the first `Up` and `Down` is kept while the other is that of another seed. `u` and `w` read the
/// same rows, so `(Up_i ∓ Down_i)/√2` hold `û ∓ ŵ`; both are Gaussian matrices of one size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Matrices {
    Drawn,
    KeptDifference,
    KeptSum,
}

/// What the network is made of; `REAL` is the one of `task.md`, the ideal has every switch off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recipe {
    /// `u`, `v` and `w` are free functions, not read from rows.
    pub free: bool,
    /// One table of rows for `a`, `b` and `q`, or one for each, all three starting equal.
    pub tied: bool,
    pub rows_normalized: bool,
    pub write_normalized: bool,
    /// The path `⟨x₀, r_q⟩` past the block.
    pub past: bool,
    pub activation: Activation,
    pub adam: bool,
    pub decay: f64,
    /// Training on half of the table, or on all of it.
    pub half: bool,
    pub batches: bool,
    /// The start is the real one times this.
    pub scale: f32,
    /// Added to the seed of the split and to that of the batches.
    pub other_split: u32,
    pub other_batches: u32,
    /// Added to the seed of the first table, and to that of the first `Up` and `Down`.
    pub other_table: u32,
    pub other_units: u32,
    pub first_table: FirstTable,
    pub matrices: Matrices,
}

pub const REAL: Recipe = Recipe {
    free: false,
    tied: true,
    rows_normalized: true,
    write_normalized: true,
    past: true,
    activation: Activation::BoundedSilu,
    adam: true,
    decay: 0.01,
    half: true,
    batches: true,
    scale: 1.0,
    other_split: 0,
    other_batches: 0,
    other_table: 0,
    other_units: 0,
    first_table: FirstTable::Drawn,
    matrices: Matrices::Drawn,
};

impl Recipe {
    /// Where the tables of `a`, `b`, `q`, then `Up` and `Down` begin.
    fn places(&self) -> [usize; 5] {
        if self.free || !self.tied {
            [0, TABLE, 2 * TABLE, 3 * TABLE, 3 * TABLE + SQUARE]
        } else {
            [0, 0, 0, TABLE, TABLE + SQUARE]
        }
    }
}

fn turned(rows: &[f32]) -> Vec<f32> {
    rows.chunks(2).flat_map(|pair| [-pair[1], pair[0]]).collect()
}

/// The rows as the network reads them and, for each, the factor from the table to them.
fn rows_of(table: &[f32], normalized: bool) -> (Vec<f32>, Vec<f32>) {
    let mut rows = table.to_vec();
    let mut factors = Vec::with_capacity(P);
    for row in rows.chunks_mut(WIDTH) {
        let mean = row.iter().map(|value| value * value).sum::<f32>() / WIDTH as f32;
        let factor = if normalized { (mean + RMS_EPS as f32).sqrt().recip() } else { (WIDTH as f32).sqrt() };
        row.iter_mut().for_each(|value| *value *= factor);
        factors.push(factor);
    }
    (rows, factors)
}

/// The network of a recipe: its weights and, without the norm of the write, the constant in its place.
pub struct Network {
    pub recipe: Recipe,
    pub weights: Vec<f32>,
    write_scale: f32,
}

const BOUND: f32 = 6.0;

/// The activation, or its even half, and its slope.
fn activation(value: f32, even: bool) -> (f32, f32) {
    let gate = (1.0 + (-value).exp()).recip();
    let odd = (value / BOUND).tanh();
    let level = if even { gate - 0.5 } else { gate };
    (BOUND * odd * level, (1.0 - odd * odd) * level + BOUND * odd * gate * (1.0 - gate))
}

impl Network {
    /// The start of `seed` under `recipe`: the functions, or the rows, are those of the real first weights.
    pub fn new(seed: u32, recipe: Recipe) -> Self {
        let mut first = data::initial(seed + recipe.other_units, WIDTH, 1, HIDDEN);
        if recipe.other_table != recipe.other_units {
            let other = data::initial(seed + recipe.other_table, WIDTH, 1, HIDDEN);
            first[..TABLE].copy_from_slice(&other[..TABLE]);
        }
        change_table(&mut first[..TABLE], recipe.first_table, seed);
        if recipe.matrices != Matrices::Drawn {
            let other = data::initial(seed + 5000, WIDTH, 1, HIDDEN);
            mix_matrices(&mut first[TABLE..], &other[TABLE..], recipe.matrices);
        }
        let (table, rest) = first.split_at(TABLE);
        let mut weights = if recipe.free {
            let (rows, _) = rows_of(table, true);
            functions(&rows, &rows, &rows, &rest[..SQUARE], &rest[SQUARE..]).concat()
        } else if recipe.tied {
            first.clone()
        } else {
            [table, table, table, rest].concat()
        };
        // The write's scale at the real start stands in for its norm.
        let probe = Self { recipe: Recipe { free: false, tied: true, ..recipe }, weights: first, write_scale: 0.0 };
        let cells: Vec<Row> = Split::new(seed).train[..512].to_vec();
        let write_scale = probe.write_scale_at(&cells);
        weights.iter_mut().for_each(|value| *value *= recipe.scale);
        Self { recipe, weights, write_scale }
    }

    fn write_scale_at(&self, cells: &[Row]) -> f32 {
        let [_, _, _, up, down] = self.recipe.places();
        let (rows, _) = rows_of(&self.weights[..TABLE], true);
        let [reads, divides, _] = functions(&rows, &rows, &rows, &self.weights[up..][..SQUARE], &self.weights[down..]);
        let active = self.active(cells, &reads, &divides).0;
        let mut raw = vec![0.0; cells.len() * WIDTH];
        product(&mut raw, (&active, HIDDEN, 1), &self.weights[down..], (cells.len(), HIDDEN, WIDTH));
        (raw.iter().map(|value| value * value).sum::<f32>() / raw.len() as f32).sqrt()
    }

    /// The activations, and their slopes in `u` and in `v`.
    fn active(&self, cells: &[Row], reads: &[f32], divides: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let size = cells.len() * HIDDEN;
        let (mut values, mut slopes, mut others) = (vec![0.0; size], vec![0.0; size], vec![0.0; size]);
        for (cell, &[a, b, _]) in cells.iter().enumerate() {
            let line = cell * HIDDEN..(cell + 1) * HIDDEN;
            let inputs = reads[a as usize * HIDDEN..][..HIDDEN].iter().zip(&divides[b as usize * HIDDEN..][..HIDDEN]);
            let outputs = values[line.clone()].iter_mut().zip(&mut slopes[line.clone()]).zip(&mut others[line]);
            for ((&read, &divide), ((value, slope), other)) in inputs.zip(outputs) {
                match self.recipe.activation {
                    Activation::Product => (*value, *slope, *other) = (read * divide / 2.0, divide / 2.0, read / 2.0),
                    kind => {
                        (*value, *slope) = activation(read + divide, kind == Activation::EvenHalf);
                        *other = *slope;
                    }
                }
            }
        }
        (values, slopes, others)
    }

    /// The three functions of every number, 97 rows of 128 units each.
    pub fn functions(&self) -> [Vec<f32>; 3] {
        let [first, second, third, up, down] = self.recipe.places();
        let table = |place: usize| &self.weights[place..][..TABLE];
        if self.recipe.free {
            return [first, second, third].map(|place| table(place).to_vec());
        }
        let rows = [first, second, third].map(|place| rows_of(table(place), self.recipe.rows_normalized).0);
        functions(&rows[0], &rows[1], &rows[2], &self.weights[up..][..SQUARE], &self.weights[down..][..SQUARE])
    }

    /// The mean cross-entropy of `cells` and its gradient.
    pub fn gradient(&self, cells: &[Row]) -> (f64, Vec<f32>) {
        let recipe = self.recipe;
        let count = cells.len();
        let gain = 0.5_f32.sqrt();
        let [first, second, third, up_place, down_place] = recipe.places();
        let mut gradient = vec![0.0; self.weights.len()];
        let table = |place: usize| &self.weights[place..][..TABLE];
        if recipe.free {
            let (reads, divides, writes) = (table(first), table(second), table(third));
            let (active, slopes, others) = self.active(cells, reads, divides);
            let coupling = gain / self.write_scale;
            let across: Vec<f32> =
                transposed(writes, P, HIDDEN, CLASSES).into_iter().map(|value| value * coupling).collect();
            let mut logits = vec![0.0; count * CLASSES];
            product(&mut logits, (&active, HIDDEN, 1), &across, (count, HIDDEN, CLASSES));
            let loss = residual(&mut logits, cells);
            let mut pulled = vec![0.0; count * HIDDEN];
            let scaled: Vec<f32> = writes.iter().map(|value| value * coupling).collect();
            product(&mut pulled, (&logits, CLASSES, 1), &scaled, (count, P, HIDDEN));
            scatter(&mut gradient, cells, &pulled, (&slopes, &others), (first, second));
            let mut writes_pull = vec![0.0; TABLE];
            product(&mut writes_pull, (&logits, 1, CLASSES), &active, (P, count, HIDDEN));
            add(&mut gradient[third..], &writes_pull, coupling);
            return (loss, gradient);
        }
        let (up, down) = (&self.weights[up_place..][..SQUARE], &self.weights[down_place..][..SQUARE]);
        let read = [first, second, third].map(|place| rows_of(table(place), recipe.rows_normalized));
        let turned_rows = turned(&read[1].0);
        let [reads, divides, _] = functions(&read[0].0, &read[1].0, &read[2].0, up, down);
        let (active, slopes, others) = self.active(cells, &reads, &divides);
        let mut raw = vec![0.0; count * WIDTH];
        product(&mut raw, (&active, HIDDEN, 1), down, (count, HIDDEN, WIDTH));
        let mut state = vec![0.0; count * WIDTH];
        let mut scales = vec![self.write_scale; count];
        for (cell, &[a, b, _]) in cells.iter().enumerate() {
            let line = &raw[cell * WIDTH..][..WIDTH];
            if recipe.write_normalized {
                scales[cell] =
                    (line.iter().map(|value| value * value).sum::<f32>() / WIDTH as f32 + RMS_EPS as f32).sqrt();
            }
            let target = &mut state[cell * WIDTH..][..WIDTH];
            add(target, line, gain / scales[cell]);
            if recipe.past {
                add(target, &read[0].0[a as usize * WIDTH..][..WIDTH], 1.0);
                add(target, &turned_rows[b as usize * WIDTH..][..WIDTH], 1.0);
            }
        }
        let across = transposed(&read[2].0, P, WIDTH, CLASSES);
        let mut logits = vec![0.0; count * CLASSES];
        product(&mut logits, (&state, WIDTH, 1), &across, (count, WIDTH, CLASSES));
        let loss = residual(&mut logits, cells);
        let mut state_pull = vec![0.0; count * WIDTH];
        product(&mut state_pull, (&logits, CLASSES, 1), &read[2].0, (count, P, WIDTH));
        let mut row_pulls = [vec![0.0; TABLE], vec![0.0; TABLE], vec![0.0; TABLE]];
        product(&mut row_pulls[2], (&logits, 1, CLASSES), &state, (P, count, WIDTH));
        let mut turned_pull = vec![0.0; TABLE];
        if recipe.past {
            for (cell, &[a, b, _]) in cells.iter().enumerate() {
                let line = &state_pull[cell * WIDTH..][..WIDTH];
                add(&mut row_pulls[0][a as usize * WIDTH..][..WIDTH], line, 1.0);
                add(&mut turned_pull[b as usize * WIDTH..][..WIDTH], line, 1.0);
            }
        }
        for (cell, pull) in state_pull.chunks_mut(WIDTH).enumerate() {
            let line = &raw[cell * WIDTH..][..WIDTH];
            let scale = scales[cell];
            let along = if recipe.write_normalized {
                line.iter().zip(&*pull).map(|(value, pull)| value * pull).sum::<f32>() / (WIDTH as f32 * scale * scale)
            } else {
                0.0
            };
            for (pull, value) in pull.iter_mut().zip(line) {
                *pull = gain * (*pull - value * along) / scale;
            }
        }
        let mut down_pull = vec![0.0; SQUARE];
        product(&mut down_pull, (&active, 1, HIDDEN), &state_pull, (HIDDEN, count, WIDTH));
        add(&mut gradient[down_place..], &down_pull, 1.0);
        let mut pulled = vec![0.0; count * HIDDEN];
        product(&mut pulled, (&state_pull, WIDTH, 1), &transposed(down, HIDDEN, WIDTH, HIDDEN), (count, WIDTH, HIDDEN));
        let mut unit_pulls = vec![0.0; 2 * TABLE];
        scatter(&mut unit_pulls, cells, &pulled, (&slopes, &others), (0, TABLE));
        let (read_pull, divide_pull) = unit_pulls.split_at(TABLE);
        let mut up_pull = vec![0.0; SQUARE];
        product(&mut up_pull, (&read[0].0, 1, WIDTH), read_pull, (WIDTH, P, HIDDEN));
        product(&mut up_pull, (&turned_rows, 1, WIDTH), divide_pull, (WIDTH, P, HIDDEN));
        add(&mut gradient[up_place..], &up_pull, 1.0);
        let up_across = transposed(up, WIDTH, HIDDEN, WIDTH);
        product(&mut row_pulls[0], (read_pull, HIDDEN, 1), &up_across, (P, HIDDEN, WIDTH));
        product(&mut turned_pull, (divide_pull, HIDDEN, 1), &up_across, (P, HIDDEN, WIDTH));
        for (pair, turned) in row_pulls[1].chunks_mut(2).zip(turned_pull.chunks(2)) {
            pair[0] += turned[1];
            pair[1] -= turned[0];
        }
        for ((pull, (rows, factors)), place) in row_pulls.iter().zip(&read).zip([first, second, third]) {
            for number in 0..P {
                let (row, pull) = (&rows[number * WIDTH..][..WIDTH], &pull[number * WIDTH..][..WIDTH]);
                let along = if recipe.rows_normalized {
                    row.iter().zip(pull).map(|(value, pull)| value * pull).sum::<f32>() / WIDTH as f32
                } else {
                    0.0
                };
                let target = &mut gradient[place + number * WIDTH..][..WIDTH];
                add(target, pull, factors[number]);
                add(target, row, -along * factors[number]);
            }
        }
        (loss, gradient)
    }
}

/// The power of each wave in 97 unit rows times `√128`.
fn powers_of(rows: &[f32]) -> Vec<f64> {
    coefficients(rows, WIDTH).iter().map(|row| row.iter().copied().map(power).sum()).collect()
}

/// Scales the 48 waves of the rows of the 96 units until each has the power `goal` names, or, without a goal,
/// the mean of all. The rows stay unit rows.
fn settle(table: &mut [f32], goal: Option<&[f64]>) {
    let (numbers, waves) = (by_logarithm(), waves_table());
    // The norms of the rows are taken again after each round, so a few rounds settle both.
    for _ in 0..50 {
        table.copy_from_slice(&rows_of(table, true).0);
        let parts = coefficients(table, WIDTH);
        let powers = powers_of(table);
        // The last wave has one coefficient where the others have two, so its power counts half as much.
        let weight = |place: usize| if place + 1 == FREQUENCIES { 1.0 } else { 2.0 };
        let mean = powers.iter().sum::<f64>() / FREQUENCIES as f64;
        for (place, part) in parts.iter().enumerate() {
            let wanted = goal.map_or(mean, |goal| goal[place]);
            let change = (wanted / powers[place]).sqrt() - 1.0;
            for (wave, &number) in waves[place * ORDER..][..ORDER].iter().zip(&numbers) {
                for (value, coefficient) in table[number * WIDTH..][..WIDTH].iter_mut().zip(part) {
                    let signal = ORDER as f64 * (coefficient.0 * wave[0] + coefficient.1 * wave[1]);
                    *value += (weight(place) * change * signal) as f32;
                }
            }
        }
    }
    let scale = (WIDTH as f32).sqrt().recip();
    table.iter_mut().for_each(|value| *value *= scale);
}

/// The distance of two tables over the length of the first.
fn distance(one: &[f32], two: &[f32]) -> f64 {
    let squares = |values: &mut dyn Iterator<Item = f32>| values.map(|value| f64::from(value).powi(2)).sum::<f64>();
    (squares(&mut one.iter().zip(two).map(|(one, two)| one - two)) / squares(&mut one.iter().copied())).sqrt()
}

/// Changes the first table as `kind` says. Rows with equal or with kept powers become unit rows.
fn change_table(table: &mut [f32], kind: FirstTable, seed: u32) {
    match kind {
        FirstTable::Drawn => {}
        FirstTable::Negated => table.iter_mut().for_each(|value| *value = -*value),
        FirstTable::EqualPowers => settle(table, None),
        FirstTable::KeptPowers => {
            let rows = rows_of(table, true).0;
            let powers = powers_of(&rows);
            let unit: Vec<f32> = rows.iter().map(|value| value / (WIDTH as f32).sqrt()).collect();
            let mut even = unit.clone();
            settle(&mut even, None);
            let size = distance(&unit, &even);
            let mut noise = data::Random(u64::from(seed) ^ 0x6b65_7074).normals(TABLE, 1.0);
            // Row 0 is in no wave, and evening the powers leaves it alone.
            noise[..WIDTH].fill(0.0);
            let mut factor = size / (WIDTH as f64).sqrt();
            for _ in 0..4 {
                let moved = unit.iter().zip(&noise).map(|(value, noise)| value + factor as f32 * noise);
                table.iter_mut().zip(moved).for_each(|(value, moved)| *value = moved);
                settle(table, Some(&powers));
                factor *= size / distance(&unit, table);
            }
        }
    }
}

/// Draws the sum or the difference of `Up` and `Down`, unit by unit, from `other`.
fn mix_matrices(units: &mut [f32], other: &[f32], kind: Matrices) {
    let half = 0.5_f32.sqrt();
    let parts =
        |units: &[f32], up: usize, down: usize| (half * (units[up] + units[down]), half * (units[up] - units[down]));
    for unit in 0..HIDDEN {
        for channel in 0..WIDTH {
            let (up, down) = (channel * HIDDEN + unit, SQUARE + unit * WIDTH + channel);
            let (own, new) = (parts(units, up, down), parts(other, up, down));
            let (sum, difference) = match kind {
                Matrices::Drawn => own,
                Matrices::KeptDifference => (new.0, own.1),
                Matrices::KeptSum => (own.0, new.1),
            };
            (units[up], units[down]) = (half * (sum + difference), half * (sum - difference));
        }
    }
}

/// `u = Up · r`, `v = Up · J r`, `w = Down · r`.
fn functions(first: &[f32], second: &[f32], third: &[f32], up: &[f32], down: &[f32]) -> [Vec<f32>; 3] {
    let mut out = [vec![0.0; P * HIDDEN], vec![0.0; P * HIDDEN], vec![0.0; P * HIDDEN]];
    let sizes = (P, WIDTH, HIDDEN);
    product(&mut out[0], (first, WIDTH, 1), up, sizes);
    product(&mut out[1], (&turned(second), WIDTH, 1), up, sizes);
    product(&mut out[2], (third, WIDTH, 1), &transposed(down, HIDDEN, WIDTH, HIDDEN), sizes);
    out
}

fn add(target: &mut [f32], values: &[f32], factor: f32) {
    target.iter_mut().zip(values).for_each(|(target, value)| *target += factor * value);
}

/// The logits become the gradient of the mean cross-entropy, which is returned.
fn residual(logits: &mut [f32], cells: &[Row]) -> f64 {
    let share = 1.0 / cells.len() as f32;
    let mut total = 0.0;
    for (line, &[_, _, quotient]) in logits.chunks_mut(CLASSES).zip(cells) {
        let (line, padding) = line.split_at_mut(P);
        let top = line.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let answer = line[quotient as usize];
        line.iter_mut().for_each(|value| *value = (*value - top).exp());
        let sum: f32 = line.iter().sum();
        total += f64::from(top - answer + sum.ln());
        line.iter_mut().for_each(|value| *value *= share / sum);
        line[quotient as usize] -= share;
        padding.fill(0.0);
    }
    total * f64::from(share)
}

/// Adds each cell's pull on its units to the functions of its two inputs.
fn scatter(
    out: &mut [f32],
    cells: &[Row],
    pulled: &[f32],
    (slopes, others): (&[f32], &[f32]),
    (first, second): (usize, usize),
) {
    for (cell, &[a, b, _]) in cells.iter().enumerate() {
        let line = cell * HIDDEN..(cell + 1) * HIDDEN;
        for (place, slopes) in [(first + a as usize * HIDDEN, slopes), (second + b as usize * HIDDEN, others)] {
            let target = &mut out[place..][..HIDDEN];
            for ((target, pull), slope) in target.iter_mut().zip(&pulled[line.clone()]).zip(&slopes[line.clone()]) {
                *target += pull * slope;
            }
        }
    }
}

/// AdamW as `gpu.rs` has it, or gradient flow: a step along the average of the last gradients, of at most 1% of
/// the weights' length. The length of the steps only sets the clock of the flow, so it falls by 0.7 whenever the
/// average loss has risen by 5% over its least value, and grows back by 0.5% a step.
pub struct Optimizer {
    adam: bool,
    decay: f64,
    moments: Vec<f32>,
    variances: Vec<f32>,
    step: i32,
    /// Adam's rate: the entries of free functions are `√128` times those of the rows' weights.
    rate: f64,
    stride: f64,
    /// The average loss, and the least it has been since the stride last fell.
    average: f64,
    least: f64,
}

const RATE: f64 = 0.001;
const STRIDE: f64 = 0.01;
/// Without a floor the falls of the stride can stall a flow for good (`waves/ideal.md`, the two rungs at 4.75).
const LEAST_STRIDE: f64 = 0.001;

impl Optimizer {
    pub fn new(count: usize, adam: bool, decay: f64) -> Self {
        let (moments, variances) = (vec![0.0; count], vec![0.0; count]);
        let (average, least) = (f64::NAN, f64::INFINITY);
        Self { adam, decay, moments, variances, step: 0, rate: RATE, stride: STRIDE, average, least }
    }

    pub fn update(&mut self, weights: &mut [f32], gradient: &[f32], loss: f64) {
        self.step += 1;
        self.average = if self.average.is_nan() { loss } else { 0.95 * self.average + 0.05 * loss };
        if self.average > 1.05 * self.least {
            (self.stride, self.least) = ((0.7 * self.stride).max(LEAST_STRIDE), self.average);
        } else {
            (self.stride, self.least) = ((1.005 * self.stride).min(STRIDE), self.least.min(self.average));
        }
        for (moment, value) in self.moments.iter_mut().zip(gradient) {
            *moment += 0.1 * (value - *moment);
        }
        if self.adam {
            let speed = (self.rate / (1.0 - 0.9_f64.powi(self.step))) as f32;
            let shrink = (1.0 - self.rate * self.decay) as f32;
            let root = (1.0 - 0.98_f64.powi(self.step)).sqrt() as f32;
            let state = self.moments.iter().zip(&mut self.variances);
            for ((weight, value), (moment, variance)) in weights.iter_mut().zip(gradient).zip(state) {
                *variance = *variance * 0.98 + 0.02 * value * value;
                *weight = *weight * shrink - moment * speed / (variance.sqrt() / root + 1e-8);
            }
        } else {
            let length = |values: &[f32]| values.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt();
            let factor = (self.stride * length(weights) / length(&self.moments).max(1e-300)) as f32;
            weights.iter_mut().zip(&self.moments).for_each(|(weight, moment)| *weight -= factor * moment);
        }
    }
}

/// `cos` and `−sin` of `2πk·place/96` over 96, for `k = 1..=48`.
fn waves_table() -> Vec<[f64; 2]> {
    (1..=FREQUENCIES)
        .flat_map(|frequency| {
            (0..ORDER).map(move |place| {
                let angle = TAU * ((frequency * place) % ORDER) as f64 / ORDER as f64;
                [angle.cos() / ORDER as f64, -angle.sin() / ORDER as f64]
            })
        })
        .collect()
}

/// The 96 numbers in the order of their logarithms.
fn by_logarithm() -> Vec<usize> {
    let (_, logarithms) = discrete_log();
    let mut numbers = vec![0; ORDER];
    (1..P).for_each(|number| numbers[logarithms[number]] = number);
    numbers
}

/// `Σ_a x(a) e^{−2πika/96} / 96` of each column of 97 rows of `columns` numbers, `[frequency − 1][column]`.
fn coefficients(rows: &[f32], columns: usize) -> Vec<Vec<Complex>> {
    let (numbers, table) = (by_logarithm(), waves_table());
    table
        .chunks(ORDER)
        .map(|waves| {
            let mut out = vec![(0.0, 0.0); columns];
            for (wave, &number) in waves.iter().zip(&numbers) {
                for (sum, &value) in out.iter_mut().zip(&rows[number * columns..][..columns]) {
                    sum.0 += wave[0] * f64::from(value);
                    sum.1 += wave[1] * f64::from(value);
                }
            }
            out
        })
        .collect()
}

/// Each unit's three waves at each frequency, `[frequency − 1][unit]`.
fn unit_waves(functions: &[Vec<f32>; 3]) -> Vec<Vec<[Complex; 3]>> {
    let [reads, divides, writes] = [0, 1, 2].map(|role| coefficients(&functions[role], HIDDEN));
    (0..FREQUENCIES)
        .map(|place| (0..HIDDEN).map(|unit| [reads[place][unit], divides[place][unit], writes[place][unit]]).collect())
        .collect()
}

/// `Σ_i Re(û conj(v̂) conj(ŵ))` for each frequency: `waves.rs`'s drive, up to one factor.
pub fn drives(functions: &[Vec<f32>; 3]) -> Vec<f64> {
    let of_unit = |&[read, divide, write]: &[Complex; 3]| times(read, conjugate(times(divide, write))).0;
    unit_waves(functions).iter().map(|units| units.iter().map(of_unit).sum()).collect()
}

/// The blow-up time of each wave of each unit, `[unit][frequency − 1]`.
pub fn blow_ups(functions: &[Vec<f32>; 3], rate: f64) -> Vec<Vec<f64>> {
    let waves = unit_waves(functions);
    let time = |unit: usize, place: usize| {
        let [read, divide, write] = waves[place][unit];
        ThreeWaves::new(read, divide, write).time(f64::INFINITY, rate)
    };
    (0..HIDDEN).map(|unit| (0..FREQUENCIES).map(|place| time(unit, place)).collect()).collect()
}

fn least(values: &[f64]) -> usize {
    (0..values.len()).min_by(|&one, &two| values[one].total_cmp(&values[two])).unwrap()
}

/// The strength of every unit: the product of the amplitudes of its three functions over the 96 units.
fn strengths(functions: &[Vec<f32>; 3]) -> Vec<f64> {
    let size = |function: &Vec<f32>, unit: usize| {
        let squares = (1..P).map(|number| f64::from(function[number * HIDDEN + unit]).powi(2)).sum::<f64>();
        (squares / ORDER as f64).sqrt()
    };
    (0..HIDDEN).map(|unit| functions.iter().map(|function| size(function, unit)).product()).collect()
}

/// How strong each frequency is among the units, as `neurons::summarize` counts it: a unit's whole strength
/// goes to the wave that dominates its `u`.
pub fn shares(functions: &[Vec<f32>; 3]) -> Vec<f64> {
    let numbers = by_logarithm();
    let mut shares = vec![0.0; FREQUENCIES];
    for unit in 0..HIDDEN {
        let signal = |role: usize| -> Vec<f64> {
            numbers.iter().map(|&number| f64::from(functions[role][number * HIDDEN + unit])).collect()
        };
        let neuron = neurons::read(&signal(0), &signal(1), &signal(2));
        shares[neuron.k[0] - 1] += neuron.strength;
    }
    let total: f64 = shares.iter().sum();
    shares.iter().map(|share| share / total).collect()
}

fn main_waves(shares: &[f64]) -> Vec<bool> {
    shares.iter().map(|&share| share >= MAIN_SHARE).collect()
}

/// The chance that a winner scores above a loser; one half if the score says nothing.
pub fn ranking(scores: &[f64], winners: &[bool]) -> f64 {
    let (mut sum, mut pairs) = (0.0, 0.0);
    for (_, winner) in winners.iter().zip(scores).filter(|(wins, _)| **wins) {
        for (_, loser) in winners.iter().zip(scores).filter(|(wins, _)| !**wins) {
            pairs += 1.0;
            sum += if winner > loser {
                1.0
            } else if winner == loser {
                0.5
            } else {
                0.0
            };
        }
    }
    if pairs > 0.0 { sum / pairs } else { f64::NAN }
}

/// The frequencies from the highest score down.
fn order(scores: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&one, &two| scores[two].total_cmp(&scores[one]));
    order
}

/// Of `m` winners, the share that is among the `m` highest scores.
fn hits(scores: &[f64], winners: &[bool]) -> f64 {
    let count = winners.iter().filter(|&&wins| wins).count();
    order(scores)[..count].iter().filter(|&&place| winners[place]).count() as f64 / count as f64
}

/// The gradient of `−F`, the loss while the logits are small, for the tied network: the race without the
/// table, the softmax or the batches.
fn small_gradient(weights: &[f32], normalized: bool) -> Vec<f32> {
    let (rows, factors) = rows_of(&weights[..TABLE], normalized);
    let (up, down) = (&weights[TABLE..][..SQUARE], &weights[TABLE + SQUARE..]);
    let functions = functions(&rows, &rows, &rows, up, down);
    let waves = unit_waves(&functions);
    let numbers = by_logarithm();
    let table = waves_table();
    // The pull on `u(a)`, `v(b)`, `w(q)`: at each frequency `v̂ŵ`, `û conj(ŵ)`, `û conj(v̂)`.
    let mut pulls = [vec![0.0_f32; TABLE], vec![0.0_f32; TABLE], vec![0.0_f32; TABLE]];
    for (place, units) in waves.iter().enumerate() {
        let weight = if place + 1 == FREQUENCIES { 1.0 } else { 2.0 };
        let ways: Vec<[Complex; 3]> = units
            .iter()
            .map(|&[read, divide, write]| {
                [times(divide, write), times(read, conjugate(write)), times(read, conjugate(divide))]
            })
            .collect();
        for (wave, &number) in table[place * ORDER..][..ORDER].iter().zip(&numbers) {
            for (role, pull) in pulls.iter_mut().enumerate() {
                for (target, way) in pull[number * HIDDEN..][..HIDDEN].iter_mut().zip(&ways) {
                    *target -= (weight * (way[role].0 * wave[0] + way[role].1 * wave[1])) as f32;
                }
            }
        }
    }
    let mut gradient = vec![0.0; weights.len()];
    let turned_rows = turned(&rows);
    let (row_pull, rest) = gradient.split_at_mut(TABLE);
    let (up_pull, down_pull) = rest.split_at_mut(SQUARE);
    product(up_pull, (&rows, 1, WIDTH), &pulls[0], (WIDTH, P, HIDDEN));
    product(up_pull, (&turned_rows, 1, WIDTH), &pulls[1], (WIDTH, P, HIDDEN));
    product(down_pull, (&pulls[2], 1, HIDDEN), &rows, (HIDDEN, P, WIDTH));
    let up_across = transposed(up, WIDTH, HIDDEN, WIDTH);
    let mut turned_pull = vec![0.0; TABLE];
    product(row_pull, (&pulls[0], HIDDEN, 1), &up_across, (P, HIDDEN, WIDTH));
    product(row_pull, (&pulls[2], HIDDEN, 1), down, (P, HIDDEN, WIDTH));
    product(&mut turned_pull, (&pulls[1], HIDDEN, 1), &up_across, (P, HIDDEN, WIDTH));
    for (pair, turned) in row_pull.chunks_mut(2).zip(turned_pull.chunks(2)) {
        pair[0] += turned[1];
        pair[1] -= turned[0];
    }
    for ((pull, row), factor) in row_pull.chunks_mut(WIDTH).zip(rows.chunks(WIDTH)).zip(factors) {
        let along = pull.iter().zip(row).map(|(pull, value)| pull * value).sum::<f32>() / WIDTH as f32;
        for (pull, value) in pull.iter_mut().zip(row) {
            *pull = factor * (*pull - if normalized { along * value } else { 0.0 });
        }
    }
    gradient
}

/// The drives after `steps` steps of the race of small logits from `weights`.
pub fn small_race(weights: &[f32], normalized: bool, adam: bool, steps: usize) -> Vec<f64> {
    let mut weights = weights.to_vec();
    let mut optimizer = Optimizer::new(weights.len(), adam, 0.0);
    for _ in 0..steps {
        let gradient = small_gradient(&weights, normalized);
        optimizer.update(&mut weights, &gradient, 0.0);
    }
    let rows = rows_of(&weights[..TABLE], normalized).0;
    drives(&functions(&rows, &rows, &rows, &weights[TABLE..][..SQUARE], &weights[TABLE + SQUARE..]))
}

/// Runs `work` on every item on three threads, in order.
fn spread<Item: Sync, Out: Send>(items: &[Item], work: impl Fn(&Item) -> Out + Sync) -> Vec<Out> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                loop {
                    let place = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(place) else { break };
                    let out = work(item);
                    done.lock().unwrap().push((place, out));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|&(place, _)| place);
    done.into_iter().map(|(_, out)| out).collect()
}

fn median(values: impl IntoIterator<Item = f64>) -> String {
    let mut values: Vec<f64> = values.into_iter().filter(|value| value.is_finite()).collect();
    if values.is_empty() {
        return "-".into();
    }
    values.sort_by(f64::total_cmp);
    let middle = (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0;
    format!("{middle:.3} ({:.3} to {:.3})", values[0], values[values.len() - 1])
}

/// The cells with both numbers nonzero.
fn units_table() -> Vec<Row> {
    let Split { train, heldout } = Split::new(1);
    train.into_iter().chain(heldout).filter(|row| row[0] != 0).collect()
}

/// The ideal model against its closed form: free functions at a small start, the whole table, gradient flow
/// of the full cross-entropy in its own time.
pub fn check(seeds: &[u32], scale: f32, steps: usize, stride: f64) -> String {
    let cells = units_table();
    let recipe =
        Recipe { free: true, activation: Activation::Product, past: false, adam: false, half: false, scale, ..REAL };
    let reports = spread(seeds, |&seed| {
        let mut network = Network::new(seed, recipe);
        let first = network.functions();
        // The logits are `(g / s) Σ (u v / 2) w`.
        let rate = f64::from(0.5_f32.sqrt() / network.write_scale) / 2.0 / ORDER as f64;
        let waves = unit_waves(&first);
        let foretold = blow_ups(&first, rate);
        let choices: Vec<usize> = foretold.iter().map(|unit| least(unit)).collect();
        // Rivals of the blow-up time: the largest product of the three amplitudes, its real part, the largest `u`.
        let rival = |of: fn(&[Complex; 3]) -> f64| -> Vec<usize> {
            let best = |unit: usize| least(&waves.iter().map(|units| -of(&units[unit])).collect::<Vec<_>>());
            (0..HIDDEN).map(best).collect()
        };
        let rivals = [
            rival(|waves| waves.iter().copied().map(power).product()),
            rival(|waves| times(waves[0], conjugate(times(waves[1], waves[2]))).0),
            rival(|waves| power(waves[0])),
        ];
        let begun = strengths(&first);
        // Each unit's chosen wave is timed when its power has grown tenfold.
        let levels: Vec<f64> = (0..HIDDEN).map(|unit| 10.0 * power(waves[choices[unit]][unit][0])).collect();
        let mut crossed = vec![f64::INFINITY; HIDDEN];
        let (mut time, mut limit, mut before) = (0.0, f64::INFINITY, f64::INFINITY);
        let mut last = 0.0;
        for _ in 0..steps {
            let (loss, gradient) = network.gradient(&cells);
            if loss > before {
                limit = last * 0.5;
            } else {
                limit *= 1.02;
            }
            before = loss;
            let mut step = limit;
            for unit in 0..HIDDEN {
                let norm = |values: &[f32]| {
                    (0..3 * P).map(|row| f64::from(values[row * HIDDEN + unit]).powi(2)).sum::<f64>().sqrt()
                };
                step = step.min(stride * norm(&network.weights) / norm(&gradient));
            }
            add(&mut network.weights, &gradient, -step as f32);
            (time, last) = (time + step, step);
            let reads = coefficients(&network.weights[..TABLE], HIDDEN);
            for unit in 0..HIDDEN {
                if crossed[unit].is_infinite() && power(reads[choices[unit]][unit]) >= levels[unit] {
                    crossed[unit] = time;
                }
            }
        }
        let last = network.functions();
        let numbers = by_logarithm();
        let mut ends = Vec::new();
        for unit in 0..HIDDEN {
            let signal = |role: usize| -> Vec<f64> {
                numbers.iter().map(|&number| f64::from(last[role][number * HIDDEN + unit])).collect()
            };
            ends.push(neurons::read(&signal(0), &signal(1), &signal(2)).k[0] - 1);
        }
        let agree = |choices: &[usize]| (0..HIDDEN).filter(|&unit| ends[unit] == choices[unit]).count();
        let hits = agree(&choices);
        let rivals = rivals.map(|choices| format!("{:.3}", agree(&choices) as f64 / HIDDEN as f64)).join(",");
        let grown = strengths(&last).iter().zip(&begun).filter(|(end, start)| **end >= 2.0 * **start).count();
        let mut order: Vec<usize> = (0..HIDDEN).collect();
        order.sort_by(|&one, &two| foretold[one][choices[one]].total_cmp(&foretold[two][choices[two]]));
        let early = order[..HIDDEN / 4].iter().filter(|&&unit| ends[unit] == choices[unit]).count();
        let late = order[3 * HIDDEN / 4..].iter().filter(|&&unit| ends[unit] == choices[unit]).count();
        let ratios: Vec<f64> = order[..HIDDEN / 4]
            .iter()
            .filter(|&&unit| crossed[unit].is_finite())
            .map(|&unit| {
                let [read, divide, write] = waves[choices[unit]][unit];
                crossed[unit] / ThreeWaves::new(read, divide, write).time(levels[unit], rate)
            })
            .collect();
        let shares = shares(&last);
        let held = shares.iter().filter(|&&share| share > 0.0).count();
        let main = main_waves(&shares).iter().filter(|&&main| main).count();
        let loud = shares.iter().filter(|&&share| share > 0.001).count();
        let effective = judge::effective_number(&shares);
        let cells_right = right(&network, &cells);
        format!(
            "{seed},{scale},{stride},{steps},{before:.4},{cells_right:.3},{:.3},{:.3},{:.3},{},{rivals},{grown},{held},{loud},{main},{effective:.1}",
            hits as f64 / HIDDEN as f64,
            early as f64 / (HIDDEN / 4) as f64,
            late as f64 / (HIDDEN / 4) as f64,
            median(ratios)
        )
    });
    "seed,scale,stride,steps,loss,right,hits,hits_early,hits_late,time_ratio_early,hits_of_product,hits_of_real_part,hits_of_u,units_doubled,waves_held,waves_0.1%,main,effective_number\n".to_owned()
        + &reports.join("\n")
}

/// The share of `cells` that a network of free functions answers.
fn right(network: &Network, cells: &[Row]) -> f64 {
    let functions = network.functions();
    let (active, ..) = network.active(cells, &functions[0], &functions[1]);
    let across = transposed(&functions[2], P, HIDDEN, CLASSES);
    let mut logits = vec![0.0; cells.len() * CLASSES];
    product(&mut logits, (&active, HIDDEN, 1), &across, (cells.len(), HIDDEN, CLASSES));
    let answered = logits.chunks(CLASSES).zip(cells).filter(|(line, cell)| {
        let answer = line[cell[2] as usize];
        line[..P].iter().enumerate().all(|(class, &value)| class == cell[2] as usize || value < answer)
    });
    answered.count() as f64 / cells.len() as f64
}

/// The recipes by name: the ladder from the ideal up to the real network, then the real network with one
/// ingredient changed.
pub fn recipes() -> Vec<(&'static str, Recipe)> {
    let ideal = Recipe {
        free: true,
        rows_normalized: false,
        write_normalized: false,
        past: false,
        activation: Activation::Product,
        adam: false,
        decay: 0.0,
        half: false,
        scale: 0.05,
        ..REAL
    };
    let tied = Recipe { free: false, scale: 0.1, ..ideal };
    let sized = Recipe { scale: 1.0, ..tied };
    let rows = Recipe { rows_normalized: true, ..sized };
    let write = Recipe { write_normalized: true, ..rows };
    let past = Recipe { past: true, ..write };
    let silu = Recipe { activation: Activation::BoundedSilu, ..past };
    let adam = Recipe { adam: true, ..silu };
    let product = Recipe { activation: Activation::Product, ..REAL };
    let even = Recipe { activation: Activation::EvenHalf, ..REAL };
    let without = Recipe { past: false, ..REAL };
    let negated = |recipe: Recipe| Recipe { first_table: FirstTable::Negated, ..recipe };
    vec![
        ("1 ideal", ideal),
        ("2 tied rows", tied),
        ("3 real size", sized),
        ("4 rows normalized", rows),
        ("5 write normalized", write),
        ("6 path past the block", past),
        ("7 bounded silu", silu),
        ("8 adam", adam),
        ("9 half table = real", REAL),
        ("other batches", Recipe { other_batches: 5000, ..REAL }),
        ("other half", Recipe { other_split: 5000, ..REAL }),
        ("whole table", Recipe { half: false, ..REAL }),
        ("no decay", Recipe { decay: 0.0, ..REAL }),
        ("flow for adam", Recipe { adam: false, ..REAL }),
        ("product for silu", product),
        ("no path past", without),
        ("write not normalized", Recipe { write_normalized: false, ..REAL }),
        ("rows not normalized", Recipe { rows_normalized: false, ..REAL }),
        ("three tables", Recipe { tied: false, ..REAL }),
        ("free functions", Recipe { free: true, ..REAL }),
        ("whole batch", Recipe { batches: false, ..REAL }),
        ("adam ideal, small", Recipe { free: true, adam: true, ..ideal }),
        ("table alone kept", Recipe { other_units: 5000, ..REAL }),
        ("units alone kept", Recipe { other_table: 5000, ..REAL }),
        ("equal powers", Recipe { first_table: FirstTable::EqualPowers, ..REAL }),
        ("kept powers", Recipe { first_table: FirstTable::KeptPowers, ..REAL }),
        ("even half of silu", even),
        ("kept difference real", Recipe { matrices: Matrices::KeptDifference, ..REAL }),
        ("kept difference no path past", Recipe { matrices: Matrices::KeptDifference, ..without }),
        ("kept sum real", Recipe { matrices: Matrices::KeptSum, ..REAL }),
        ("kept sum no path past", Recipe { matrices: Matrices::KeptSum, ..without }),
        ("negated real", negated(REAL)),
        ("negated product for silu", negated(product)),
        ("negated no path past", negated(without)),
        ("negated even half of silu", negated(even)),
        ("tied, small, adam", Recipe { adam: true, ..tied }),
    ]
}

/// Trains `recipe` from the first weights of `seed` for `steps` updates.
pub fn train(seed: u32, recipe: Recipe, steps: usize) -> (Network, f64) {
    train_watched(seed, recipe, steps, &mut |_, _| ())
}

/// `train`, showing `watch` the network after each number of updates, from 0 on.
fn train_watched(seed: u32, recipe: Recipe, steps: usize, watch: &mut dyn FnMut(usize, &Network)) -> (Network, f64) {
    let Split { train, heldout } = Split::new(seed + recipe.other_split);
    let cells: Vec<Row> = if recipe.half { train } else { train.into_iter().chain(heldout).collect() };
    let mut network = Network::new(seed, recipe);
    let mut sampler = Sampler::new(seed + recipe.other_batches, cells.len());
    let mut optimizer = Optimizer::new(network.weights.len(), recipe.adam, recipe.decay);
    if recipe.free {
        optimizer.rate *= (WIDTH as f64).sqrt();
    }
    watch(0, &network);
    for step in 1..=steps {
        let batch: Vec<Row> =
            if recipe.batches { sampler.next().iter().map(|&place| cells[place]).collect() } else { cells.clone() };
        let (loss, gradient) = network.gradient(&batch);
        optimizer.update(&mut network.weights, &gradient, loss);
        watch(step, &network);
    }
    (network, optimizer.average)
}

/// Trains the recipes whose names begin with one of `names` on every seed; one line of shares per network.
pub fn ladder(names: &[&str], seeds: &[u32], steps: usize) -> String {
    let jobs: Vec<(&str, Recipe, u32)> = recipes()
        .into_iter()
        .filter(|(name, _)| names.iter().any(|start| name.starts_with(start)))
        .flat_map(|(name, recipe)| seeds.iter().map(move |&seed| (name, recipe, seed)))
        .collect();
    let lines = spread(&jobs, |&(name, recipe, seed)| {
        let (network, loss) = train(seed, recipe, steps);
        let shares: Vec<String> = shares(&network.functions()).iter().map(|share| format!("{share:.5}")).collect();
        let line = format!("{name},{seed},{steps},{loss:.5},{}", shares.join(","));
        eprintln!("{}", line.split(',').take(4).collect::<Vec<_>>().join(","));
        line
    });
    lines.join("\n") + "\n"
}

/// The shares of the shared runs at an epoch, in the lines of `ladder`.
pub fn shared(folder: &Path, seeds: &[u32], epoch: usize) -> crate::Result<String> {
    let lines = spread(seeds, |&seed| -> crate::Result<String> {
        let run = format!("bounded-6-w128-d1-h128-s{seed}-0.001_0.01_1e-8/e{epoch:05}.bin");
        let weights = State::load(&folder.join(run))?.params;
        let network = Network { recipe: REAL, weights, write_scale: 1.0 };
        let shares: Vec<String> = shares(&network.functions()).iter().map(|share| format!("{share:.5}")).collect();
        Ok(format!("shared e{epoch},{seed},{},0,{}", 10 * epoch, shares.join(",")))
    });
    Ok(lines.into_iter().collect::<crate::Result<Vec<_>>>()?.join("\n") + "\n")
}

fn numbers(text: &str) -> crate::Result<Vec<u32>> {
    let mut out = Vec::new();
    for part in text.split(',') {
        match part.split_once("..") {
            Some((from, to)) => out.extend(from.parse::<u32>()?..=to.parse()?),
            None => out.push(part.parse()?),
        }
    }
    Ok(out)
}

fn moments(text: &str) -> crate::Result<Vec<usize>> {
    Ok(numbers(text)?.into_iter().map(|number| number as usize).collect())
}

fn trained(files: &[&str]) -> crate::Result<Vec<judge::Trained>> {
    let mut out = Vec::new();
    for file in files {
        out.extend(judge::parse(&std::fs::read_to_string(file)?));
    }
    Ok(out)
}

/// `ideal check SEEDS SCALE STEPS STRIDE`, `ideal ladder NAME,... SEEDS STEPS`, `ideal shared FOLDER SEEDS EPOCH`,
/// `ideal judge REFERENCE FILE...` with `--plain` for no scores or `--races` for the slow ones too, `ideal slope SEEDS`,
/// `ideal early NAME,... SEEDS UPDATE,... FILE...`, `ideal later FOLDER SEEDS EPOCH,... FILE`; the files hold lines
/// of `ladder` or `shared` and name the winners.
pub fn command(args: &[String]) -> crate::Result<()> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["check", seeds, scale, steps, stride] => {
            println!("{}", check(&numbers(seeds)?, scale.parse()?, steps.parse()?, stride.parse()?));
        }
        ["slope", seeds] => print!("{}", early::slope(&numbers(seeds)?)),
        ["early", names, seeds, updates, ref files @ ..] => {
            let names: Vec<&str> = names.split(',').collect();
            print!("{}", early::early(&names, &numbers(seeds)?, &moments(updates)?, &trained(files)?));
        }
        ["later", folder, seeds, epochs, file] => {
            let finals = trained(&[file])?;
            print!("{}", early::later(Path::new(folder), &numbers(seeds)?, &moments(epochs)?, &finals)?);
        }
        ["ladder", names, seeds, steps] => {
            print!("{}", ladder(&names.split(',').collect::<Vec<_>>(), &numbers(seeds)?, steps.parse()?));
        }
        ["shared", folder, seeds, epoch] => {
            print!("{}", shared(Path::new(folder), &numbers(seeds)?, epoch.parse()?)?);
        }
        ["judge", reference, ref files @ ..] => {
            let mut text = String::new();
            for file in files.iter().filter(|file| !file.starts_with("--")) {
                text += &std::fs::read_to_string(file)?;
            }
            println!("{}", judge::judge(&text, reference, !files.contains(&"--plain"), files.contains(&"--races")));
        }
        _ => return Err("usage: ideal check|ladder|shared|judge|slope|early|later, see race_ideal.rs".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;
    use crate::model::{self, Shape};

    /// Runge and Kutta on the three waves: the time to a level against the closed form.
    #[test]
    fn the_closed_form_is_the_flow() {
        let mut random = Random(7);
        for _ in 0..40 {
            let draws: Vec<f64> = random.normals(6, 0.01).into_iter().map(f64::from).collect();
            let mut waves = [(draws[0], draws[1]), (draws[2], draws[3]), (draws[4], draws[5])];
            let closed = ThreeWaves::new(waves[0], waves[1], waves[2]);
            let level = 1.0;
            let slope = |[read, divide, write]: [Complex; 3]| {
                [times(divide, write), times(read, conjugate(write)), times(read, conjugate(divide))]
            };
            let moved = |waves: [Complex; 3], slope: [Complex; 3], step: f64| {
                [0, 1, 2].map(|role| (waves[role].0 + step * slope[role].0, waves[role].1 + step * slope[role].1))
            };
            let mut time = 0.0;
            while power(waves[0]) < level {
                let size = waves.iter().copied().map(power).sum::<f64>().sqrt();
                let step = 0.002 / size;
                let first = slope(waves);
                let second = slope(moved(waves, first, step / 2.0));
                let third = slope(moved(waves, second, step / 2.0));
                let fourth = slope(moved(waves, third, step));
                waves = [0, 1, 2].map(|role| {
                    let sum = |part: fn(Complex) -> f64| {
                        part(first[role]) + 2.0 * part(second[role]) + 2.0 * part(third[role]) + part(fourth[role])
                    };
                    let (real, imaginary) = (sum(|value| value.0), sum(|value| value.1));
                    (waves[role].0 + step / 6.0 * real, waves[role].1 + step / 6.0 * imaginary)
                });
                time += step;
            }
            let foretold = closed.time(power(waves[0]), 1.0);
            assert!((time / foretold - 1.0).abs() < 1e-3, "{time} {foretold}");
        }
        // Equal amplitudes and matched phases: T = N / (c A), here with rate c / N = 1.
        let even = ThreeWaves::new((0.01, 0.0), (0.01, 0.0), (0.01, 0.0));
        assert!((even.time(f64::INFINITY, 1.0) - 100.0).abs() < 1e-6);
    }

    /// The loss of the real recipe is that of `model.rs`, and the gradient of every recipe is the slope of
    /// its loss along a random direction.
    #[test]
    fn the_gradient_is_the_slope_of_the_loss() {
        let cells = Split::new(3).train[..64].to_vec();
        for (name, recipe) in recipes() {
            let mut network = Network::new(3, Recipe { scale: 1.0, ..recipe });
            // Rows that are no longer unit rows on average, so that the norms matter.
            network.weights.iter_mut().for_each(|value| *value *= 0.7);
            let (loss, gradient) = network.gradient(&cells);
            if recipe == REAL {
                let weights: Vec<f64> = network.weights.iter().copied().map(f64::from).collect();
                let shape = Shape { bound: Some(6.0), ..Shape::new(128, 1, 128) };
                assert!((loss - model::loss(&weights, shape, &cells)).abs() < 1e-3 * loss);
            }
            let direction = Random(5).normals(network.weights.len(), 1.0);
            let mixed: Vec<f32> = direction.iter().zip(&gradient).map(|(noise, pull)| 0.002 * noise + pull).collect();
            let foretold: f64 = mixed.iter().zip(&gradient).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
            let length = mixed.iter().map(|value| f64::from(*value).powi(2)).sum::<f64>().sqrt();
            let step = 0.003 / length;
            let kept = network.weights.clone();
            let mut at = |step: f64| {
                network.weights = kept.clone();
                add(&mut network.weights, &mixed, step as f32);
                network.gradient(&cells).0
            };
            let slope = (at(step) - at(-step)) / (2.0 * step);
            assert!((slope / foretold - 1.0).abs() < 0.02, "{name}: {slope} {foretold}");
        }
    }

    /// The race of small logits pulls as the full cross-entropy does on the whole table when the logits are
    /// small, up to one factor.
    #[test]
    fn the_small_race_is_the_flow_of_small_logits() {
        let recipe = Recipe {
            rows_normalized: false,
            write_normalized: false,
            past: false,
            activation: Activation::Product,
            scale: 0.1,
            ..REAL
        };
        let network = Network::new(3, recipe);
        let whole = network.gradient(&units_table()).1;
        let small = small_gradient(&network.weights, false);
        // Class 0 and the constants of the functions pull on the rows too; compare what the waves pull.
        let waves = |gradient: &[f32]| coefficients(&gradient[..TABLE], WIDTH);
        let (one, two) = (waves(&whole), waves(&small));
        let flat = |waves: &[Vec<Complex>]| waves.iter().flatten().flat_map(|w| [w.0, w.1]).collect::<Vec<f64>>();
        let (one, two) = (flat(&one), flat(&two));
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        let cosine = dot(&one, &two) / (dot(&one, &one) * dot(&two, &two)).sqrt();
        assert!(cosine > 0.99, "{cosine}");
    }

    /// One of `û ∓ ŵ` stays and the other is that of the other seed.
    #[test]
    fn the_sum_or_the_difference_of_the_matrices_stays() {
        let waves = |matrices| unit_waves(&Network::new(4, Recipe { matrices, ..REAL }).functions());
        let own = waves(Matrices::Drawn);
        for (kind, sign) in [(Matrices::KeptDifference, -1.0), (Matrices::KeptSum, 1.0)] {
            let mixed = waves(kind);
            let (one, two) = (own[6][9], mixed[6][9]);
            let part = |waves: [Complex; 3], sign: f64| waves[0].0 + sign * waves[2].0;
            assert!((part(one, sign) - part(two, sign)).abs() < 1e-5);
            assert!((part(one, -sign) - part(two, -sign)).abs() > 1e-3);
        }
    }
    #[test]
    fn ranking_counts_pairs() {
        assert_eq!(ranking(&[3.0, 1.0, 2.0], &[true, false, false]), 1.0);
        assert_eq!(ranking(&[1.0, 1.0], &[true, false]), 0.5);
    }
}
