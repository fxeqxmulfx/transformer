//! Why training finds waves and not a list (`waves/memory.md`). Three readings:
//! - `prices`: on the trained cells alone, how much one unit `u(a) v(b) w(q)` of unit norms pays, for the
//!   waves, for one cell, and for the best unit an ascent finds from random starts;
//! - `follow`: at a checkpoint, the lift of the answer that every cell shares and the lift that only
//!   trained cells have, and how much of the loss gradient pushes each;
//! - `shuffled`: a table with the same answers in random places, which only a list can fit.
//!
//! Units are numbers `1..=96`, indexed by the discrete log, so that `a / b` is `i − j` modulo 96.

use crate::Result;
use crate::data::{self, P, Random, Row, Sampler, Split};
use crate::decompose::Parts;
use crate::engine::{AdamW, State};
use crate::explain::Wave;
use crate::model::{RMS_EPS, Shape, rms_norm};
use crate::spectrum::discrete_log;
use std::path::Path;

/// The order of the group of units.
const ORDER: usize = P - 1;
const THREADS: usize = 3;

/// The table of `a / b` with the answers of its cells `a ≠ 0` shuffled: 97 rows of 96 answers.
pub fn shuffled(seed: u32) -> Vec<u32> {
    let split = Split::new(seed);
    let mut answers = vec![0; P * ORDER];
    for &[a, b, q] in split.train.iter().chain(&split.heldout) {
        answers[a as usize * ORDER + b as usize - 1] = q;
    }
    Random(u64::from(seed) ^ 0x6d656d6f72790001).shuffle(&mut answers[ORDER..]);
    answers
}

/// The table of `a / b`.
fn division() -> Vec<u32> {
    let mut answers = vec![0; P * ORDER];
    let split = Split::new(0);
    split.train.iter().chain(&split.heldout).for_each(|&[a, b, q]| answers[a as usize * ORDER + b as usize - 1] = q);
    answers
}

/// The table `answers` in which the trained cells from the `kept`-th to the `cells`-th have their answers shuffled
/// among themselves (`a = 0` stays): of `a / b`, `kept` cells agree on the waves and the others can only be listed.
pub fn mixed(mut answers: Vec<u32>, seed: u32, kept: usize, cells: usize) -> Vec<u32> {
    let split = Split::new(seed);
    let place = |row: &Row| row[0] as usize * ORDER + row[1] as usize - 1;
    let changed: Vec<&Row> = split.train[kept..cells].iter().filter(|row| row[0] != 0).collect();
    let mut drawn: Vec<u32> = changed.iter().map(|row| answers[place(row)]).collect();
    Random(u64::from(seed) ^ 0x6d656d6f72790003).shuffle(&mut drawn);
    changed.into_iter().zip(drawn).for_each(|(row, answer)| answers[place(row)] = answer);
    answers
}

/// A random Latin square in place of `a / b` for `a ≠ 0`: every answer once in each row and once in each column, as
/// in the table of a group, but no group. The walk of Jacobson and Matthews (1996) over the squares, `96³` moves
/// from the table of `a / b`; row, column and answer are counted from 0 there.
pub fn latin(seed: u32) -> Vec<u32> {
    let mut random = Random(u64::from(seed) ^ 0x6d656d6f72790004);
    let mut below = |bound: usize| ((u128::from(random.next()) * bound as u128) >> 64) as usize;
    let at = |place: [usize; 3]| (place[0] * ORDER + place[1]) * ORDER + place[2];
    let mut cube = vec![0i8; ORDER * ORDER * ORDER];
    (0..ORDER * ORDER).for_each(|cell| cube[cell * ORDER + (cell / ORDER + ORDER - cell % ORDER) % ORDER] = 1);
    // The one place that holds −1, if there is one.
    let mut negative: Option<[usize; 3]> = None;
    let mut moves = 0;
    while moves < ORDER * ORDER * ORDER || negative.is_some() {
        let from = negative.unwrap_or_else(|| {
            loop {
                let place = [0, 1, 2].map(|_| below(ORDER));
                if cube[at(place)] == 0 {
                    break place;
                }
            }
        });
        // Along each axis a place that holds 1: one of one, or one of two through the −1.
        let to = [0, 1, 2].map(|axis| {
            let ones: Vec<usize> = (0..ORDER)
                .filter(|&value| {
                    let mut place = from;
                    place[axis] = value;
                    cube[at(place)] == 1
                })
                .collect();
            ones[below(ones.len())]
        });
        for corner in 0..8 {
            let place = [0, 1, 2].map(|axis| if corner >> axis & 1 == 1 { to[axis] } else { from[axis] });
            cube[at(place)] += if u32::count_ones(corner) % 2 == 0 { 1 } else { -1 };
        }
        negative = (cube[at(to)] < 0).then_some(to);
        moves += 1;
    }
    let answer = |cell: &[i8]| 1 + cell.iter().position(|&value| value == 1).expect("a square") as u32;
    (0..ORDER).map(|_| 0).chain(cube.chunks(ORDER).map(answer)).collect()
}

/// The answers of the table called `name`, or `None` for `a / b` itself: `shuffled`, `latin`, or `mixed-K` and
/// `mixture-K`, where the first `K` of the `cells` trained cells keep `a / b` or the Latin square.
pub fn table(name: &str, seed: u32, cells: usize) -> Result<Option<Vec<u32>>> {
    Ok(match name.split_once('-').unwrap_or((name, "")) {
        ("division", "") => None,
        ("shuffled", "") => Some(shuffled(seed)),
        ("latin", "") => Some(latin(seed)),
        ("mixed", kept) => Some(mixed(division(), seed, kept.parse()?, cells)),
        ("mixture", kept) => Some(mixed(latin(seed), seed, kept.parse()?, cells)),
        _ => return Err("a table is division, shuffled, latin, mixed-KEPT or mixture-KEPT".into()),
    })
}

/// A trained cell with `a ≠ 0` as the discrete logs of `a`, `b` and the answer.
type Cell = [usize; 3];

pub fn cells(rows: &[Row]) -> Vec<Cell> {
    let (_, log) = discrete_log();
    rows.iter().filter(|row| row[0] != 0).map(|row| row.map(|number| log[number as usize])).collect()
}

/// A unit's three signals, each of norm 1.
type Unit = [Vec<f64>; 3];

fn normalize(signal: &mut [f64]) -> f64 {
    let norm = signal.iter().map(|value| value * value).sum::<f64>().sqrt();
    signal.iter_mut().for_each(|value| *value /= norm);
    norm
}

/// `Σ u(a) v(b) w(q)` over the cells in the signal of `role`, the other two held.
fn pull(cells: &[Cell], unit: &Unit, role: usize) -> Vec<f64> {
    let (first, second) = ((role + 1) % 3, (role + 2) % 3);
    let mut sum = vec![0.0; ORDER];
    for cell in cells {
        sum[cell[role]] += unit[first][cell[first]] * unit[second][cell[second]];
    }
    // The softmax does not see a constant added to every logit.
    if role == 2 {
        let mean = sum.iter().sum::<f64>() / ORDER as f64;
        sum.iter_mut().for_each(|value| *value -= mean);
    }
    sum
}

/// Alternating ascent of the pay `Σ u(a) v(b) w(q)` over the cells, from `unit`: the pay it ends with.
pub fn climb(cells: &[Cell], unit: &mut Unit) -> f64 {
    let mut pay = 0.0;
    for _ in 0..2000 {
        let before = pay;
        for role in [2, 0, 1] {
            unit[role] = pull(cells, unit, role);
            pay = normalize(&mut unit[role]);
        }
        if (pay - before).abs() < 1e-9 * pay {
            break;
        }
    }
    pay
}

/// The largest over the frequencies of the least share, over the three signals, of the power at it:
/// 1 for a wave, and near 0 for a list.
pub fn wave_share(unit: &Unit) -> (usize, f64) {
    (1..=ORDER / 2)
        .map(|frequency| {
            let share = |signal: &Vec<f64>| {
                let amplitude = Wave::of(signal, frequency).amplitude;
                amplitude * amplitude * ORDER as f64 / if frequency == ORDER / 2 { 1.0 } else { 2.0 }
            };
            (frequency, unit.iter().map(share).fold(f64::INFINITY, f64::min))
        })
        .max_by(|first, second| first.1.total_cmp(&second.1))
        .expect("there are frequencies")
}

/// What `starts` random units climb to on these cells: their pays, and which end as waves (a common
/// frequency with half of the power of each signal).
pub struct Prices {
    pub pays: Vec<f64>,
    pub waves: Vec<bool>,
}

pub fn prices(cells: &[Cell], starts: usize, seed: u32) -> Prices {
    let mut random = Random(u64::from(seed) ^ 0x6d656d6f72790002);
    let (mut pays, mut waves) = (Vec::new(), Vec::new());
    for _ in 0..starts {
        let mut unit: Unit =
            [0, 1, 2].map(|_| random.normals(ORDER, 1.0).into_iter().map(f64::from).collect::<Vec<_>>());
        unit.iter_mut().for_each(|signal| {
            normalize(signal);
        });
        pays.push(climb(cells, &mut unit));
        waves.push(wave_share(&unit).1 >= 0.5);
    }
    Prices { pays, waves }
}

pub const PRICE_HEADER: &str = "table,seed,cells,unit_cells,wave_pay,best,median,share_of_waves,best_wave,best_list";

/// One row of `PRICE_HEADER`: `wave_pay` is the mean pay of a wave with matched phases,
/// `cells · √48 / 96²`.
pub fn price_row(name: &str, seed: u32, rows: &[Row], starts: usize) -> String {
    let cells = cells(rows);
    let Prices { pays, waves } = prices(&cells, starts, seed);
    let best = |kind: Option<bool>| {
        let kept = pays.iter().zip(&waves).filter(|(_, wave)| kind.is_none_or(|kind| kind == **wave));
        kept.map(|(pay, _)| *pay).fold(0.0, f64::max)
    };
    let mut sorted = pays.clone();
    sorted.sort_by(f64::total_cmp);
    let share = waves.iter().filter(|wave| **wave).count() as f64 / starts as f64;
    format!(
        "{name},{seed},{},{},{:.4},{:.4},{:.4},{share:.4},{:.4},{:.4}",
        rows.len(),
        cells.len(),
        cells.len() as f64 * 48f64.sqrt() / (ORDER * ORDER) as f64,
        best(None),
        sorted[starts / 2],
        best(Some(true)),
        best(Some(false)),
    )
}

/// A one-block network with what its gradient needs, in binary64.
struct Network {
    shape: Shape,
    rows: Vec<Vec<f64>>,
    row_scales: Vec<f64>,
    up: Vec<f64>,
    down: Vec<f64>,
}

/// One cell's forward pass.
struct Pass {
    input: Vec<f64>,
    hidden: Vec<f64>,
    active: Vec<f64>,
    write: Vec<f64>,
    scale: f64,
    output: Vec<f64>,
    logits: Vec<f64>,
}

fn dot(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(x, y)| x * y).sum()
}

fn add(sum: &mut [f64], factor: f64, values: &[f64]) {
    sum.iter_mut().zip(values).for_each(|(sum, value)| *sum += factor * value);
}

/// `J r`: each channel pair turned a quarter.
fn turned(row: &[f64]) -> Vec<f64> {
    row.chunks(2).flat_map(|pair| [-pair[1], pair[0]]).collect()
}

impl Network {
    fn new(weights: &[f64], shape: Shape) -> Self {
        assert!(shape.depth == 1 && !shape.input_norm);
        let raw = |number: usize| &weights[number * shape.width..][..shape.width];
        Self {
            shape,
            rows: (0..P).map(|number| rms_norm(raw(number))).collect(),
            row_scales: (0..P)
                .map(|number| (dot(raw(number), raw(number)) / shape.width as f64 + RMS_EPS).sqrt())
                .collect(),
            up: weights[shape.up(0)..shape.down(0)].to_vec(),
            down: weights[shape.down(0)..].to_vec(),
        }
    }

    fn pass(&self, a: usize, b: usize) -> Pass {
        let Shape { width, hidden: units, .. } = self.shape;
        let mut input = self.rows[a].clone();
        add(&mut input, 1.0, &turned(&self.rows[b]));
        let mut hidden = vec![0.0; units];
        for (value, up) in input.iter().zip(self.up.chunks(units)) {
            add(&mut hidden, *value, up);
        }
        let active: Vec<f64> = hidden.iter().map(|&value| self.shape.activate(value)).collect();
        let mut write = vec![0.0; width];
        for (value, down) in active.iter().zip(self.down.chunks(width)) {
            add(&mut write, *value, down);
        }
        let scale = (dot(&write, &write) / width as f64 + RMS_EPS).sqrt();
        write.iter_mut().for_each(|value| *value /= scale);
        let mut output = input.clone();
        add(&mut output, self.shape.gain(), &write);
        let logits = self.rows.iter().map(|row| dot(row, &output)).collect();
        Pass { input, hidden, active, write, scale, output, logits }
    }

    /// Adds to `gradient` (table by rows `r`, `Up`, `Down`) the pull of `push`, a direction in the logits.
    fn backward(&self, (a, b): (usize, usize), pass: &Pass, push: &[f64], gradient: &mut [f64]) {
        let shape = self.shape;
        let Shape { width, hidden: units, .. } = shape;
        let mut output = vec![0.0; width];
        for (number, &value) in push.iter().enumerate() {
            add(&mut output, value, &self.rows[number]);
            add(&mut gradient[number * width..][..width], value, &pass.output);
        }
        let along = dot(&output, &pass.write) / width as f64;
        let write: Vec<f64> =
            output.iter().zip(&pass.write).map(|(x, w)| shape.gain() * (x - along * w) / pass.scale).collect();
        let slope = |value: f64| (shape.activate(value + 1e-5) - shape.activate(value - 1e-5)) / 2e-5;
        let hidden: Vec<f64> = (0..units)
            .map(|unit| dot(&self.down[unit * width..][..width], &write) * slope(pass.hidden[unit]))
            .collect();
        for (unit, &value) in pass.active.iter().enumerate() {
            add(&mut gradient[shape.down(0) + unit * width..][..width], value, &write);
        }
        let mut input = output;
        for (channel, up) in self.up.chunks(units).enumerate() {
            input[channel] += dot(up, &hidden);
            add(&mut gradient[shape.up(0) + channel * units..][..units], pass.input[channel], &hidden);
        }
        add(&mut gradient[a * width..][..width], 1.0, &input);
        for (channel, value) in turned(&input).into_iter().enumerate() {
            // The transpose of `J` is `−J`.
            gradient[b * width + channel] -= value;
        }
    }

    /// Takes the table's part of `gradient` from the normalized rows back to the weights.
    fn through_rows(&self, gradient: &mut [f64]) {
        let width = self.shape.width;
        for (number, row) in self.rows.iter().enumerate() {
            let part = &mut gradient[number * width..][..width];
            let along = dot(part, row) / width as f64;
            part.iter_mut().zip(row).for_each(|(x, r)| *x = (*x - along * r) / self.row_scales[number]);
        }
    }
}

/// The cross-entropy of a cell and its gradient in the logits, `p − y`.
fn residual(logits: &[f64], answer: usize) -> (f64, Vec<f64>) {
    let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|value| (value - top).exp()).sum();
    let mut probabilities: Vec<f64> = logits.iter().map(|value| (value - top).exp() / sum).collect();
    let loss = top - logits[answer] + sum.ln();
    probabilities[answer] -= 1.0;
    (loss, probabilities)
}

/// What `follow` reads at a checkpoint. The cells are those with `a ≠ 0`.
///
/// The push `y − p` and the logits over the 96 units are cut in three orthogonal parts (`decompose.rs`): the
/// clock, a function of `a / (b q)`, the same for every cell; the pairs, functions of `(a, q)`, of `(b, q)` and of
/// `q`; and the list, what is left, which differs from cell to cell.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// Of the trained and of the held-out cells: the share answered and the mean loss.
    pub right: [f64; 2],
    pub loss: [f64; 2],
    /// For each part of the logits, the mean lift it gives the answer above the mean of the 96 units, on
    /// the trained and on the held-out cells.
    pub lift: [[f64; 2]; 3],
    /// `f(0) − max f(d)` of the clock, and the deviation of the list's part of the logits.
    pub clock_margin: f64,
    pub spread: f64,
    /// The share of each part in the power of the push.
    pub push: [f64; 3],
    /// `|gradient of the part|² / |part|²` in the weights: the loss that a unit of push takes off per step.
    pub gain: [f64; 3],
    /// The first-order loss that a step of length 1 along the part's gradient takes off the trained and the
    /// held-out cells.
    pub drop: [[f64; 2]; 3],
}

pub const HEADER: &str = "run,epoch,cells,train_right,heldout_right,train_loss,heldout_loss,clock_lift_train,\
clock_lift_heldout,pairs_lift_train,pairs_lift_heldout,list_lift_train,list_lift_heldout,clock_margin,spread,\
clock_push,pairs_push,list_push,clock_yield,pairs_yield,list_yield,clock_drop_train,clock_drop_heldout,\
pairs_drop_train,pairs_drop_heldout,list_drop_train,list_drop_heldout";

impl Reading {
    pub fn row(&self, run: &str, epoch: usize, cells: usize) -> String {
        let mut values = Vec::new();
        values.extend(self.right);
        values.extend(self.loss);
        values.extend(self.lift.iter().flatten());
        values.extend([self.clock_margin, self.spread]);
        values.extend(self.push);
        values.extend(self.gain);
        values.extend(self.drop.iter().flatten());
        let values: Vec<String> = values.iter().map(|value| format!("{value:.5e}")).collect();
        format!("{run},{epoch},{cells},{}", values.join(","))
    }
}

/// Runs `work` on each part of `items`, on three threads, and returns what the threads made.
fn spread_out<Item: Sync, Made: Send>(items: &[Item], work: impl Fn(&[Item]) -> Made + Sync) -> Vec<Made> {
    std::thread::scope(|scope| {
        let workers: Vec<_> =
            items.chunks(items.len().div_ceil(THREADS)).map(|part| scope.spawn(|| work(part))).collect();
        workers.into_iter().map(|worker| worker.join().expect("a worker ends")).collect()
    })
}

/// The mean over the units `q` of each cell taken off.
fn centered(mut values: Vec<f64>) -> Vec<f64> {
    for cell in values.chunks_mut(ORDER) {
        let mean = cell.iter().sum::<f64>() / ORDER as f64;
        cell.iter_mut().for_each(|value| *value -= mean);
    }
    values
}

/// Reads the network of `params` trained on `trained`; `heldout` are the cells it never saw.
pub fn follow(params: &[f32], shape: Shape, trained: &[Row], heldout: &[Row]) -> Reading {
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let network = Network::new(&weights, shape);
    let (_, log) = discrete_log();
    let mut number = vec![0; ORDER];
    (1..P).for_each(|value| number[log[value]] = value);
    // Of each cell, by the logs of `a` and `b`: trained 0, held out 1 or neither 2, and its answer.
    let mut table = vec![(2, 0); ORDER * ORDER];
    let mut count = [0.0; 2];
    for (half, rows) in [trained, heldout].into_iter().enumerate() {
        for row in rows.iter().filter(|row| row[0] != 0) {
            table[log[row[0] as usize] * ORDER + log[row[1] as usize]] = (half, row[2] as usize);
            count[half] += 1.0;
        }
    }
    let places: Vec<usize> = (0..ORDER * ORDER).collect();
    let cell = |place: usize| (number[place / ORDER], number[place % ORDER]);

    let all: Vec<Vec<f64>> = spread_out(&places, |part| {
        part.iter().map(|&place| network.pass(cell(place).0, cell(place).1).logits).collect::<Vec<_>>()
    })
    .concat();
    let mut reading = Reading::default();
    let mut push = vec![0.0; ORDER * ORDER * ORDER];
    for (place, logits) in all.iter().enumerate() {
        let (half, answer) = table[place];
        if half < 2 {
            let (loss, slope) = residual(logits, answer);
            let best = (0..P).max_by(|&x, &y| logits[x].total_cmp(&logits[y])).expect("there are classes");
            reading.right[half] += f64::from(u8::from(best == answer)) / count[half];
            reading.loss[half] += loss / count[half];
            if half == 0 {
                (0..ORDER).for_each(|l| push[place * ORDER + l] = slope[number[l]]);
            }
        }
    }
    let logits = centered(all.iter().flat_map(|logits| number.iter().map(|&q| logits[q])).collect());
    let push = centered(push);
    let (logit_parts, push_parts) = (Parts::of(&logits), Parts::of(&push));
    // The clock and the pairs of a tensor at a place.
    let split = |parts: &Parts, place: usize, l: usize| {
        let [clock, bias, first, second] = parts.at(place / ORDER, place % ORDER, l);
        [clock, bias + first + second]
    };
    for (place, &(half, answer)) in table.iter().enumerate() {
        if half < 2 {
            let l = log[answer];
            let [clock, pairs] = split(&logit_parts, place, l);
            let lifts = [clock, pairs, logits[place * ORDER + l] - clock - pairs];
            reading.lift.iter_mut().zip(lifts).for_each(|(sum, lift)| sum[half] += lift / count[half]);
        }
    }
    reading.clock_margin = logit_parts.task_margin().0;
    let powers = |parts: &Parts, values: &[f64]| {
        let ([clock, bias, first, second, rest], whole) = parts.powers(values);
        ([clock, bias + first + second, rest], whole)
    };
    reading.spread = powers(&logit_parts, &logits).0[2].sqrt();
    let (push_powers, whole) = powers(&push_parts, &push);
    reading.push = push_powers.map(|power| power / whole);

    // The gradients of the trained loss cut to the clock and to the pairs, of the whole trained loss and of
    // the held-out loss.
    let pieces = spread_out(&places, |part| {
        let mut gradients = [0, 1, 2, 3].map(|_| vec![0.0; shape.parameters()]);
        for &place in part {
            let (half, answer) = table[place];
            let pass = network.pass(cell(place).0, cell(place).1);
            let mut cuts = [vec![0.0; P], vec![0.0; P]];
            for l in 0..ORDER {
                let values = split(&push_parts, place, l);
                cuts.iter_mut().zip(values).for_each(|(cut, value)| cut[number[l]] = value / count[0]);
            }
            for (cut, gradient) in cuts.iter().zip(&mut gradients) {
                network.backward(cell(place), &pass, cut, gradient);
            }
            if half < 2 {
                let slope: Vec<f64> = residual(&pass.logits, answer).1.iter().map(|x| x / count[half]).collect();
                network.backward(cell(place), &pass, &slope, &mut gradients[2 + half]);
            }
        }
        gradients
    });
    let mut gradients = [0, 1, 2, 3].map(|_| vec![0.0; shape.parameters()]);
    for piece in &pieces {
        gradients.iter_mut().zip(piece).for_each(|(sum, part)| add(sum, 1.0, part));
    }
    gradients.iter_mut().for_each(|gradient| network.through_rows(gradient));
    let [clock, pairs, whole, held] = gradients;
    let list: Vec<f64> = whole.iter().zip(clock.iter().zip(&pairs)).map(|(all, (x, y))| all - x - y).collect();
    for (part, gradient) in [clock, pairs, list].iter().enumerate() {
        let square = dot(gradient, gradient);
        // The sum of the squares of the part of the push that made this gradient.
        let power = push_powers[part] * push.len() as f64 / count[0].powi(2);
        reading.gain[part] = square / power;
        reading.drop[part] = [dot(&whole, gradient) / square.sqrt(), dot(&held, gradient) / square.sqrt()];
    }
    reading
}

/// The trainer of `train` on the CPU, in FP32: the same first weights, minibatches and AdamW. The GPU was
/// shared by many programs, and a run on part of the cells is short enough for one thread.
pub struct Trainer {
    shape: Shape,
    /// The loss is the cross-entropy of the logits over this number. At 1 it is the loss of `train`; above 1 a
    /// cell that is answered goes on pushing.
    pub temperature: f32,
    state: State,
    /// The normalized rows by channel, then by number, and the scales of the rows.
    rows: Vec<Vec<f32>>,
    channels: Vec<Vec<f32>>,
    scales: Vec<f32>,
    /// `Up` by unit, then by channel, and `Down` by channel, then by unit.
    up_by_unit: Vec<f32>,
    down_by_channel: Vec<f32>,
}

fn add_scaled(sum: &mut [f32], factor: f32, values: &[f32]) {
    sum.iter_mut().zip(values).for_each(|(sum, value)| *sum += factor * value);
}

fn transposed(values: &[f32], columns: usize) -> Vec<f32> {
    let lines = values.len() / columns;
    (0..columns).flat_map(|column| (0..lines).map(move |line| values[line * columns + column])).collect()
}

/// What a cell's forward pass leaves for its backward pass.
struct Activity {
    input: Vec<f32>,
    active: Vec<f32>,
    slope: Vec<f32>,
    write: Vec<f32>,
    scale: f32,
    output: Vec<f32>,
    logits: Vec<f32>,
}

impl Trainer {
    pub fn new(shape: Shape, params: Vec<f32>) -> Self {
        let count = params.len();
        assert!(shape.depth == 1 && !shape.input_norm && count == shape.parameters());
        let state =
            State { params, moments: vec![0.0; count], variances: vec![0.0; count], maxima: Vec::new(), step: 0 };
        let mut trainer = Self {
            shape,
            temperature: 1.0,
            state,
            rows: Vec::new(),
            channels: Vec::new(),
            scales: Vec::new(),
            up_by_unit: Vec::new(),
            down_by_channel: Vec::new(),
        };
        trainer.prepare();
        trainer
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    /// The copies of the weights that the passes read.
    fn prepare(&mut self) {
        let Shape { width, hidden, .. } = self.shape;
        let weights = &self.state.params;
        let table = weights[..P * width].chunks(width);
        self.scales = table
            .clone()
            .map(|row| (row.iter().map(|value| value * value).sum::<f32>() / width as f32 + RMS_EPS as f32).sqrt())
            .collect();
        self.rows =
            table.zip(&self.scales).map(|(row, scale)| row.iter().map(|value| value / scale).collect()).collect();
        self.channels = (0..width).map(|channel| self.rows.iter().map(|row| row[channel]).collect()).collect();
        self.up_by_unit = transposed(&weights[self.shape.up(0)..self.shape.down(0)], hidden);
        self.down_by_channel = transposed(&weights[self.shape.down(0)..], width);
    }

    fn forward(&self, row: &Row) -> Activity {
        let Shape { width, hidden: units, .. } = self.shape;
        let (up, down) = (&self.state.params[self.shape.up(0)..], &self.state.params[self.shape.down(0)..]);
        let mut input = self.rows[row[0] as usize].clone();
        for (pair, turned) in input.chunks_mut(2).zip(self.rows[row[1] as usize].chunks(2)) {
            pair[0] -= turned[1];
            pair[1] += turned[0];
        }
        let mut active = vec![0.0; units];
        for (value, up) in input.iter().zip(up.chunks(units)) {
            add_scaled(&mut active, *value, up);
        }
        let bound = self.shape.bound.map(|bound| bound as f32);
        let mut slope = vec![0.0; units];
        for (value, slope) in active.iter_mut().zip(&mut slope) {
            let gate = 1.0 / (1.0 + (-*value).exp());
            let (odd, odd_slope) = match bound {
                Some(bound) => {
                    let turn = (*value / bound).tanh();
                    (bound * turn, 1.0 - turn * turn)
                }
                None => (*value, 1.0),
            };
            *slope = odd_slope * gate + odd * gate * (1.0 - gate);
            *value = odd * gate;
        }
        let mut write = vec![0.0; width];
        for (value, down) in active.iter().zip(down.chunks(width)) {
            add_scaled(&mut write, *value, down);
        }
        let square: f32 = write.iter().map(|value| value * value).sum();
        let scale = (square / width as f32 + RMS_EPS as f32).sqrt();
        write.iter_mut().for_each(|value| *value /= scale);
        let mut output = input.clone();
        add_scaled(&mut output, self.shape.gain() as f32, &write);
        let mut logits = vec![0.0; P];
        for (value, channel) in output.iter().zip(&self.channels) {
            add_scaled(&mut logits, *value, channel);
        }
        Activity { input, active, slope, write, scale, output, logits }
    }

    /// The mean gradient of the cross-entropy of `batch`.
    pub fn gradient(&self, batch: &[Row]) -> Vec<f32> {
        let shape = self.shape;
        let Shape { width, hidden: units, .. } = shape;
        let mut gradient = vec![0.0; shape.parameters()];
        let part = 1.0 / (batch.len() as f32 * self.temperature);
        for row in batch {
            let pass = self.forward(row);
            let top = pass.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut push: Vec<f32> = pass.logits.iter().map(|value| ((value - top) / self.temperature).exp()).collect();
            let sum: f32 = push.iter().sum();
            push.iter_mut().for_each(|value| *value *= part / sum);
            push[row[2] as usize] -= part;
            let mut back = vec![0.0; width];
            for (number, &value) in push.iter().enumerate() {
                add_scaled(&mut back, value, &self.rows[number]);
                add_scaled(&mut gradient[number * width..][..width], value, &pass.output);
            }
            let along: f32 = back.iter().zip(&pass.write).map(|(x, y)| x * y).sum::<f32>() / width as f32;
            let factor = shape.gain() as f32 / pass.scale;
            let write: Vec<f32> = back.iter().zip(&pass.write).map(|(x, y)| factor * (x - along * y)).collect();
            let mut hidden = vec![0.0; units];
            for (value, down) in write.iter().zip(self.down_by_channel.chunks(units)) {
                add_scaled(&mut hidden, *value, down);
            }
            hidden.iter_mut().zip(&pass.slope).for_each(|(value, slope)| *value *= slope);
            for (value, down) in pass.active.iter().zip(gradient[shape.down(0)..].chunks_mut(width)) {
                add_scaled(down, *value, &write);
            }
            for (value, up) in hidden.iter().zip(self.up_by_unit.chunks(width)) {
                add_scaled(&mut back, *value, up);
            }
            for (value, up) in pass.input.iter().zip(gradient[shape.up(0)..shape.down(0)].chunks_mut(units)) {
                add_scaled(up, *value, &hidden);
            }
            add_scaled(&mut gradient[row[0] as usize * width..][..width], 1.0, &back);
            for (pair, back) in gradient[row[1] as usize * width..][..width].chunks_mut(2).zip(back.chunks(2)) {
                pair[0] += back[1];
                pair[1] -= back[0];
            }
        }
        for (number, row) in self.rows.iter().enumerate() {
            let line = &mut gradient[number * width..][..width];
            let along: f32 = line.iter().zip(row).map(|(x, y)| x * y).sum::<f32>() / width as f32;
            line.iter_mut().zip(row).for_each(|(x, y)| *x = (*x - along * y) / self.scales[number]);
        }
        gradient
    }

    /// One AdamW update as the kernel `adamw` of `gpu.rs` makes it.
    pub fn update(&mut self, batch: &[Row], adamw: AdamW) {
        let gradient = self.gradient(batch);
        let state = &mut self.state;
        state.step += 1;
        let step = state.step as i32;
        let speed = (adamw.rate / (1.0 - adamw.beta1.powi(step))) as f32;
        let shrink = (1.0 - adamw.rate * adamw.decay) as f32;
        let root = (1.0 - adamw.beta2.powi(step)).sqrt() as f32;
        let (first, second) = ((1.0 - adamw.beta1) as f32, (1.0 - adamw.beta2) as f32);
        let moments = state.moments.iter_mut().zip(&mut state.variances);
        for ((weight, (moment, variance)), slope) in state.params.iter_mut().zip(moments).zip(&gradient) {
            *moment += first * (slope - *moment);
            *variance = *variance * adamw.beta2 as f32 + second * (slope * slope);
            *weight = *weight * shrink - *moment * speed / (variance.sqrt() / root + adamw.epsilon as f32);
        }
        self.prepare();
    }

    /// How many of `rows` are answered, and their mean cross-entropy at the temperature of the trainer.
    pub fn score(&self, rows: &[Row]) -> (usize, f64) {
        let (mut right, mut loss) = (0, 0.0);
        for row in rows {
            let logits = self.forward(row).logits;
            let answer = logits[row[2] as usize];
            let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            right += usize::from(answer == top);
            let over = |value: f32| f64::from(value - top) / f64::from(self.temperature);
            // `ln_1p` keeps the digits of a loss under the rounding of 1.
            let others = logits.iter().map(|&value| over(value).exp()).sum::<f64>() - 1.0;
            loss += others.ln_1p() - over(answer);
        }
        (right, loss / rows.len() as f64)
    }
}

pub const CURVE_HEADER: &str = "table,seed,cells,updates,train_right,train_loss,heldout_right,heldout_loss";

/// How `train` trains: `updates` at most, scoring after every `between` of them; the loss has the temperature `heat.0`
/// after the update `heat.1`, and 1 before.
#[derive(Clone, Copy)]
pub struct Course {
    pub adamw: AdamW,
    pub updates: usize,
    pub between: usize,
    pub heat: (f32, usize),
}

/// Trains `seed` on `split` until 99% of the held-out cells are right, or to the end of `course`; saves the state at
/// the updates in `kept` to `folder/e*.bin`.
pub fn train(
    (name, seed, shape): (&str, u32, Shape),
    (split, course): (&Split, Course),
    (folder, kept): (&Path, &[usize]),
) -> Result<Vec<String>> {
    let mut trainer = Trainer::new(shape, data::initial(seed, shape.width, shape.depth, shape.hidden));
    let mut sampler = Sampler::new(seed, split.train.len());
    let mut lines = Vec::new();
    std::fs::create_dir_all(folder)?;
    for update in 1..=course.updates {
        trainer.temperature = if update > course.heat.1 { course.heat.0 } else { 1.0 };
        let batch: Vec<Row> = sampler.next().iter().map(|&place| split.train[place]).collect();
        trainer.update(&batch, course.adamw);
        if kept.contains(&update) {
            trainer.state().save(&folder.join(format!("e{update:05}.bin")))?;
        }
        if update % course.between == 0 {
            trainer.temperature = 1.0;
            let ((train, train_loss), (heldout, heldout_loss)) =
                (trainer.score(&split.train), trainer.score(&split.heldout));
            let cells = split.train.len();
            lines.push(format!("{name},{seed},{cells},{update},{train},{train_loss:.6e},{heldout},{heldout_loss:.6e}"));
            if 100 * heldout >= 99 * split.heldout.len() && kept.iter().all(|&kept| kept <= update) {
                break;
            }
        }
    }
    Ok(lines)
}

pub const PUSH_HEADER: &str = "run,updates,cells,temperature,loss,gradient,moment,step";

/// Whether the trained cells still push the network of a saved state (`PUSH_HEADER`): their loss at `temperature`, the
/// length of its gradient, the length of Adam's mean gradient and the mean size of Adam's step over the rate.
pub fn push_left(state: State, shape: Shape, (rows, temperature): (&[Row], f32)) -> String {
    let count = state.params.len() as f64;
    let (first, second) = (1.0 - 0.9f64.powi(state.step as i32), 1.0 - 0.98f64.powi(state.step as i32));
    let length = |values: &[f32]| values.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt();
    let step = |(moment, variance): (&f32, &f32)| {
        (f64::from(*moment) / first).abs() / ((f64::from(*variance) / second).sqrt() + 1e-8)
    };
    let steps = state.moments.iter().zip(&state.variances).map(step).sum::<f64>() / count;
    let moment = length(&state.moments) / first;
    let mut trainer = Trainer::new(shape, state.params);
    trainer.temperature = temperature;
    let loss = trainer.score(rows).1;
    format!("{temperature},{loss:.4e},{:.4e},{moment:.4e},{steps:.4e}", length(&trainer.gradient(rows)))
}

/// The lift that waves give the answer, of a row of `HEADER`: a list that lifts only the trained cells, a share
/// `s` of the table, by `x` has the clock lift `s x` and on them the list lift `(1 − s) x`, so the waves are the
/// clock lift less `s / (1 − s)` of the list lift. At least 0.001, for the logarithm.
fn waves_lift(cells: f64, clock: f64, list: f64) -> f64 {
    // The trained cells with `a ≠ 0`, 96 of 97 on average, as a share of the 96² of the table.
    let share = cells / (P * ORDER) as f64;
    (clock - share / (1.0 - share) * list).max(1e-3)
}

pub const RACE_HEADER: &str = "run,train50,train99,heldout50,last,waves_at_train99,waves_at_450,waves_at_1000";

/// One row of `RACE_HEADER` for each run of `curves` (the file of `train`) whose saved states are read in
/// `readings` (files of `follow`): the updates to half and to 99% of the trained cells and to half of the
/// held-out ones, and the waves then, between two saved states in the logarithm.
pub fn race(curves: &str, readings: &[String]) -> Vec<String> {
    let fields = |line: &str| line.split(',').map(str::to_string).collect::<Vec<_>>();
    let number = |text: &str| text.parse::<f64>().unwrap_or(f64::NAN);
    let mut waves: std::collections::BTreeMap<String, Vec<(f64, f64)>> = Default::default();
    for line in readings.iter().flat_map(|text| text.lines()).filter(|line| !line.starts_with("run,")) {
        let line = fields(line);
        let lift = waves_lift(number(&line[2]), number(&line[7]), number(&line[11]));
        waves.entry(line[0].clone()).or_default().push((number(&line[1]), lift));
    }
    let mut runs: std::collections::BTreeMap<String, Vec<[f64; 3]>> = Default::default();
    for line in curves.lines().skip(1) {
        let line = fields(line);
        let (trained, heldout) = (number(&line[4]) / number(&line[2]), number(&line[6]) / data::HALF as f64);
        runs.entry(format!("{}-{}-s{}-", line[0], line[2], line[1])).or_default().push([
            number(&line[3]),
            trained,
            heldout,
        ]);
    }
    let mut lines = Vec::new();
    for (run, points) in runs {
        let Some(states) = waves.get(&run).filter(|states| states.len() > 1) else { continue };
        let first = |part: usize, share: f64| points.iter().find(|point| point[part] >= share).map(|point| point[0]);
        let at = |update: f64| {
            let place = states.iter().position(|state| state.0 >= update).unwrap_or(states.len() - 1).max(1);
            let ((start, low), (end, high)) = (states[place - 1], states[place]);
            low * (high / low).powf((update - start) / (end - start))
        };
        let text = |update: Option<f64>| update.map_or(String::new(), |update| update.to_string());
        lines.push(format!(
            "{run},{},{},{},{},{:.3},{:.3},{:.3}",
            text(first(1, 0.5)),
            text(first(1, 0.99)),
            text(first(2, 0.5)),
            points[points.len() - 1][0],
            first(1, 0.99).map_or(f64::NAN, at),
            at(450.0),
            at(1000.0)
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::HALF;
    use crate::model;

    fn wave(frequency: usize, phase: f64) -> Vec<f64> {
        let angle = |place: usize| std::f64::consts::TAU * (frequency * place) as f64 / ORDER as f64 + phase;
        let mut signal: Vec<f64> = (0..ORDER).map(|place| angle(place).cos()).collect();
        normalize(&mut signal);
        signal
    }

    /// On the whole table a wave with matched phases pays `√48` and a unit made for one cell pays 1, so
    /// that a wave is paid by `96² / √48 = 1330` cells what a list gets from one cell each.
    #[test]
    fn a_wave_pays_the_root_of_48_and_a_cell_pays_one() {
        let split = Split::new(11);
        let whole: Vec<Row> = split.train.iter().chain(&split.heldout).copied().collect();
        let cells = cells(&whole);
        assert_eq!(cells.len(), ORDER * ORDER);
        let pay = |unit: &Unit| dot(&pull(&cells, unit, 2), &unit[2]);
        let unit = [wave(7, 1.0), wave(7, 0.4), wave(7, 0.6)];
        assert!((pay(&unit) - 48f64.sqrt()).abs() < 1e-9);
        assert!(wave_share(&unit).0 == 7 && (wave_share(&unit).1 - 1.0).abs() < 1e-9);
        let single = |place: usize| (0..ORDER).map(|other| f64::from(u8::from(other == place))).collect::<Vec<_>>();
        let unit = [single(5), single(2), single(3)];
        assert!((pay(&unit) - (1.0 - 1.0 / 96.0)).abs() < 1e-9 && wave_share(&unit).1 < 0.05);
    }

    #[test]
    fn a_shuffled_table_keeps_the_count_of_each_answer() {
        let answers = shuffled(11);
        assert!(answers[..ORDER].iter().all(|&answer| answer == 0));
        assert!((1..P as u32).all(|q| answers[ORDER..].iter().filter(|&&answer| answer == q).count() == ORDER));
    }

    /// A random Latin square has every answer once in each row and column, and it is not the table of `a / b`: a wave
    /// climbs down to a list there. `mixed` keeps the first cells and the held-out ones.
    #[test]
    fn a_latin_square_and_a_mixed_table_keep_what_they_should() {
        let split = Split::new(11);
        let place = |row: &Row| row[0] as usize * ORDER + row[1] as usize - 1;
        let answers = latin(11);
        assert!(answers[..ORDER].iter().all(|&answer| answer == 0));
        let every: Vec<u32> = (1..P as u32).collect();
        for line in 0..ORDER {
            let mut row: Vec<u32> = (0..ORDER).map(|column| answers[(line + 1) * ORDER + column]).collect();
            let mut column: Vec<u32> = (0..ORDER).map(|row| answers[(row + 1) * ORDER + line]).collect();
            row.sort_unstable();
            column.sort_unstable();
            assert!(row == every && column == every);
        }
        let relabeled: Vec<Row> = split.train.iter().map(|row| [row[0], row[1], answers[place(row)]]).collect();
        let agreeing = relabeled.iter().zip(&split.train).filter(|(new, old)| new[0] != 0 && new[2] == old[2]).count();
        assert!(agreeing < 100, "{agreeing}");
        let mut unit = [wave(7, 1.0), wave(7, 0.4), wave(7, 0.6)];
        climb(&cells(&relabeled), &mut unit);
        assert!(wave_share(&unit).1 < 0.5);

        let square = answers;
        let answers = table("mixture-1000", 11, 3000).unwrap().unwrap();
        let same = |rows: &[Row]| rows.iter().filter(|row| answers[place(row)] == square[place(row)]).count();
        assert!(same(&split.train[..1000]) == 1000 && same(&split.heldout) == HALF);
        assert!(same(&split.train[1000..3000]) < 100);
        let answers = mixed(division(), 11, 1000, 3000);
        let same = |rows: &[Row]| rows.iter().filter(|row| answers[place(row)] == row[2]).count();
        assert!(same(&split.train[..1000]) == 1000 && same(&split.heldout) == HALF);
        assert!(same(&split.train[3000..]) == HALF - 3000 && same(&split.train[1000..3000]) < 100);
        assert!(table("mixed-1000", 11, 3000).unwrap() == Some(answers) && table("division", 11, 1).unwrap().is_none());
        assert!(table("other", 11, 1).is_err());
    }

    /// The gradient matches central differences of the loss of `model.rs`, and its two parts add up.
    #[test]
    fn the_gradient_matches_the_reference() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(8, 1, 12) };
        let params = data::initial(11, 8, 1, 12);
        let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
        let network = Network::new(&weights, shape);
        let rows = [[92, 1, 92], [7, 7, 1], [96, 95, 50], [5, 1, 5]];
        let mut gradient = vec![0.0; shape.parameters()];
        for [a, b, q] in rows {
            let pass = network.pass(a, b);
            let reference = model::logits(&weights, shape, a as u32, b as u32);
            assert!(pass.logits.iter().zip(&reference).all(|(x, y)| (x - y).abs() < 1e-9));
            let (_, push) = residual(&pass.logits, q);
            network.backward((a, b), &pass, &push, &mut gradient);
        }
        network.through_rows(&mut gradient);
        let direction = |place: usize| (((place * 17 + 5) % 23) as f64 - 11.0) / 11.0;
        let table = rows.map(|row| row.map(|value| value as u32));
        let at = |step: f64| {
            let moved: Vec<f64> = weights.iter().enumerate().map(|(i, x)| x + step * direction(i)).collect();
            model::loss(&moved, shape, &table) * rows.len() as f64
        };
        let numerical = (at(1e-6) - at(-1e-6)) / 2e-6;
        let analytic: f64 = gradient.iter().enumerate().map(|(i, x)| x * direction(i)).sum();
        assert!((analytic - numerical).abs() < 1e-5 * numerical.abs(), "{analytic} {numerical}");
    }

    /// At a temperature the trainer's gradient is that of the cross-entropy of the logits over it.
    #[test]
    fn a_temperature_divides_the_logits() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(8, 1, 12) };
        let params = data::initial(11, 8, 1, 12);
        let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
        let network = Network::new(&weights, shape);
        let pass = network.pass(92, 1);
        let cooled: Vec<f64> = pass.logits.iter().map(|value| value / 4.0).collect();
        let push: Vec<f64> = residual(&cooled, 50).1.iter().map(|value| value / 4.0).collect();
        let mut expected = vec![0.0; shape.parameters()];
        network.backward((92, 1), &pass, &push, &mut expected);
        network.through_rows(&mut expected);
        let mut trainer = Trainer::new(shape, params);
        trainer.temperature = 4.0;
        let loss = trainer.score(&[[92, 1, 50]]).1;
        assert!((loss - residual(&cooled, 50).0).abs() < 1e-3 * loss, "{loss}");
        let largest = expected.iter().fold(0.0, |top: f64, value| top.max(value.abs()));
        for (value, expected) in trainer.gradient(&[[92, 1, 50]]).iter().zip(&expected) {
            assert!((f64::from(*value) - expected).abs() < 1e-4 * largest, "{value} {expected}");
        }
    }

    /// The trainer's gradient is the one checked above, and its first update moves each weight by the rate.
    #[test]
    fn the_trainer_has_the_same_gradient() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(8, 1, 12) };
        let params = data::initial(11, 8, 1, 12);
        let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
        let network = Network::new(&weights, shape);
        let batch = [[92, 1, 92], [7, 7, 1], [0, 9, 0], [96, 95, 50], [5, 1, 5]];
        let mut expected = vec![0.0; shape.parameters()];
        for [a, b, q] in batch {
            let pass = network.pass(a as usize, b as usize);
            let (_, mut push) = residual(&pass.logits, q as usize);
            push.iter_mut().for_each(|value| *value /= batch.len() as f64);
            network.backward((a as usize, b as usize), &pass, &push, &mut expected);
        }
        network.through_rows(&mut expected);
        let mut trainer = Trainer::new(shape, params.clone());
        let gradient = trainer.gradient(&batch);
        let largest = expected.iter().fold(0.0, |top: f64, value| top.max(value.abs()));
        for (value, expected) in gradient.iter().zip(&expected) {
            assert!((f64::from(*value) - expected).abs() < 1e-4 * largest, "{value} {expected}");
        }
        trainer.update(&batch, AdamW { rate: 1e-3, decay: 0.0, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 });
        for ((new, old), slope) in trainer.state().params.iter().zip(&params).zip(&gradient) {
            assert!(slope.abs() < 1e-4 || (new - old + 1e-3 * slope.signum()).abs() < 1e-5);
        }
    }

    /// A pure list has no waves, and the time of a run and its waves are read between two saved states.
    #[test]
    fn the_race_is_read_from_the_curves_and_the_states() {
        let share = 4656.0 / 9312.0;
        assert!(waves_lift(4656.0, share * 3.0, (1.0 - share) * 3.0) <= 1e-3);
        let curves =
            "header\ndivision,11,100,400,40,1,0,1\ndivision,11,100,500,99,1,10,1\ndivision,11,100,600,100,1,2328,1\n";
        let state = |update: usize, clock: f64| format!("division-100-s11-,{update},100,0,0,0,0,{clock},0,0,0,0,0\n");
        let readings = [state(300, 1.0), state(700, 4.0)].concat();
        let expected = "division-100-s11-,500,500,600,600,2.000,1.682,11.314";
        assert_eq!(race(curves, &[readings]), [expected]);
    }

    /// At equal residuals the shared part of the push has the share `cells / 96²` of its power.
    #[test]
    fn the_shared_part_of_the_first_push_is_the_share_of_the_cells() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(8, 1, 12) };
        let split = Split::new(11);
        let mut params = data::initial(11, 8, 1, 12);
        // Rows almost equal, so that every candidate has almost the same probability.
        for number in 1..P {
            for channel in 0..8 {
                params[number * 8 + channel] = params[channel] + 1e-4 * params[number * 8 + channel];
            }
        }
        let reading = follow(&params, shape, &split.train, &split.heldout);
        let cells = split.train.iter().filter(|row| row[0] != 0).count();
        let expected = cells as f64 / (ORDER * ORDER) as f64;
        assert_eq!(split.train.len(), HALF);
        assert!((reading.push[0] - expected).abs() < 0.01, "{} {expected}", reading.push[0]);
    }
}
