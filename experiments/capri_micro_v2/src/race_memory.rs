//! Why training finds waves and not a list (`waves/memory.md`). Three readings:
//! - `prices`: on the trained cells alone, how much one unit `u(a) v(b) w(q)` of unit norms pays, for the
//!   waves, for one cell, and for the best unit an ascent finds from random starts;
//! - `follow`: at a checkpoint, the lift of the answer that every cell shares and the lift that only
//!   trained cells have, and how much of the loss gradient pushes each;
//! - `shuffled`: a table with the same answers in random places, which only a list can fit.
//!
//! Units are numbers `1..=96`, indexed by the discrete log, so that `a / b` is `i − j` modulo 96.

use crate::data::{P, Random, Row, Split};
use crate::explain::Wave;
use crate::model::{RMS_EPS, Shape, rms_norm};
use crate::spectrum::discrete_log;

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
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// Of the trained and of the held-out cells: the share answered, the mean loss, and the mean over
    /// them of the answer's logit less the mean logit of the 96 units.
    pub right: [f64; 2],
    pub loss: [f64; 2],
    pub lift: [f64; 2],
    /// `f(0) − max f(d)` of the clock `f(d)`, the mean logit over the held-out cells at `a / (b q) = 5^d`,
    /// and the deviation of a held-out cell's logits from it.
    pub clock_margin: f64,
    pub spread: f64,
    /// The share of the push `y − p` (0 on the held-out cells) that is the same for all cells, in the
    /// logits and in the weights: of the squared norm, `|shared|² / (|shared|² + |own|²)`.
    pub push_share: f64,
    pub gradient_share: f64,
    pub cosine: f64,
    /// The first-order loss that a step of length 1 along the shared part and along the rest takes off
    /// the trained cells, then off the held-out cells.
    pub gain: [[f64; 2]; 2],
}

pub const HEADER: &str = "run,epoch,cells,train_right,heldout_right,train_loss,heldout_loss,train_lift,heldout_lift,\
memory,clock_margin,spread,push_share,gradient_share,cosine,shared_gain_train,shared_gain_heldout,own_gain_train,\
own_gain_heldout";

impl Reading {
    /// The lift that only trained cells have.
    pub fn memory(&self) -> f64 {
        self.lift[0] - self.lift[1]
    }

    pub fn row(&self, run: &str, epoch: usize, cells: usize) -> String {
        let Self { right, loss, lift, clock_margin, spread, push_share, gradient_share, cosine, gain } = self;
        format!(
            "{run},{epoch},{cells},{:.5},{:.5},{:.5e},{:.5e},{:.4},{:.4},{:.4},{clock_margin:.4},{spread:.4},\
             {push_share:.4},{gradient_share:.4},{cosine:.4},{:.4e},{:.4e},{:.4e},{:.4e}",
            right[0],
            right[1],
            loss[0],
            loss[1],
            lift[0],
            lift[1],
            self.memory(),
            gain[0][0],
            gain[0][1],
            gain[1][0],
            gain[1][1]
        )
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

/// Reads the network of `params` trained on `trained`; `heldout` are the cells it never saw.
pub fn follow(params: &[f32], shape: Shape, trained: &[Row], heldout: &[Row]) -> Reading {
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let network = Network::new(&weights, shape);
    let (_, log) = discrete_log();
    let mut number = vec![0; ORDER];
    (1..P).for_each(|value| number[log[value]] = value);
    let offset = |row: &Row, l: usize| (log[row[0] as usize] + 2 * ORDER - log[row[1] as usize] - l) % ORDER;
    // The cells, the trained ones first.
    let units = |rows: &[Row]| rows.iter().filter(|row| row[0] != 0).copied().collect::<Vec<Row>>();
    let (trained, heldout) = (units(trained), units(heldout));
    let count = [trained.len(), heldout.len()];
    let all: Vec<(usize, Row)> =
        trained.iter().map(|&row| (0, row)).chain(heldout.iter().map(|&row| (1, row))).collect();

    // First pass: the scores, the clock of the held-out cells and the part of the push all cells share.
    struct Sums {
        right: [f64; 2],
        loss: [f64; 2],
        lift: [f64; 2],
        clock: Vec<f64>,
        squares: f64,
        shared: Vec<f64>,
        push: f64,
    }
    let parts = spread_out(&all, |part| {
        let mut sums = Sums {
            right: [0.0; 2],
            loss: [0.0; 2],
            lift: [0.0; 2],
            clock: vec![0.0; ORDER],
            squares: 0.0,
            shared: vec![0.0; ORDER],
            push: 0.0,
        };
        for (half, row) in part {
            let answer = row[2] as usize;
            let logits = network.pass(row[0] as usize, row[1] as usize).logits;
            let (loss, push) = residual(&logits, answer);
            let mean = logits[1..].iter().sum::<f64>() / ORDER as f64;
            let best = (0..P).max_by(|&x, &y| logits[x].total_cmp(&logits[y])).expect("there are classes");
            sums.right[*half] += f64::from(u8::from(best == answer));
            sums.loss[*half] += loss;
            sums.lift[*half] += logits[answer] - mean;
            for l in 0..ORDER {
                if *half == 0 {
                    sums.shared[offset(row, l)] += push[number[l]];
                } else {
                    let value = logits[number[l]] - mean;
                    sums.clock[offset(row, l)] += value;
                    sums.squares += value * value;
                }
            }
            if *half == 0 {
                sums.push += dot(&push, &push);
            }
        }
        sums
    });
    let mut reading = Reading::default();
    let (mut clock, mut shared, mut squares, mut push_power) = (vec![0.0; ORDER], vec![0.0; ORDER], 0.0, 0.0);
    for part in parts {
        for half in 0..2 {
            reading.right[half] += part.right[half] / count[half] as f64;
            reading.loss[half] += part.loss[half] / count[half] as f64;
            reading.lift[half] += part.lift[half] / count[half] as f64;
        }
        add(&mut clock, 1.0 / count[1] as f64, &part.clock);
        // The mean over all 96² cells of the push of the trained ones.
        add(&mut shared, 1.0 / (ORDER * ORDER) as f64, &part.shared);
        squares += part.squares / count[1] as f64;
        push_power += part.push;
    }
    reading.clock_margin = clock[0] - clock[1..].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    reading.spread = ((squares - dot(&clock, &clock)) / ORDER as f64).max(0.0).sqrt();
    reading.push_share = dot(&shared, &shared) * (ORDER * ORDER) as f64 / push_power;

    // Second pass: the gradient of the trained loss, of its shared part, and of the held-out loss.
    let full: Vec<(usize, Row)> = if trained.len() + heldout.len() == ORDER * ORDER {
        all
    } else {
        let seen: std::collections::HashSet<[u32; 2]> = trained.iter().map(|row| [row[0], row[1]]).collect();
        let held: std::collections::HashSet<[u32; 2]> = heldout.iter().map(|row| [row[0], row[1]]).collect();
        let answers: std::collections::HashMap<[u32; 2], u32> =
            trained.iter().chain(&heldout).map(|row| ([row[0], row[1]], row[2])).collect();
        (1..P as u32)
            .flat_map(|a| (1..P as u32).map(move |b| [a, b]))
            .map(|cell| {
                let half = if seen.contains(&cell) { 0 } else if held.contains(&cell) { 1 } else { 2 };
                (half, [cell[0], cell[1], answers.get(&cell).copied().unwrap_or(0)])
            })
            .collect()
    };
    let pieces = spread_out(&full, |part| {
        let mut gradients = [0, 1, 2].map(|_| vec![0.0; shape.parameters()]);
        let mut common = vec![0.0; P];
        for (half, row) in part {
            let cell = (row[0] as usize, row[1] as usize);
            let pass = network.pass(cell.0, cell.1);
            (0..ORDER).for_each(|l| common[number[l]] = shared[offset(row, l)] / count[0] as f64);
            network.backward(cell, &pass, &common, &mut gradients[1]);
            if *half < 2 {
                let (_, mut push) = residual(&pass.logits, row[2] as usize);
                push.iter_mut().for_each(|value| *value /= count[*half] as f64);
                network.backward(cell, &pass, &push, &mut gradients[2 * half]);
            }
        }
        gradients
    });
    let mut gradients = [0, 1, 2].map(|_| vec![0.0; shape.parameters()]);
    for piece in &pieces {
        gradients.iter_mut().zip(piece).for_each(|(sum, part)| add(sum, 1.0, part));
    }
    gradients.iter_mut().for_each(|gradient| network.through_rows(gradient));
    let [whole, common, held] = gradients;
    let own: Vec<f64> = whole.iter().zip(&common).map(|(x, y)| x - y).collect();
    let norms = [dot(&common, &common).sqrt(), dot(&own, &own).sqrt()];
    reading.gradient_share = norms[0].powi(2) / (norms[0].powi(2) + norms[1].powi(2));
    reading.cosine = dot(&common, &own) / (norms[0] * norms[1]);
    reading.gain = [
        [dot(&whole, &common) / norms[0], dot(&held, &common) / norms[0]],
        [dot(&whole, &own) / norms[1], dot(&held, &own) / norms[1]],
    ];
    reading
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{self, HALF};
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
        assert!((reading.push_share - expected).abs() < 0.01, "{} {expected}", reading.push_share);
    }
}
