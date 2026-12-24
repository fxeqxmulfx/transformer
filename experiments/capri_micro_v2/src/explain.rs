//! S15 of `task.md`: how a one-block network divides, by changing it and counting the right answers.
//!
//! At depth 1 the logits are exactly
//!
//! ```text
//! z_q(a, b) = ⟨r_a, r_q⟩ + ⟨J r_b, r_q⟩ + (g / s) Σ_k f(u_k(a) + v_k(b)) w_k(q),
//! ```
//!
//! with `u_k(a) = Up_k · r_a`, `v_k(b) = Up_k · J r_b`, `w_k(q) = Down_k · r_q` and `s` the RMS of the
//! cell's raw write. The activation `f` is SiLU, or bounded-silu under `--bound`. `Network` holds these
//! tables, and a test changes them:
//! - the rows `r`, split over the discrete log into a constant and 48 frequencies, are filtered or
//!   turned in one role (numerator, divisor, candidate) or in all three;
//! - the units are cut to one frequency each, or dropped;
//! - `f` is replaced by a part of itself, `s` by its mean, and the terms of the logits are left out.
//!
//! Shares are of the cells with `a ≠ 0`, against all 97 candidates. The number 0 has no logarithm, so
//! its row is never changed.

use crate::data::{P, Split};
use crate::decompose::{self, Parts};
use crate::model::{self, RMS_EPS, Shape};
use crate::neurons;
use crate::spectrum::discrete_log;
use std::f64::consts::TAU;

/// The order of the unit group.
const ORDER: usize = P - 1;
/// The frequencies `0..=48`, `k` and `96 − k` folded.
const FREQUENCIES: usize = ORDER / 2 + 1;
/// A frequency is main when it carries this share of the units' strength.
pub const MAIN_SHARE: f64 = 0.05;
/// The turns `x → x · 5^shift` that the splices try.
const SHIFTS: [usize; 6] = [1, 7, 19, 32, 48, 71];

/// A table of 97 rows.
type Table = Vec<Vec<f64>>;

/// What stands for the activation `f(h) = t(h) σ(h)`, `t(h) = h` in SiLU and `c tanh(h/c)` in
/// bounded-silu. As `σ(h) = (1 + tanh(h/2)) / 2`, `f` is its odd part plus its even part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    Whole,
    /// `t(h) / 2`, a line in SiLU.
    Odd,
    /// `t(h) tanh(h/2) / 2`.
    Even,
    /// `h/2 + h²/4`, either activation to second order at 0.
    Quadratic,
}

impl Activation {
    pub fn apply(self, bound: Option<f64>, value: f64) -> f64 {
        let half = model::bounded(bound, value) / 2.0;
        let turn = (value / 2.0).tanh();
        match self {
            Activation::Whole => half * (1.0 + turn),
            Activation::Odd => half,
            Activation::Even => half * turn,
            Activation::Quadratic => value / 2.0 + value * value / 4.0,
        }
    }
}

/// The number whose discrete log is each of `0..96`.
fn numbers_by_log() -> (Vec<usize>, Vec<usize>) {
    let (_, log) = discrete_log();
    let mut number = vec![0; ORDER];
    for value in 1..P {
        number[log[value]] = value;
    }
    (number, log)
}

/// The rows of the 96 units split over the discrete log: `parts[k][t]` is the part of frequency `k`
/// of the row of `5^t`, and the parts of a row add up to it.
pub struct Spectrum {
    parts: Vec<Table>,
    zero: Vec<f64>,
}

impl Spectrum {
    pub fn of(rows: &Table) -> Self {
        let (number, _) = numbers_by_log();
        let columns = rows[0].len();
        let parts = (0..FREQUENCIES)
            .map(|frequency| {
                // The projection on a frequency is the circular convolution with its cosine.
                let weight = if frequency == 0 || frequency == ORDER / 2 { 1.0 } else { 2.0 } / ORDER as f64;
                let kernel: Vec<f64> = (0..ORDER)
                    .map(|step| weight * (TAU * ((frequency * step) % ORDER) as f64 / ORDER as f64).cos())
                    .collect();
                (0..ORDER)
                    .map(|target| {
                        let mut part = vec![0.0; columns];
                        for source in 0..ORDER {
                            let factor = kernel[(target + ORDER - source) % ORDER];
                            part.iter_mut().zip(&rows[number[source]]).for_each(|(sum, value)| *sum += factor * value);
                        }
                        part
                    })
                    .collect()
            })
            .collect();
        Self { parts, zero: rows[0].clone() }
    }

    /// The table in which each frequency has the gain and the turn that `change` gives it: the row of
    /// `x` gets the part of `x · 5^turn`.
    pub fn table(&self, change: impl Fn(usize) -> (f64, usize)) -> Table {
        let (number, _) = numbers_by_log();
        let mut rows = vec![vec![0.0; self.zero.len()]; P];
        rows[0] = self.zero.clone();
        for (frequency, part) in self.parts.iter().enumerate() {
            let (gain, turn) = change(frequency);
            if gain != 0.0 {
                for target in 0..ORDER {
                    let source = &part[(target + turn) % ORDER];
                    rows[number[target]].iter_mut().zip(source).for_each(|(sum, value)| *sum += gain * value);
                }
            }
        }
        rows
    }

    /// The share of the power of each frequency.
    pub fn shares(&self) -> Vec<f64> {
        let power: Vec<f64> =
            self.parts.iter().map(|part| part.iter().flatten().map(|value| value * value).sum()).collect();
        let total: f64 = power.iter().sum();
        power.into_iter().map(|value| value / total).collect()
    }
}

/// The rows cut to their constant and their `count` strongest additive waves `exp(2πi k x / 97)`: the
/// control in the basis that does not fit division.
fn additive_table(rows: &Table, count: usize) -> Table {
    let columns = rows[0].len();
    let part = |frequency: usize| -> Table {
        let weight = if frequency == 0 { 1.0 } else { 2.0 } / P as f64;
        (0..P)
            .map(|target| {
                let mut sum = vec![0.0; columns];
                for source in 0..P {
                    let angle = TAU * ((frequency * (target + P - source)) % P) as f64 / P as f64;
                    sum.iter_mut().zip(&rows[source]).for_each(|(sum, value)| *sum += weight * angle.cos() * value);
                }
                sum
            })
            .collect()
    };
    let power = |table: &Table| table.iter().flatten().map(|value| value * value).sum::<f64>();
    let mut waves: Vec<Table> = (1..=P / 2).map(part).collect();
    waves.sort_by(|first, second| power(second).total_cmp(&power(first)));
    let mut kept = part(0);
    for wave in &waves[..count] {
        kept.iter_mut().flatten().zip(wave.iter().flatten()).for_each(|(sum, value)| *sum += value);
    }
    kept
}

/// The tables of the exact formula of the logits.
#[derive(Clone)]
pub struct Network {
    /// `u_k(a)`, `v_k(b)`: by number, then by unit.
    numerator: Table,
    divisor: Table,
    /// `w_k(q)`: by unit, then by candidate.
    candidate: Table,
    /// `⟨r_a, r_q⟩` and `⟨J r_b, r_q⟩`.
    past_numerator: Table,
    past_divisor: Table,
    /// `Down`, by unit.
    down: Table,
    gain: f64,
    bound: Option<f64>,
}

/// The scale `s` that the block's write is divided by.
#[derive(Clone, Copy)]
pub enum Scale {
    /// The RMS of the write as changed.
    Own,
    /// The RMS of the write with the whole activation, so that its parts add up to it in the logits.
    Whole,
    Fixed(f64),
}

/// What a test leaves out or replaces, beyond the tables.
#[derive(Clone, Copy)]
pub struct Change {
    pub activation: Activation,
    /// The path past the block, and the block.
    pub past: bool,
    pub block: bool,
    pub scale: Scale,
}

const NONE: Change = Change { activation: Activation::Whole, past: true, block: true, scale: Scale::Own };

fn product(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(first, second)| first * second).sum()
}

impl Network {
    /// The network of `weights` that reads the numerator, the divisor and the candidate from these
    /// rows.
    pub fn new(weights: &[f64], shape: Shape, [numerator, divisor, candidate]: [&Table; 3]) -> Self {
        let Shape { width, hidden, .. } = shape;
        assert!(shape.depth == 1 && !shape.input_norm, "the formula holds at depth 1 under mask 643");
        let up: Table = (0..hidden)
            .map(|unit| (0..width).map(|channel| weights[shape.up(0) + channel * hidden + unit]).collect())
            .collect();
        let down: Table = (0..hidden).map(|unit| weights[shape.down(0) + unit * width..][..width].to_vec()).collect();
        let turned: Table = divisor
            .iter()
            .map(|row| {
                (0..width).map(|channel| if channel % 2 == 0 { -row[channel + 1] } else { row[channel - 1] }).collect()
            })
            .collect();
        let against = |rows: &Table, others: &Table| -> Table {
            rows.iter().map(|row| others.iter().map(|other| product(row, other)).collect()).collect()
        };
        Self {
            numerator: against(numerator, &up),
            divisor: against(&turned, &up),
            candidate: against(&down, candidate),
            past_numerator: against(numerator, candidate),
            past_divisor: against(&turned, candidate),
            down,
            gain: shape.gain(),
            bound: shape.bound,
        }
    }

    /// The scale `s` of the cell, from its activations.
    fn scale(&self, activations: &[f64]) -> f64 {
        let mut write = vec![0.0; self.down[0].len()];
        for (activation, row) in activations.iter().zip(&self.down) {
            write.iter_mut().zip(row).for_each(|(sum, value)| *sum += activation * value);
        }
        (product(&write, &write) / write.len() as f64 + RMS_EPS).sqrt()
    }

    fn activations(&self, numerator: usize, divisor: usize, activation: Activation) -> Vec<f64> {
        self.numerator[numerator]
            .iter()
            .zip(&self.divisor[divisor])
            .map(|(first, second)| activation.apply(self.bound, first + second))
            .collect()
    }

    pub fn logits(&self, numerator: usize, divisor: usize, change: Change) -> Vec<f64> {
        let mut logits = vec![0.0; P];
        if change.block {
            let activations = self.activations(numerator, divisor, change.activation);
            let scale = match change.scale {
                Scale::Own => self.scale(&activations),
                Scale::Whole => self.scale(&self.activations(numerator, divisor, Activation::Whole)),
                Scale::Fixed(scale) => scale,
            };
            let factor = self.gain / scale;
            for (activation, row) in activations.iter().zip(&self.candidate) {
                logits.iter_mut().zip(row).for_each(|(sum, value)| *sum += factor * activation * value);
            }
        }
        if change.past {
            let past = self.past_numerator[numerator].iter().zip(&self.past_divisor[divisor]);
            logits.iter_mut().zip(past).for_each(|(sum, (first, second))| *sum += first + second);
        }
        logits
    }

    /// The mean of `s` over the cells with `a ≠ 0`.
    pub fn mean_scale(&self) -> f64 {
        let cells = (1..P).flat_map(|numerator| (1..P).map(move |divisor| (numerator, divisor)));
        cells.map(|(a, b)| self.scale(&self.activations(a, b, Activation::Whole))).sum::<f64>() / (ORDER * ORDER) as f64
    }

    /// Rewrites `u`, `v` and `w` of every unit as functions of the discrete log.
    fn map_units(&mut self, change: impl Fn(usize, [Vec<f64>; 3]) -> [Vec<f64>; 3]) {
        let (number, _) = numbers_by_log();
        for unit in 0..self.down.len() {
            let read = |table: &Table| -> Vec<f64> { number.iter().map(|&value| table[value][unit]).collect() };
            let candidate = number.iter().map(|&value| self.candidate[unit][value]).collect();
            let [first, second, third] = change(unit, [read(&self.numerator), read(&self.divisor), candidate]);
            for (place, &value) in number.iter().enumerate() {
                self.numerator[value][unit] = first[place];
                self.divisor[value][unit] = second[place];
                self.candidate[unit][value] = third[place];
            }
        }
    }

    /// The network with only these units.
    fn with_units(&self, kept: impl Fn(usize) -> bool) -> Self {
        let mut network = self.clone();
        for unit in (0..self.down.len()).filter(|&unit| !kept(unit)) {
            network.candidate[unit].iter_mut().chain(network.down[unit].iter_mut()).for_each(|value| *value = 0.0);
        }
        network
    }
}

/// A wave `amplitude · cos(2π k t / 96 + phase)` beside a constant.
#[derive(Clone, Copy, Debug)]
pub struct Wave {
    pub constant: f64,
    pub amplitude: f64,
    pub phase: f64,
}

impl Wave {
    /// The part of `signal`, a function of the discrete log, at `frequency`.
    pub fn of(signal: &[f64], frequency: usize) -> Self {
        let angle = |place: usize| TAU * ((frequency * place) % ORDER) as f64 / ORDER as f64;
        let (cosine, sine) = signal.iter().enumerate().fold((0.0, 0.0), |(cosine, sine), (place, value)| {
            (cosine + value * angle(place).cos(), sine - value * angle(place).sin())
        });
        let weight = if frequency == ORDER / 2 { 1.0 } else { 2.0 } / ORDER as f64;
        Self {
            constant: signal.iter().sum::<f64>() / ORDER as f64,
            amplitude: weight * cosine.hypot(sine),
            phase: sine.atan2(cosine),
        }
    }

    fn at(self, frequency: usize, place: usize) -> f64 {
        self.amplitude * (TAU * ((frequency * place) % ORDER) as f64 / ORDER as f64 + self.phase).cos()
    }

    pub fn signal(self, frequency: usize) -> Vec<f64> {
        (0..ORDER).map(|place| self.constant + self.at(frequency, place)).collect()
    }
}

/// How the units are cut.
#[derive(Clone, Copy, PartialEq)]
enum Cut {
    /// The constant and the unit's own frequency, that of `u`.
    Own,
    /// The same, with the phase of `w` set to `φ_u − φ_v`.
    Aligned,
    /// Everything but the unit's own frequency.
    Remainder,
}

fn cut(network: &Network, own: &[usize], how: Cut) -> Network {
    let mut network = network.clone();
    network.map_units(|unit, signals| {
        let frequency = own[unit];
        let mut waves = [0, 1, 2].map(|role| Wave::of(&signals[role], frequency));
        if how == Cut::Aligned {
            waves[2].phase = waves[0].phase - waves[1].phase;
        }
        [0, 1, 2].map(|role| {
            let own = waves[role].signal(frequency);
            match how {
                Cut::Remainder => {
                    signals[role].iter().zip(own).map(|(all, own)| all - own + waves[role].constant).collect()
                }
                _ => own,
            }
        })
    });
    network
}

/// The answers on one half of the cells with `a ≠ 0`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Half {
    pub cells: usize,
    /// Right answers, and answers at the place the turn moves them to.
    pub right: usize,
    pub moved: usize,
    pub least_margin: f64,
    pub median_margin: f64,
    pub loss: f64,
}

/// `read` on every cell with `a ≠ 0`, row after row, the rows shared among the machine's threads.
fn over_cells<T: Send>(read: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let numerators: Vec<usize> = (1..P).collect();
    std::thread::scope(|scope| {
        let read = &read;
        let workers: Vec<_> = numerators
            .chunks(ORDER.div_ceil(threads))
            .map(|rows| {
                scope.spawn(move || -> Vec<T> { rows.iter().flat_map(|&a| (1..P).map(move |b| read(a, b))).collect() })
            })
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().expect("a worker reads its rows")).collect()
    })
}

/// Counts the answers of `logits` on the training half and on the held-out half. `turn` is the
/// logarithm by which a turned table should move the answer.
pub fn count(logits: impl Fn(usize, usize) -> Vec<f64> + Sync, held: &[bool], turn: usize) -> [Half; 2] {
    let (number, log) = numbers_by_log();
    // One cell: its half, the place of its answer less that of the quotient, its margin and its loss.
    let read = |numerator: usize, divisor: usize| {
        let logits = logits(numerator, divisor);
        let place = (log[numerator] + ORDER - log[divisor]) % ORDER;
        let label = number[place];
        let rival = (0..P).filter(|&class| class != label).max_by(|&x, &y| logits[x].total_cmp(&logits[y])).unwrap();
        let margin = logits[label] - logits[rival];
        let answer = if margin > 0.0 { label } else { rival };
        let loss = logits[answer] - logits[label]
            + logits.iter().map(|value| (value - logits[answer]).exp()).sum::<f64>().ln();
        let half = usize::from(held[numerator * ORDER + divisor - 1]);
        (half, answer == label, answer == number[(place + turn) % ORDER], margin, loss)
    };
    let mut halves = [Half::default(); 2];
    let mut margins = [Vec::new(), Vec::new()];
    for (half, right, moved, margin, loss) in over_cells(read) {
        halves[half].cells += 1;
        halves[half].right += usize::from(right);
        halves[half].moved += usize::from(moved);
        halves[half].loss += loss;
        margins[half].push(margin);
    }
    for (half, margins) in halves.iter_mut().zip(&mut margins).filter(|(half, _)| half.cells > 0) {
        margins.sort_by(f64::total_cmp);
        half.least_margin = margins[0];
        half.median_margin = margins[margins.len() / 2];
        half.loss /= half.cells as f64;
    }
    halves
}

pub const HEADER: &str = "seed,epoch,test,detail,train_right,held_right,train_moved,held_moved,train_least,held_least,\
                          train_median,held_median,train_loss,held_loss";

/// The rows of one checkpoint.
struct Report<'a> {
    seed: u32,
    epoch: usize,
    held: &'a [bool],
    rows: Vec<String>,
}

impl Report<'_> {
    fn add(&mut self, test: &str, detail: impl std::fmt::Display, network: &Network, change: Change, turn: usize) {
        self.add_logits(test, detail, |a, b| network.logits(a, b, change), turn);
    }

    fn add_logits(
        &mut self,
        test: &str,
        detail: impl std::fmt::Display,
        logits: impl Fn(usize, usize) -> Vec<f64> + Sync,
        turn: usize,
    ) {
        let [train, held] = count(logits, self.held, turn);
        let share = |count: usize, half: Half| 100.0 * count as f64 / half.cells as f64;
        self.rows.push(format!(
            "{},{},{test},{detail},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4e},{:.4e}",
            self.seed,
            self.epoch,
            share(train.right, train),
            share(held.right, held),
            share(train.moved, train),
            share(held.moved, held),
            train.least_margin,
            held.least_margin,
            train.median_margin,
            held.median_margin,
            train.loss,
            held.loss
        ));
    }

    /// A number that is no count of answers.
    fn note(&mut self, test: &str, detail: impl std::fmt::Display, value: f64) {
        self.rows.push(format!("{},{},{test},{detail},{value:.5},,,,,,,,,", self.seed, self.epoch));
    }
}

/// The main frequencies of a checkpoint, the strongest first.
pub fn main_frequencies(params: &[f32], shape: Shape) -> Vec<usize> {
    let summary = neurons::summarize(&neurons::units(params, shape));
    summary.frequencies.iter().filter(|&&(_, share)| share >= MAIN_SHARE).map(|&(frequency, _)| frequency).collect()
}

/// The tests of one checkpoint: with `every`, all of them, otherwise the short list that is followed
/// through training. `main` are the main frequencies, the strongest first.
pub fn checkpoint(
    (seed, epoch): (u32, usize),
    params: &[f32],
    shape: Shape,
    main: &[usize],
    every: bool,
) -> Vec<String> {
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let rows: Table = (0..P).map(|number| model::rms_norm(&weights[number * shape.width..][..shape.width])).collect();
    let held = decompose::held_mask(&Split::new(seed));
    let mut report = Report { seed, epoch, held: &held, rows: Vec::new() };
    let spectrum = Spectrum::of(&rows);
    let build = |tables: [&Table; 3]| Network::new(&weights, shape, tables);
    let whole = build([&rows; 3]);
    let is_main = |frequency: usize| main.contains(&frequency);
    let kept = |keep: &dyn Fn(usize) -> bool| spectrum.table(|frequency| (f64::from(u8::from(keep(frequency))), 0));
    let units = neurons::units(params, shape);
    let own: Vec<usize> = units.iter().map(|unit| unit.k[0]).collect();

    report.add("whole", "", &whole, NONE, 0);
    report.add("terms", "block alone", &whole, Change { past: false, ..NONE }, 0);
    let only_main = kept(&|frequency| frequency == 0 || is_main(frequency));
    let no_main = kept(&|frequency| !is_main(frequency));
    report.add("rows", "main frequencies alone", &build([&only_main; 3]), NONE, 0);
    report.add("rows", "without the main frequencies", &build([&no_main; 3]), NONE, 0);
    report.add("units", "own frequency", &cut(&whole, &own, Cut::Own), NONE, 0);
    report.add("units", "without the own frequency", &cut(&whole, &own, Cut::Remainder), NONE, 0);
    report.add("main alone in one role", "candidate", &build([&rows, &rows, &only_main]), NONE, 0);
    let now = main_frequencies(params, shape);
    let only_now = kept(&|frequency| frequency == 0 || now.contains(&frequency));
    report.add("rows", "frequencies main at this checkpoint alone", &build([&only_now; 3]), NONE, 0);
    report.add("candidate", "frequencies main at this checkpoint alone", &build([&rows, &rows, &only_now]), NONE, 0);
    if !every {
        return report.rows;
    }

    // The terms, the scale and the activation.
    let mean_scale = whole.mean_scale();
    report.add("terms", "past the block alone", &whole, Change { block: false, ..NONE }, 0);
    report.add("terms", "one scale for all cells", &whole, Change { scale: Scale::Fixed(mean_scale), ..NONE }, 0);
    for activation in [Activation::Odd, Activation::Even, Activation::Quadratic] {
        report.add("activation", format!("{activation:?}"), &whole, Change { activation, ..NONE }, 0);
        let same_scale = Change { activation, scale: Scale::Whole, ..NONE };
        report.add("activation at the whole one's scale", format!("{activation:?}"), &whole, same_scale, 0);
        let alone = Change { past: false, ..same_scale };
        report.add(
            "activation at the whole one's scale",
            format!("{activation:?} in the block alone"),
            &whole,
            alone,
            0,
        );
    }
    parts_of_the_logits(&whole, &mut report);
    let mut sizes: Vec<f64> = (1..P)
        .flat_map(|a| (1..P).map(move |b| (a, b)))
        .flat_map(|(a, b)| {
            whole.numerator[a].iter().zip(&whole.divisor[b]).map(|(x, y)| (x + y).abs()).collect::<Vec<_>>()
        })
        .collect();
    sizes.sort_by(f64::total_cmp);
    for percent in [50, 90, 99] {
        report.note("size of the activation's input", format!("{percent}%"), sizes[sizes.len() * percent / 100]);
    }

    // The frequencies of the rows.
    let shares = spectrum.shares();
    report.note("power of the rows", "constant", shares[0]);
    report.note("power of the rows", "main", main.iter().map(|&frequency| shares[frequency]).sum());
    for (role, name) in ["numerator", "divisor", "candidate"].into_iter().enumerate() {
        let with = |table: &Table| {
            let mut tables = [&rows; 3];
            tables[role] = table;
            build(tables)
        };
        report.add("without main in one role", name, &with(&no_main), NONE, 0);
        if role < 2 {
            report.add("main alone in one role", name, &with(&only_main), NONE, 0);
        }
        // A larger divisor makes a smaller quotient, and candidate `q` that looks like `q · 5^shift`
        // is chosen where that is the quotient.
        for shift in SHIFTS {
            let answer = if role == 0 { shift } else { ORDER - shift };
            for (test, main_turns) in [("turn main", true), ("turn the others", false)] {
                let turned = spectrum.table(|frequency| {
                    (1.0, if frequency > 0 && is_main(frequency) == main_turns { shift } else { 0 })
                });
                report.add(test, format!("{name} {shift}"), &with(&turned), NONE, answer);
            }
        }
    }
    for &frequency in main {
        let table = kept(&|other| other != frequency);
        report.add("without one main frequency", frequency, &build([&table; 3]), NONE, 0);
    }
    let mut ranked: Vec<usize> = (1..FREQUENCIES).filter(|&frequency| !is_main(frequency)).collect();
    ranked.sort_by(|&x, &y| shares[y].total_cmp(&shares[x]));
    let ranked: Vec<usize> = main.iter().copied().chain(ranked).collect();
    for size in 1..=main.len() + 2 {
        let table = kept(&|frequency| frequency == 0 || ranked[..size].contains(&frequency));
        report.add("strongest frequencies alone", size, &build([&table; 3]), NONE, 0);
    }
    report.add("additive waves alone", "as many", &build([&additive_table(&rows, main.len()); 3]), NONE, 0);
    report.add("additive waves alone", "twice as many", &build([&additive_table(&rows, 2 * main.len()); 3]), NONE, 0);

    // Which reading of the candidate's row costs the hidden cells: past the block or by the units.
    let clean = build([&rows, &rows, &only_main]);
    let past_clean = Network {
        past_numerator: clean.past_numerator.clone(),
        past_divisor: clean.past_divisor.clone(),
        ..whole.clone()
    };
    let units_clean = Network { candidate: clean.candidate.clone(), ..whole.clone() };
    // What the other frequencies of the candidates add to the right answer, over the mean candidate.
    let (number, log) = numbers_by_log();
    let lifts = over_cells(|a, b| {
        let (all, kept) = (whole.logits(a, b, NONE), clean.logits(a, b, NONE));
        let added: Vec<f64> = (1..P).map(|class| all[class] - kept[class]).collect();
        let label = number[(log[a] + ORDER - log[b]) % ORDER];
        (held[a * ORDER + b - 1], added[label - 1] - added.iter().sum::<f64>() / ORDER as f64)
    });
    for (half, name) in [(false, "trained"), (true, "held out")] {
        let half: Vec<f64> = lifts.iter().filter(|(held, _)| *held == half).map(|&(_, lift)| lift).collect();
        report.note("lift by the candidate's other frequencies", name, half.iter().sum::<f64>() / half.len() as f64);
        let helped = half.iter().filter(|&&lift| lift > 0.0).count();
        report.note(
            "cells helped by the candidate's other frequencies",
            name,
            100.0 * helped as f64 / half.len() as f64,
        );
    }
    report.add("main alone in the candidate", "past the block", &past_clean, NONE, 0);
    report.add("main alone in the candidate", "read by the units", &units_clean, NONE, 0);
    report.add("main alone in the candidate", "with the units' own frequency", &cut(&clean, &own, Cut::Own), NONE, 0);

    // The units.
    let aligned = cut(&whole, &own, Cut::Aligned);
    report.add("units", "own frequency and aligned", &aligned, NONE, 0);
    let pure = cut(&build([&only_main; 3]), &own, Cut::Own);
    report.add("units", "own frequency with rows of main alone", &pure, NONE, 0);
    let waves = cut(&whole, &own, Cut::Own);
    report.add("units", "own frequency in the block alone", &waves, Change { past: false, ..NONE }, 0);
    let quadratic = Change { activation: Activation::Quadratic, past: false, ..NONE };
    report.add("units", "own frequency in the block alone and quadratic", &waves, quadratic, 0);
    let mut order: Vec<usize> = (0..units.len()).collect();
    order.sort_by(|&x, &y| units[y].strength.total_cmp(&units[x].strength));
    for size in [8, 16, 24, 32, 48, 64, 80, 96, 112] {
        let strongest = &order[..size.min(order.len())];
        report.add("strongest units alone", size, &whole.with_units(|unit| strongest.contains(&unit)), NONE, 0);
        report.add("without the strongest units", size, &whole.with_units(|unit| !strongest.contains(&unit)), NONE, 0);
    }

    // The clock from the units: one product of three amplitudes for each.
    let reading = decompose::read(|a, b| whole.logits(a, b, NONE), &held);
    let clock = Parts::of(&reading.z);
    let measured = clock.amplitudes();
    let mut closed = vec![0.0; FREQUENCIES];
    let mut exact = vec![0.0; FREQUENCIES];
    for (unit, [first, second, third]) in neurons::signals(&weights, shape).iter().enumerate() {
        let frequency = own[unit];
        let waves = [first, second, third].map(|signal| Wave::of(signal, frequency));
        let help =
            (waves[0].phase - waves[1].phase - waves[2].phase).cos() * waves[2].amplitude * whole.gain / mean_scale;
        closed[frequency] += waves[0].amplitude * waves[1].amplitude / 8.0 * help;
        exact[frequency] += difference_wave(shape, waves[0], waves[1]) / 2.0 * help;
    }
    let margin = |amplitudes: &[f64]| -> f64 {
        let value = |offset: usize| -> f64 {
            (1..FREQUENCIES)
                .map(|frequency| {
                    amplitudes[frequency] * (TAU * ((frequency * offset) % ORDER) as f64 / ORDER as f64).cos()
                })
                .sum()
        };
        value(0) - (1..ORDER).map(value).fold(f64::NEG_INFINITY, f64::max)
    };
    let read: Vec<f64> = std::iter::once(0.0).chain(measured.iter().map(|&(size, phase)| size * phase.cos())).collect();
    for &frequency in main {
        report.note("clock measured", frequency, read[frequency]);
        report.note("clock from the activation of each unit's waves", frequency, exact[frequency]);
        report.note("clock from the products", frequency, closed[frequency]);
    }
    report.note("clock measured", "margin", clock.task_margin().0);
    report.note("clock from the activation of each unit's waves", "margin", margin(&exact));
    report.note("clock from the products", "margin", margin(&closed));
    report.rows
}

/// The logits less their parts of S10 (`decompose::Parts`), and what makes those parts: the path past
/// the block, and the odd and the even part of the activation at the scale of the whole one, which add
/// up to the logits.
fn parts_of_the_logits(whole: &Network, report: &mut Report) {
    let (_, log) = numbers_by_log();
    let read = |change: Change| decompose::read(|a, b| whole.logits(a, b, change), report.held).z;
    let all = read(NONE);
    let parts = Parts::of(&all);
    let sources = [
        ("past the block", read(Change { block: false, ..NONE })),
        ("odd", read(Change { activation: Activation::Odd, past: false, scale: Scale::Whole, block: true })),
        ("even", read(Change { activation: Activation::Even, past: false, scale: Scale::Whole, block: true })),
    ];
    let size = |values: &[f64]| (values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt();
    let mut lines = vec![("whole", &parts.f, &parts.a, &parts.b)];
    let split: Vec<(&str, Parts)> = sources.iter().map(|(name, z)| (*name, Parts::of(z))).collect();
    lines.extend(split.iter().map(|(name, part)| (*name, &part.f, &part.a, &part.b)));
    for (name, clock, numerator, divisor) in lines {
        report.note("size of the clock", name, size(clock));
        report.note("size of the numerator's part", name, size(numerator));
        report.note("size of the divisor's part", name, size(divisor));
    }
    for (name, without) in [
        ("the numerator's part", [false, false, true, false, false]),
        ("the divisor's part", [false, false, false, true, false]),
        ("the parts of both", [false, false, true, true, false]),
        ("the rest", [false, false, false, false, true]),
        ("everything but the clock", [false, true, true, true, true]),
    ] {
        let logits = |a: usize, b: usize| {
            // The number 0 is no unit and has no parts: it is left out here.
            let mut logits = vec![f64::NEG_INFINITY; P];
            for class in 1..P {
                let (i, j, l) = (log[a], log[b], log[class]);
                let value = all[(i * ORDER + j) * ORDER + l];
                let [clock, bias, numerator, divisor] = parts.at(i, j, l);
                let rest = value - clock - bias - numerator - divisor;
                let kept = [clock, bias, numerator, divisor, rest].into_iter().zip(without);
                logits[class] = kept.map(|(part, dropped)| if dropped { 0.0 } else { part }).sum();
            }
            logits
        };
        report.add_logits("logits without", name, logits, 0);
    }
}

/// The amplitude of `cos(x − y)` in `f(c + A cos x + B cos y)`, `c` the two constants together:
/// `A B / 4` to second order.
fn difference_wave(shape: Shape, first: Wave, second: Wave) -> f64 {
    const STEPS: usize = 48;
    let angle = |step: usize| TAU * step as f64 / STEPS as f64;
    let mut sum = 0.0;
    for x in 0..STEPS {
        for y in 0..STEPS {
            let input =
                first.constant + second.constant + first.amplitude * angle(x).cos() + second.amplitude * angle(y).cos();
            sum += shape.activate(input) * (angle(x) - angle(y)).cos();
        }
    }
    2.0 * sum / (STEPS * STEPS) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    fn small() -> (Vec<f64>, Shape, Table) {
        let shape = Shape::new(12, 1, 64);
        let weights: Vec<f64> = data::initial(11, 12, 1, 64).iter().map(|&value| f64::from(value)).collect();
        let rows = (0..P).map(|number| model::rms_norm(&weights[number * 12..][..12])).collect();
        (weights, shape, rows)
    }

    /// The unchanged tables give the model's logits, and its terms add up to them.
    #[test]
    fn the_formula_is_the_model() {
        let (weights, shape, rows) = small();
        let network = Network::new(&weights, shape, [&rows; 3]);
        for (a, b) in [(1, 1), (0, 5), (68, 52), (96, 95)] {
            let whole = network.logits(a, b, NONE);
            let past = network.logits(a, b, Change { block: false, ..NONE });
            let block = network.logits(a, b, Change { past: false, ..NONE });
            let expected = model::logits(&weights, shape, a as u32, b as u32);
            for class in 0..P {
                assert!((whole[class] - expected[class]).abs() < 1e-12);
                assert!((past[class] + block[class] - expected[class]).abs() < 1e-12);
            }
        }
    }

    /// The parts of the rows add up to them, a turn of every frequency is a change of the number, and
    /// so the numerator turned by `5^shift` moves every logit as the numerator `a · 5^shift` does.
    #[test]
    fn a_turn_of_all_frequencies_is_another_number() {
        let (weights, shape, rows) = small();
        let spectrum = Spectrum::of(&rows);
        let same = spectrum.table(|_| (1.0, 0));
        assert!(rows.iter().flatten().zip(same.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-12));
        assert!((spectrum.shares().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let (number, log) = numbers_by_log();
        let turned = spectrum.table(|_| (1.0, 7));
        let network = Network::new(&weights, shape, [&turned, &rows, &rows]);
        let moved = network.logits(68, 52, NONE);
        let other = model::logits(&weights, shape, number[(log[68] + 7) % ORDER] as u32, 52);
        assert!(moved.iter().zip(&other).all(|(x, y)| (x - y).abs() < 1e-10));
    }

    /// A hand-made clock: units of one frequency with aligned phases answer every cell through the
    /// even part of SiLU and none through the linear one; turned, they answer as far off as asked; and
    /// cutting the units to their own frequency changes nothing.
    #[test]
    fn a_hand_made_clock_divides() {
        let (weights, shape, rows) = small();
        let frequencies = [1, 5, 7, 11];
        let mut network = Network::new(&weights, shape, [&rows; 3]);
        let own: Vec<usize> = (0..64).map(|unit| frequencies[unit / 16]).collect();
        network.map_units(|unit, _| {
            // Sixteen units a frequency, one for each pair of quarter turns of `u` and `v`: to second
            // order every term but the one of `a / b` cancels.
            let [first, second] = [unit % 4, unit / 4 % 4].map(|quarter| TAU * quarter as f64 / 4.0);
            let wave = |phase: f64| Wave { constant: 0.0, amplitude: 0.5, phase }.signal(own[unit]);
            [wave(first), wave(second), wave(first - second)]
        });
        let block = Change { past: false, scale: Scale::Fixed(1.0), ..NONE };
        let held = vec![false; P * ORDER];
        let right = |network: &Network, activation: Activation| {
            count(
                |a, b| {
                    network.logits(a, b, Change { activation, ..block })[1..].iter().fold(vec![-1e9], |mut all, &x| {
                        all.push(x);
                        all
                    })
                },
                &held,
                0,
            )[0]
        };
        let whole = right(&network, Activation::Whole);
        assert_eq!((whole.right, whole.cells), (ORDER * ORDER, ORDER * ORDER));
        assert_eq!(right(&network, Activation::Even).right, ORDER * ORDER);
        assert!(right(&network, Activation::Odd).right < ORDER * ORDER / 10);
        let cut = right(&cut(&network, &own, Cut::Own), Activation::Whole);
        assert!((cut.least_margin - whole.least_margin).abs() < 1e-12);
        // To second order each unit adds `A B C / 8`.
        let quadratic = right(&network, Activation::Quadratic);
        let clock = |offset: usize| -> f64 {
            frequencies
                .iter()
                .map(|k| 16.0 * 0.125 / 8.0 * (TAU * ((k * offset) % ORDER) as f64 / ORDER as f64).cos())
                .sum()
        };
        let expected = shape.gain() * (clock(0) - (1..ORDER).map(clock).fold(f64::NEG_INFINITY, f64::max));
        assert!((quadratic.least_margin - expected).abs() < 1e-12, "{} {expected}", quadratic.least_margin);
        let small = Wave { constant: 0.0, amplitude: 0.01, phase: 0.3 };
        assert!((difference_wave(shape, small, small) / (0.01 * 0.01 / 4.0) - 1.0).abs() < 1e-4);
    }

    /// Either activation is an odd function plus an even one, and so are the logits at its scale.
    #[test]
    fn the_activation_is_odd_plus_even() {
        let (weights, plain, rows) = small();
        for shape in [plain, Shape { bound: Some(6.0), ..plain }] {
            for value in [-7.0, -0.3, 0.0, 1.2, 5.0] {
                let [whole, odd, even] =
                    [Activation::Whole, Activation::Odd, Activation::Even].map(|part| part.apply(shape.bound, value));
                assert!((odd + even - whole).abs() < 1e-14 && (whole - shape.activate(value)).abs() < 1e-14);
                assert!((odd + Activation::Odd.apply(shape.bound, -value)).abs() < 1e-14);
                assert!((even - Activation::Even.apply(shape.bound, -value)).abs() < 1e-14);
            }
            let network = Network::new(&weights, shape, [&rows; 3]);
            let block = |activation| {
                network.logits(68, 52, Change { activation, past: false, scale: Scale::Whole, block: true })
            };
            let (whole, odd, even) = (block(Activation::Whole), block(Activation::Odd), block(Activation::Even));
            assert!((0..P).all(|class| (whole[class] - odd[class] - even[class]).abs() < 1e-12));
            let expected = model::logits(&weights, shape, 68, 52);
            let all = network.logits(68, 52, NONE);
            assert!((0..P).all(|class| (all[class] - expected[class]).abs() < 1e-12));
        }
    }

    /// The count of moved answers: scores that peak a fixed turn away from the quotient.
    #[test]
    fn moved_answers_are_counted() {
        let (number, log) = numbers_by_log();
        let logits = |a: usize, b: usize| {
            let mut logits = vec![0.0; P];
            logits[number[(log[a] + ORDER - log[b] + 19) % ORDER]] = 1.0;
            logits
        };
        let [train, held] = count(logits, &vec![true; P * ORDER], 19);
        assert_eq!((train.cells, held.cells, held.right, held.moved), (0, ORDER * ORDER, 0, ORDER * ORDER));
    }
}
