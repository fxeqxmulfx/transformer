//! S16 of `task.md`, track `timeline` (`waves/timeline.md`): every multiplicative frequency of a one-block
//! network, checkpoint after checkpoint or update after update.
//!
//! `read` takes one set of weights and the two halves of the table and gives, for each frequency, its
//! amplitude in the table before and after the rows are normalized, the gains of `Up` and `Down` on it, the
//! drive and size of `waves.rs`, and the *pull*: minus the derivative of the training loss by the clock's
//! amplitude, `mean Σ_q (label_q − p_q) cos(2πk(log a − log b − log q)/96)`.

pub mod contest;
pub mod report;

use crate::Result;
use crate::data::{self, P, Row, Split};
use crate::engine::{AdamW, Engine, State};
use crate::model::{RMS_EPS, Shape};
use crate::spectrum::discrete_log;
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

const ORDER: usize = P - 1;
/// The threads that read a network while it trains.
const READERS: usize = 4;
pub const FREQUENCIES: usize = ORDER / 2;

/// One frequency at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tone {
    /// The root mean square of its part of the table before the rows are normalized.
    pub raw: f64,
    /// Its share of the power of the normalized rows of the 96 units, the constant included.
    pub share: f64,
    /// What `Up` makes of it for `a` and for `b`, and `Down` for the candidate, each over its amplitude in
    /// the normalized rows, scaled so that Gaussian initial weights give 1 on average.
    pub gains: [f64; 3],
    pub size: f64,
    pub drive: f64,
    pub pull: f64,
    /// `forces` past the block and through it, on the training half; 0 when they were not asked for.
    pub forces: [f64; 2],
}

/// A network at one moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    pub update: usize,
    pub tones: Vec<Tone>,
    /// The root mean square of the entries of the table.
    pub row_norm: f64,
    /// The constant's share of the power of the normalized rows.
    pub constant: f64,
    /// The constant's `forces`.
    pub constant_forces: [f64; 2],
    /// The mean loss and the count of right answers on the training half and on the held-out half.
    pub loss: [f64; 2],
    pub right: [usize; 2],
}

/// The coefficients `Σ_t rows[5^t] e^{−2πi k t/96}`, weighted so that a column is their real part times the
/// wave, real parts and then imaginary parts.
fn coefficients(rows: &[f32], width: usize, log: &[usize], frequency: usize) -> [Vec<f64>; 2] {
    let mut parts = [vec![0.0; width], vec![0.0; width]];
    let weight = if frequency == 0 || frequency == FREQUENCIES { 1.0 } else { 2.0 } / ORDER as f64;
    for number in 1..P {
        let angle = TAU * ((frequency * log[number]) % ORDER) as f64 / ORDER as f64;
        let factors = [weight * angle.cos(), -weight * angle.sin()];
        let row = &rows[number * width..(number + 1) * width];
        for (part, factor) in parts.iter_mut().zip(factors) {
            part.iter_mut().zip(row).for_each(|(sum, &value)| *sum += factor * f64::from(value));
        }
    }
    parts
}

fn power(parts: &[Vec<f64>; 2]) -> f64 {
    parts.iter().flatten().map(|value| value * value).sum()
}

fn normalized(table: &[f32], width: usize) -> Vec<f32> {
    table
        .chunks(width)
        .flat_map(|row| {
            let mean = row.iter().map(|value| value * value).sum::<f32>() / width as f32;
            let scale = (mean + RMS_EPS as f32).sqrt();
            row.iter().map(move |value| value / scale)
        })
        .collect()
}

/// `J` of a row: each pair of channels a quarter turn.
fn turned<T: Copy + std::ops::Neg<Output = T>>(row: &[T]) -> Vec<T> {
    (0..row.len()).map(|channel| if channel % 2 == 0 { -row[channel + 1] } else { row[channel - 1] }).collect()
}

/// `values · matrix` for a matrix stored row after row.
fn times(values: &[f32], matrix: &[f32], columns: usize) -> Vec<f32> {
    let mut sums = vec![0.0; columns];
    for (value, row) in values.iter().zip(matrix.chunks(columns)) {
        sums.iter_mut().zip(row).for_each(|(sum, entry)| *sum += value * entry);
    }
    sums
}

/// The switches of predictions 12, 13 and 20: how much of the votes `⟨r_a, r_q⟩` and `⟨J r_b, r_q⟩` stays in the
/// logits, 1 in the model, and the gain of the block's write, `1/√2` in the model.
#[derive(Clone, Copy, Debug)]
pub struct Switches {
    pub numerator: f32,
    pub divisor: f32,

    pub gain: f32,
}

impl Switches {
    pub fn of_the_model(shape: Shape) -> Self {
        Self { numerator: 1.0, divisor: 1.0, gain
: shape.gain() as f32 }
    }
}

/// The logits of `cells`, 97 for each, on the processor in FP32.
pub fn logits(params: &[f32], shape: Shape, cells: &[Row], switches: Switches) -> Vec<f32> {
    let Shape { width, hidden, .. } = shape;
    let rows = normalized(&params[..P * width], width);
    let by_candidate: Vec<f32> =
        (0..width).flat_map(|channel| rows[channel..].iter().step_by(width).copied()).collect();
    let (up, down) = (&params[shape.up(0)..shape.down(0)], &params[shape.down(0)..][..width * hidden]);
    let read: Vec<[Vec<f32>; 4]> = rows
        .chunks(width)
        .map(|row| {
            let quarter = turned(row);
            [row.to_vec(), times(row, up, hidden), times(&quarter, up, hidden), quarter]
        })
        .collect();
    let Switches { numerator: numerator_vote, divisor: divisor_vote, gain } = switches;
    let mut all
 = Vec::with_capacity(cells.len() * P);
    for cell in cells {
        let (numerator, divisor) = (&read[cell[0] as usize], &read[cell[1] as usize]);
        let raised: Vec<f32> = numerator[1]
            .iter()
            .zip(&divisor[2])
            .map(|(first, second)| {
                let value = first + second;
                let odd = shape.bound.map_or(value, |bound| bound as f32 * (value / bound as f32).tanh());
                odd / (1.0 + (-value).exp())
            })
            .collect();
        let write = times(&raised, down, width);
        let mean = write.iter().map(|value| value * value).sum::<f32>() / width as f32;
        let scale = gain / (mean + RMS_EPS as f32).sqrt();
        let state: Vec<f32> = (0..width)
            .map(|channel| {
                numerator_vote * numerator[0][channel] + divisor_vote * divisor[3][channel] + scale * write[channel]
            })

            .collect();
        all.extend(times(&state, &by_candidate, P));
    }
    all
}

/// The mean loss, the right answers, and the pull before its cosines: the mean over the cells with `a ≠ 0` of
/// `label − p` at each place `log a − log b − log q`.
fn answers(logits: &[f32], cells: &[Row], log: &[usize]) -> (f64, usize, Vec<f64>) {
    let (mut loss, mut right, mut counted) = (0.0, 0, 0);
    let mut places = vec![0.0; ORDER];
    let mut chances = vec![0.0f32; P];
    for (&[numerator, divisor, label], logits) in cells.iter().zip(logits.chunks(P)) {
        let label = label as usize;
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        chances.iter_mut().zip(logits).for_each(|(chance, value)| *chance = (value - top).exp());
        let sum: f32 = chances.iter().sum();
        loss += f64::from(top - logits[label]) + f64::from(sum).ln();
        right += usize::from(logits.iter().position(|&value| value == top) == Some(label));
        if numerator != 0 {
            counted += 1;
            let place = ORDER + log[numerator as usize] - log[divisor as usize];
            for candidate in 1..P {
                places[(place + ORDER - log[candidate]) % ORDER] -= f64::from(chances[candidate] / sum);
            }
            places[(place + ORDER - log[label]) % ORDER] += 1.0;
        }
    }
    places.iter_mut().for_each(|value| *value /= f64::from(counted.max(1)));
    (loss / cells.len() as f64, right, places)
}

/// Minus the derivative of the summed loss of some cells.
struct Wanted {
    loss: f64,
    /// By the normalized rows, past the block and through it.
    rows: [Vec<f32>; 2],
    up: Vec<f32>,
    down: Vec<f32>,
}

/// With `rows` in the place of the normalized table.
fn wanted(rows: &[f32], params: &[f32], shape: Shape, cells: &[Row], switches: Switches) -> Wanted {
    let Shape { width, hidden, .. } = shape;

    let by_candidate: Vec<f32> =
        (0..width).flat_map(|channel| rows[channel..].iter().step_by(width).copied()).collect();
    let (up, down) = (&params[shape.up(0)..shape.down(0)], &params[shape.down(0)..][..width * hidden]);
    let by_unit = |matrix: &[f32], columns: usize| -> Vec<f32> {
        (0..columns).flat_map(|column| matrix[column..].iter().step_by(columns).copied()).collect()
    };
    let (up_by_unit, down_by_channel) = (by_unit(up, hidden), by_unit(down, width));
    let read: Vec<[Vec<f32>; 4]> = rows
        .chunks(width)
        .map(|row| {
            let quarter = turned(row);
            [row.to_vec(), times(row, up, hidden), times(&quarter, up, hidden), quarter]
        })
        .collect();
    let Switches { numerator: numerator_vote, divisor: divisor_vote, gain } = switches;
    let mut loss
 = 0.0;
    let mut wanted = [vec![0.0f32; P * width], vec![0.0f32; P * width]];
    let (mut wanted_up, mut wanted_down) = (vec![0.0f32; width * hidden], vec![0.0f32; width * hidden]);
    for &[numerator, divisor, label] in cells {
        let (numerator, divisor, label) = (numerator as usize, divisor as usize, label as usize);
        let raised: Vec<f32> =
            read[numerator][1].iter().zip(&read[divisor][2]).map(|(first, second)| first + second).collect();
        let (mut active, mut slopes) = (Vec::with_capacity(hidden), Vec::with_capacity(hidden));
        for &value in &raised {
            let sigmoid = 1.0 / (1.0 + (-value).exp());
            let (odd, slope) = shape.bound.map_or((value, 1.0), |bound| {
                let curve = (value / bound as f32).tanh();
                (bound as f32 * curve, 1.0 - curve * curve)
            });
            active.push(odd * sigmoid);
            slopes.push(slope * sigmoid + odd * sigmoid * (1.0 - sigmoid));
        }
        let write = times(&active, down, width);
        let mean = write.iter().map(|value| value * value).sum::<f32>() / width as f32;
        let scale = (mean + RMS_EPS as f32).sqrt();
        let block: Vec<f32> = write.iter().map(|value| gain * value / scale).collect();
        let direct: Vec<f32> = read[numerator][0].iter().zip(&read[divisor][3]).map(|(x, y)| x + y).collect();
        let kept: Vec<f32> = read[numerator][0]
            .iter()
            .zip(&read[divisor][3])
            .map(|(x, y)| numerator_vote * x + divisor_vote * y)
            .collect();

        let state: Vec<f32> = kept.iter().zip(&block).map(|(x, y)| x + y).collect();
        let logits = times(&state, &by_candidate, P);
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut residual: Vec<f32> = logits.iter().map(|value| (value - top).exp()).collect();
        let sum: f32 = residual.iter().sum();
        loss += f64::from(top - logits[label]) + f64::from(sum).ln();
        residual.iter_mut().for_each(|value| *value /= -sum);
        // `1 − p` at the label, from the other classes, keeps its digits.
        residual[label] =
            -residual.iter().enumerate().filter(|&(class, _)| class != label).map(|(_, value)| value).sum::<f32>();
        let back = times(&residual, rows, width);

        let along = back.iter().zip(&write).map(|(x, y)| x * y).sum::<f32>() / width as f32 / (scale * scale);
        let before_norm: Vec<f32> = back.iter().zip(&write).map(|(x, y)| gain * (x - y * along) / scale).collect();
        let mut units = times(&before_norm, &down_by_channel, hidden);
        units.iter_mut().zip(&slopes).for_each(|(value, slope)| *value *= slope);
        let through = times(&units, &up_by_unit, width);
        for (row, value) in wanted_up.chunks_mut(hidden).zip(&direct) {
            row.iter_mut().zip(&units).for_each(|(sum, unit)| *sum += value * unit);
        }
        for (row, value) in wanted_down.chunks_mut(width).zip(&active) {
            row.iter_mut().zip(&before_norm).for_each(|(sum, entry)| *sum += value * entry);
        }
        let paths = [(&kept, &back, [numerator_vote, divisor_vote]), (&block, &through, [1.0, 1.0])];
        for (wanted, (state, back, votes)) in wanted.iter_mut().zip(paths) {

            for (row, value) in wanted.chunks_mut(width).zip(&residual) {
                row.iter_mut().zip(state).for_each(|(sum, entry)| *sum += value * entry);
            }
            let own = wanted[numerator * width..][..width].iter_mut().zip(back);
            own.for_each(|(sum, value)| *sum += votes[0] * value);
            // The transpose of `J` is `−J`.
            let own = wanted[divisor * width..][..width].iter_mut().zip(turned(back));
            own.for_each(|(sum, value)| *sum -= votes[1] * value);

        }
    }
    Wanted { loss, rows: wanted, up: wanted_up, down: wanted_down }
}

/// Minus the derivative of the mean loss of `cells` by the logarithm of the amplitude of each frequency
/// `0..=48` in the normalized rows, in all three roles: through `⟨r_a + J r_b, r_q⟩`, and through the block.
/// The pull of the normalization, the same for all frequencies, is not in it.
pub fn forces(params: &[f32], shape: Shape, cells: &[Row]) -> Vec<[f64; 2]> {
    forces_on(&normalized(&params[..P * shape.width], shape.width), params, shape, cells).0
}

/// `forces` with `rows` in the place of the normalized table, and the mean loss.
fn forces_on(rows: &[f32], params: &[f32], shape: Shape, cells: &[Row]) -> (Vec<[f64; 2]>, f64) {
    let width = shape.width;
    let Wanted { rows: wanted, loss, .. } = wanted(rows, params, shape, cells, Switches::of_the_model(shape));
    let (_, log) = discrete_log();
    let forces = (0..=FREQUENCIES)
        .map(|frequency| {
            let wave = coefficients(rows, width, &log, frequency);

            let weight = if frequency == 0 || frequency == FREQUENCIES { 1.0 } else { 2.0 } / ORDER as f64;
            [0, 1].map(|path| {
                let other = coefficients(&wanted[path], width, &log, frequency);
                let sum: f64 = wave.iter().flatten().zip(other.iter().flatten()).map(|(x, y)| x * y).sum();
                sum / weight / cells.len() as f64
            })
        })
        .collect();
    (forces, loss / cells.len() as f64)
}


/// Minus the gradient of the mean loss of `cells` by every weight, and the loss.
fn descent(params: &[f32], shape: Shape, cells: &[Row], switches: Switches) -> (Vec<f32>, f64) {
    let width = shape.width;
    let rows = normalized(&params[..P * width], width);
    let Wanted { loss, rows: [past, through], up, down } = wanted(&rows, params, shape, cells, switches);

    let count = cells.len() as f32;
    let mut all = Vec::with_capacity(params.len());
    for (row, (past, through)) in params[..P * width].chunks(width).zip(past.chunks(width).zip(through.chunks(width))) {
        let square = row.iter().map(|value| value * value).sum::<f32>() / width as f32 + RMS_EPS as f32;
        let both: Vec<f32> = past.iter().zip(through).map(|(x, y)| (x + y) / count).collect();
        let along = both.iter().zip(row).map(|(x, y)| x * y).sum::<f32>() / width as f32 / square;
        all.extend(both.iter().zip(row).map(|(x, y)| (x - y * along) / square.sqrt()));
    }
    all.extend(up.iter().chain(&down).map(|value| value / count));
    (all, loss / f64::from(count))
}

/// Takes the marked frequencies out of the 96 rows of the units of a table.
fn without(table: &mut [f32], width: usize, log: &[usize], marked: &[bool]) {
    let parts: Vec<_> = (1..=FREQUENCIES)
        .filter(|&frequency| marked[frequency - 1])
        .map(|frequency| (frequency, coefficients(table, width, log, frequency)))
        .collect();
    for (frequency, [real, imaginary]) in parts {
        for number in 1..P {
            let (sine, cosine) = (TAU * ((frequency * log[number]) % ORDER) as f64 / ORDER as f64).sin_cos();
            for (channel, value) in table[number * width..][..width].iter_mut().enumerate() {
                *value -= (real[channel] * cosine - imaginary[channel] * sine) as f32;
            }
        }
    }
}

/// What is done to the weights of a run, apart from the switches.
#[derive(Clone, Debug)]
pub enum Meddling {
    Nothing,
    /// Each initial weight times `1 + size · ξ`, `ξ` standard normal.
    Nudge(f32),
    /// The marked waves are held at zero in the table from this epoch on.
    Removal(usize, Vec<bool>),
}

/// Which waves of a race are to be taken out at a reading.
pub fn chosen(race: &Race, epoch: usize, which: &str) -> Result<Vec<bool>> {
    let reading = race.readings.iter().find(|reading| reading.update == epoch * 10).ok_or("no reading at the epoch")?;
    let mut order: Vec<usize> = (0..FREQUENCIES).collect();
    order.sort_by(|&x, &y| reading.tones[y].share.total_cmp(&reading.tones[x].share));
    let (winners, losers): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&place| race.winners[place]);
    let kept: Vec<usize> = match which {
        "winners" => winners,
        // Every second one from the strongest on.
        "half" => winners.iter().copied().step_by(2).collect(),
        // As many, and the strongest of the others.
        "losers" => losers[..winners.len()].to_vec(),
        other => return Err(format!("{other}: winners, half or losers").into()),
    };
    Ok((0..FREQUENCIES).map(|place| kept.contains(&place)).collect())
}

/// Trains `seed` on the processor as `train` does on the graphics card, with `switches` and `meddling`, and reads
/// it every third epoch to 90 and every tenth.
pub fn train_with(
    seed: u32,
    shape: Shape,
    adamw: AdamW,
    epochs: usize,
    (switches, meddling): (Switches, &Meddling),
) -> Race {

    let split = Split::new(seed);
    let mut sampler = data::Sampler::new(seed, split.train.len());
    let updates = split.train.len().div_ceil(data::BATCH);
    let mut params = data::initial(seed, shape.width, 1, shape.hidden);
    if let Meddling::Nudge(size) = *meddling {
        let noise = data::Random(u64::from(seed) + 777).normals(params.len(), f64::from(size));
        params.iter_mut().zip(noise).for_each(|(value, noise)| *value *= 1.0 + noise);
    }
    let (_, log) = discrete_log();
    let (mut moments, mut variances) = (vec![0.0f32; params.len()], vec![0.0f32; params.len()]);

    let mut race = Race { run: seed.to_string(), ..Race::default() };
    for update in 0..=epochs * updates {
        if update > 0 {
            let batch: Vec<Row> = sampler.next().iter().map(|&place| split.train[place]).collect();
            let (step, _) = descent(&params, shape, &batch, switches);
            let speed = (adamw.rate / (1.0 - adamw.beta1.powi(update as i32))) as f32;
            let root = (1.0 - adamw.beta2.powi(update as i32)).sqrt() as f32;
            let shrink = (1.0 - adamw.rate * adamw.decay) as f32;
            let (first, second) = (adamw.beta1 as f32, adamw.beta2 as f32);
            for (((param, moment), variance), value) in
                params.iter_mut().zip(&mut moments).zip(&mut variances).zip(&step)
            {
                *moment += (1.0 - first) * (value - *moment);
                *variance = second * *variance + (1.0 - second) * value * value;
                *param = *param * shrink + speed * *moment / (variance.sqrt() / root + adamw.epsilon as f32);
            }
        }
        let epoch = update / updates;
        if let Meddling::Removal(from, marked) = meddling
            && update >= from * updates
        {
            without(&mut params[..P * shape.width], shape.width, &log, marked);
        }
        if update % updates == 0 && (epoch % 10
 == 0 || epoch % 3 == 0 && epoch <= 90) {
            let halves = [&split.train, &split.heldout].map(|cells| logits(&params, shape, cells, switches));
            race.readings.push(read(update, &params, shape, &split, [&halves[0], &halves[1]]));
        }
    }
    race.winners = winners(&params, shape);
    race
}

/// Reads the weights after `update` updates, with the logits of the training and of the held-out half.
pub fn read(update: usize, params: &[f32], shape: Shape, split: &Split, logits: [&[f32]; 2]) -> Reading {
    let Shape { width, hidden, .. } = shape;
    let (_, log) = discrete_log();
    let table = &params[..P * width];
    let rows = normalized(table, width);
    let (up, down) = (&params[shape.up(0)..shape.down(0)], &params[shape.down(0)..][..width * hidden]);
    let (train_loss, train_right, places) = answers(logits[0], &split.train, &log);
    let (held_loss, held_right, _) = answers(logits[1], &split.heldout, &log);
    // The mean square of a unit wave is a half, but for the constant and for frequency 48.
    let weight = |frequency: usize| if frequency == 0 || frequency == FREQUENCIES { 1.0 } else { 0.5 };
    let total: f64 = rows[width..].iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / ORDER as f64;
    let tones = (1..=FREQUENCIES)
        .map(|frequency| {
            let parts = coefficients(&rows, width, &log, frequency);
            let amplitude = power(&parts);
            let quarter = [turned(&parts[0]), turned(&parts[1])];
            // `parts · matrix` over the units, through `Up` by its rows and through `Down` by its columns.
            let mut heard = vec![[[0.0f64; 2]; 3]; hidden];
            for channel in 0..width {
                for (unit, heard) in heard.iter_mut().enumerate() {
                    let read = f64::from(up[channel * hidden + unit]);
                    let write = f64::from(down[unit * width + channel]);
                    for side in 0..2 {
                        heard[0][side] += parts[side][channel] * read;
                        heard[1][side] += quarter[side][channel] * read;
                        heard[2][side] += parts[side][channel] * write;
                    }
                }
            }
            let mut tone = Tone {
                raw: (weight(frequency) * power(&coefficients(table, width, &log, frequency)) / width as f64).sqrt(),
                share: weight(frequency) * amplitude / total,
                ..Tone::default()
            };
            for [u, v, w] in heard {
                let squares = [u, v, w].map(|[real, imaginary]| real * real + imaginary * imaginary);
                tone.gains.iter_mut().zip(squares).for_each(|(sum, square)| *sum += square);
                tone.size += (squares[0] * squares[1] * squares[2]).sqrt() / 8.0;
                let product = [v[0] * w[0] - v[1] * w[1], v[0] * w[1] + v[1] * w[0]];
                tone.drive += (u[0] * product[0] + u[1] * product[1]) / 8.0;
            }
            let expected = [hidden as f64 / width as f64, hidden as f64 / width as f64, 1.0];
            for (gain, expected) in tone.gains.iter_mut().zip(expected) {
                *gain = (*gain / (expected * amplitude)).sqrt();
            }
            let cosine = |place: usize| (TAU * ((frequency * place) % ORDER) as f64 / ORDER as f64).cos();
            tone.pull = places.iter().enumerate().map(|(place, value)| value * cosine(place)).sum();
            tone
        })
        .collect();
    Reading {
        update,
        tones,
        row_norm: (table[width..].iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / (ORDER * width) as f64)
            .sqrt(),
        constant: power(&coefficients(&rows, width, &log, 0)) / total,
        constant_forces: [0.0; 2],
        loss: [train_loss, held_loss],
        right: [train_right, held_right],
    }
}

/// The forces on every frequency of one checkpoint, as it is and with some waves silenced: taken out of the
/// normalized rows and nothing put in their place, so the other waves keep their amplitudes.
pub struct Silenced {
    /// As it is; without the winners; without as many of the strongest losers.
    pub forces: [Vec<[f64; 2]>; 3],
    pub loss: [f64; 3],
    pub removed: [Vec<bool>; 3],
}

/// `silence` for one reading of `race`, which names the winners and gives the shares.
pub fn silence(params: &[f32], shape: Shape, split: &Split, race: &Race, epoch: usize) -> Result<Silenced> {
    let (_, log) = discrete_log();
    let removed = [vec![false; FREQUENCIES], chosen(race, epoch, "winners")?, chosen(race, epoch, "losers")?];
    let all = removed.each_ref().map(|marked| {
        let mut rows = normalized(&params[..P * shape.width], shape.width);
        without(&mut rows, shape.width, &log, marked);
        forces_on(&rows, params, shape, &split.train)
    });
    let loss = all.each_ref().map(|(_, loss)| *loss);
    Ok(Silenced { forces: all.map(|(forces, _)| forces), loss, removed })
}

/// A network through time.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Race {
    pub run: String,
    pub readings: Vec<Reading>,
    /// Whether each frequency is a main one at the last reading.
    pub winners: Vec<bool>,
}

pub fn winners(params: &[f32], shape: Shape) -> Vec<bool> {
    let main = crate::explain::main_frequencies(params, shape);
    (1..=FREQUENCIES).map(|frequency| main.contains(&frequency)).collect()
}

/// Reads the checkpoints `DIR/e*.bin` of a run of `seed`, in the order of their epochs.
pub fn checkpoints(folder: &Path, seed: u32, shape: Shape) -> Result<Race> {
    let mut files: Vec<_> = std::fs::read_dir(folder)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::result::Result<_, _>>()?;
    files.retain(|path| path.extension().is_some_and(|extension| extension == "bin"));
    files.sort();
    let split = Split::new(seed);
    let mut race = Race { run: seed.to_string(), ..Race::default() };
    for file in &files {
        let state = State::load(file)?;
        let switches = Switches::of_the_model(shape);
        let halves = [&split.train, &split.heldout].map(|cells| logits(&state.params, shape, cells, switches));
        let mut reading = read(state.step as usize, &state.params, shape, &split, [&halves[0], &halves[1]]);
        let forces = forces(&state.params, shape, &split.train);
        reading.constant_forces = forces[0];
        reading.tones.iter_mut().zip(&forces[1..]).for_each(|(tone, forces)| tone.forces = *forces);
        race.readings.push(reading);
        race.winners = winners(&state.params, shape);
    }
    Ok(race)
}

/// Trains `seed` as `train` does and reads the network after every update of the first `fine` epochs, after
/// every epoch until `epochs`.
pub fn watch(
    engine: &mut Engine,
    shape: Shape,
    seed: u32,
    adamw: AdamW,
    (fine, epochs): (usize, usize),
) -> Result<Race> {
    let split = Split::new(seed);
    let mut sampler = data::Sampler::new(seed, split.train.len());
    let updates = split.train.len().div_ceil(data::BATCH);
    // The graphics card trains while a few workers read what it has passed them.
    type Moment = (usize, Vec<f32>, [Vec<f32>; 2]);
    let readings = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| -> Result<()> {
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Moment>(READERS);
        let receiver = std::sync::Arc::new(std::sync::Mutex::new(receiver));
        for _ in 0..READERS {
            let (receiver, readings, split) = (receiver.clone(), &readings, &split);
            scope.spawn(move || {
                loop {
                    let moment = receiver.lock().expect("no reader panics").recv();
                    let Ok((update, params, halves)) = moment else { break };
                    let reading = read(update, &params, shape, split, [&halves[0], &halves[1]]);
                    readings.lock().expect("no reader panics").push(reading);
                }
            });
        }
        for update in 0..=epochs * updates {
            if update > 0 {
                let batch: Vec<Row> = sampler.next().iter().map(|&place| split.train[place]).collect();
                engine.forward(&batch)?;
                engine.backward(batch.len())?;
                engine.update(adamw)?;
            }
            if update <= fine * updates || update % updates == 0 {
                engine.forward(&split.train)?;
                let train = engine.read_logits(split.train.len())?;
                engine.forward(&split.heldout)?;
                let held = engine.read_logits(split.heldout.len())?;
                sender.send((update, engine.weights()?, [train, held]))?;
            }
        }
        Ok(())
    })?;
    let mut readings = readings.into_inner().expect("no reader panics");
    readings.sort_by_key(|reading: &Reading| reading.update);
    Ok(Race { run: seed.to_string(), readings, winners: winners(&engine.weights()?, shape) })
}

pub const TONES: &str = "run,update,frequency,raw,share,gain_numerator,gain_divisor,gain_candidate,size,drive,pull,winner,force_past,force_through";
pub const STEPS: &str = "run,update,row_norm,constant,train_loss,held_loss,train_right,held_right,constant_force_past,constant_force_through";

/// Appends a race to the two files of `write_header`.
pub fn write(race: &Race, tones: &mut impl Write, steps: &mut impl Write) -> Result<()> {
    let run = &race.run;
    for reading in &race.readings {
        let Reading { update, row_norm, constant, constant_forces, loss, right, .. } = reading;
        writeln!(
            steps,
            "{run},{update},{row_norm:.6e},{constant:.6e},{:.6e},{:.6e},{},{},{:.6e},{:.6e}",
            loss[0], loss[1], right[0], right[1], constant_forces[0], constant_forces[1]
        )?;
        for (place, (tone, &winner)) in reading.tones.iter().zip(&race.winners).enumerate() {
            let Tone { raw, share, gains, size, drive, pull, forces } = tone;
            writeln!(
                tones,
                "{run},{update},{},{raw:.5e},{share:.5e},{:.5e},{:.5e},{:.5e},{size:.5e},{drive:.5e},{pull:.5e},{},{:.5e},{:.5e}",
                place + 1,
                gains[0],
                gains[1],
                gains[2],
                u8::from(winner),
                forces[0],
                forces[1]
            )?;
        }
    }
    Ok(())
}

/// Reads back what `write` wrote.
pub fn load(tones: &Path, steps: &Path) -> Result<Vec<Race>> {
    let mut races: Vec<Race> = Vec::new();
    let steps = std::fs::read_to_string(steps)?;
    for line in steps.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        if races.last().is_none_or(|race| race.run != fields[0]) {
            races.push(Race { run: fields[0].into(), ..Race::default() });
        }
        races.last_mut().expect("a race was pushed").readings.push(Reading {
            update: fields[1].parse()?,
            tones: Vec::with_capacity(FREQUENCIES),
            row_norm: fields[2].parse()?,
            constant: fields[3].parse()?,
            loss: [fields[4].parse()?, fields[5].parse()?],
            right: [fields[6].parse()?, fields[7].parse()?],
            constant_forces: [8, 9].map(|place| fields.get(place).and_then(|field| field.parse().ok()).unwrap_or(0.0)),
        });
    }
    let text = std::fs::read_to_string(tones)?;
    let mut lines = text.lines().skip(1);
    for race in &mut races {
        for reading in &mut race.readings {
            race.winners.clear();
            for _ in 0..FREQUENCIES {
                let line = lines.next().ok_or("the tones end early")?;
                let fields: Vec<&str> = line.split(',').collect();
                if fields[0] != race.run || fields[1].parse::<usize>()? != reading.update {
                    return Err(format!("{line}: expected {} {}", race.run, reading.update).into());
                }
                // Readings made while training have no forces.
                let number = |place: usize| fields.get(place).map_or(Ok(0.0), |field| field.parse::<f64>());
                reading.tones.push(Tone {
                    raw: number(3)?,
                    share: number(4)?,
                    gains: [number(5)?, number(6)?, number(7)?],
                    size: number(8)?,
                    drive: number(9)?,
                    pull: number(10)?,
                    forces: [number(12)?, number(13)?],
                });
                race.winners.push(fields[11] == "1");
            }
        }
    }
    Ok(races)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model;
    use crate::waves;

    fn small() -> (Vec<f32>, Shape, Split) {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        (data::initial(11, 12, 1, 16), shape, Split::new(11))
    }

    fn whole(params: &[f32], shape: Shape, cells: &[Row]) -> Vec<f32> {
        logits(params, shape, cells, Switches::of_the_model(shape))
    }

    fn reading(params: &[f32], shape: Shape, split: &Split) -> Reading {
        let halves = [&split.train, &split.heldout].map(|cells| whole(params, shape, cells));
        read(0, params, shape, split, [&halves[0], &halves[1]])
    }

    #[test]
    fn logits_are_the_model() {
        let (params, shape, split) = small();
        let weights: Vec<f64> = params.iter().map(|&value| f64::from(value)).collect();
        let cells = &split.train[..20];
        for (&[numerator, divisor, _], fast) in cells.iter().zip(whole(&params, shape, cells).chunks(P)) {
            let exact = model::logits(&weights, shape, numerator, divisor);
            assert!(exact.iter().zip(fast).all(|(x, &y)| (x - f64::from(y)).abs() < 2e-4));
        }
    }

    /// The share, the drive and the size are those of `waves.rs`, and the gains are its amplitudes over the
    /// amplitude in the rows.
    #[test]
    fn tones_are_the_strengths() {
        let (params, shape, split) = small();
        let reading = reading(&params, shape, &split);
        let near = |x: f64, y: f64| (x - y).abs() < 1e-5 * (x.abs() + y.abs() + 1e-3);
        for (tone, strength) in reading.tones.iter().zip(waves::strengths(&params, shape)) {
            assert!(near(tone.share, strength.table), "{tone:?} {strength:?}");
            assert!(near(tone.drive, strength.drive) && near(tone.size, strength.size), "{tone:?} {strength:?}");
            let ratio = strength.roles[0] / strength.roles[2];
            assert!(near(tone.gains[0] / tone.gains[2] * (16.0f64 / 12.0).sqrt(), ratio), "{tone:?} {strength:?}");
        }
        assert!((reading.tones.iter().map(|tone| tone.share).sum::<f64>() + reading.constant - 1.0).abs() < 1e-5);
    }

    /// The pull is minus the derivative of the training loss by the amplitude of a clock added to the logits.
    #[test]
    fn the_pull_is_a_derivative() {
        let (params, shape, split) = small();
        let (_, log) = discrete_log();
        let plain = whole(&params, shape, &split.train);
        let frequency = 7;
        let shifted = |amplitude: f32| {
            let mut logits = plain.clone();
            for (&[numerator, divisor, _], logits) in split.train.iter().zip(logits.chunks_mut(P)) {
                for candidate in (1..P).filter(|_| numerator != 0) {
                    let place = 2 * ORDER + log[numerator as usize] - log[divisor as usize] - log[candidate];
                    let angle = TAU * ((frequency * place) % ORDER) as f64 / ORDER as f64;
                    logits[candidate] += amplitude * angle.cos() as f32;
                }
            }
            answers(&logits, &split.train, &log).0
        };
        let slope = (shifted(-0.05) - shifted(0.05)) / 0.1;
        let counted = split.train.iter().filter(|cell| cell[0] != 0).count() as f64 / split.train.len() as f64;
        let pull = reading(&params, shape, &split).tones[frequency - 1].pull * counted;
        assert!((slope - pull).abs() < 2e-3 * (1.0 + pull.abs()), "{slope} {pull}");
    }

    /// The two forces of each frequency add up to the derivative of the loss of a network whose normalized
    /// rows are scaled at that frequency: the rows are given so that the normalization of `logits` leaves
    /// them as they are but for a factor each, which `forces` leaves out, so all frequencies are compared
    /// less their common part `S_k Σ P_j`.
    #[test]
    fn forces_are_derivatives() {
        let (params, shape, split) = small();
        let (_, log) = discrete_log();
        let cells = &split.train[..400];
        let all = forces(&params, shape, cells);
        let width = shape.width;
        let rows = normalized(&params[..P * width], width);
        let loss = |params: &[f32]| answers(&whole(params, shape, cells), cells, &log).0;
        for frequency in [0, 3, 48] {
            let wave = coefficients(&rows, width, &log, frequency);
            let part = |number: usize, channel: usize| {
                let angle = TAU * ((frequency * log[number]) % ORDER) as f64 / ORDER as f64;
                wave[0][channel] * angle.cos() - wave[1][channel] * angle.sin()
            };
            let scaled = |amount: f64| {
                let mut params = params.clone();
                params[..P * width].copy_from_slice(&rows);
                for number in 1..P {
                    for channel in 0..width {
                        params[number * width + channel] += (amount * part(number, channel)) as f32;
                    }
                }
                loss(&params)
            };
            // The normalization takes from each row the part of the change along the row itself.
            let step = 0.02;
            let slope = (scaled(-step) - scaled(step)) / (2.0 * step);
            let mut along = params.clone();
            along[..P * width].copy_from_slice(&rows);
            let mut correction = 0.0;
            for number in 1..P {
                let row = &rows[number * width..][..width];
                let length: f64 =
                    (0..width).map(|channel| part(number, channel) * f64::from(row[channel])).sum::<f64>()
                        / width as f64;
                correction += length * row_force(&params, shape, cells, number);
            }
            let found = all[frequency][0] + all[frequency][1] - correction;
            assert!((slope - found).abs() < 0.02 * (1.0 + slope.abs()), "{frequency}: {slope} {found}");
        }
    }

    /// Minus the derivative of the loss by the logarithm of the length of one normalized row.
    fn row_force(params: &[f32], shape: Shape, cells: &[Row], number: usize) -> f64 {
        let weights: Vec<f64> = params.iter().map(|&value| f64::from(value)).collect();
        let loss = |factor: f64| -> f64 {
            let width = shape.width;
            let row = |x: usize| -> Vec<f64> {
                let factor = if x == number { factor } else { 1.0 };
                model::rms_norm(&weights[x * width..][..width]).iter().map(|value| value * factor).collect()
            };
            let rows: Vec<Vec<f64>> = (0..P).map(row).collect();
            let (up, down) = (&weights[shape.up(0)..], &weights[shape.down(0)..]);
            let mut total = 0.0;
            for &[a, b, label] in cells {
                let quarter = turned(&rows[b as usize]);
                let state: Vec<f64> = rows[a as usize].iter().zip(&quarter).map(|(x, y)| x + y).collect();
                let active: Vec<f64> = (0..shape.hidden)
                    .map(|unit| shape.activate((0..width).map(|c| state[c] * up[c * shape.hidden + unit]).sum()))
                    .collect();
                let write: Vec<f64> = (0..width)
                    .map(|c| (0..shape.hidden).map(|unit| active[unit] * down[unit * width + c]).sum())
                    .collect();
                let write = model::rms_norm(&write);
                let logits: Vec<f64> = rows
                    .iter()
                    .map(|row| (0..width).map(|c| row[c] * (state[c] + shape.gain() * write[c])).sum())
                    .collect();
                let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                total +=
                    top - logits[label as usize] + logits.iter().map(|value| (value - top).exp()).sum::<f64>().ln();
            }
            total / cells.len() as f64
        };
        (loss(1.0 - 1e-4) - loss(1.0 + 1e-4)) / 2e-4
    }

    /// A step along `descent` changes the loss by its square, in the table, in `Up` and in `Down`, with both
    /// settings of the switches.
    #[test]
    fn descent_is_the_gradient() {
        let (params, shape, split) = small();
        let (_, log) = discrete_log();
        let cells = &split.train[..512];
        for switches in [Switches::of_the_model(shape), Switches { numerator: 0.25, divisor: 0.5, gain: 1.0 }
] {
            let (step, loss) = descent(&params, shape, cells, switches);
            let measure = |params: &[f32]| answers(&logits(params, shape, cells, switches), cells, &log).0;
            assert!((loss - measure(&params)).abs() < 1e-4 * loss);
            for part in [0..shape.up(0), shape.up(0)..shape.down(0), shape.down(0)..params.len()] {
                let square: f64 = step[part.clone()].iter().map(|&value| f64::from(value).powi(2)).sum();
                let length = 0.02 / square.sqrt();
                let moved = |sign: f64| {
                    let mut params = params.clone();
                    for place in part.clone() {
                        params[place] += (sign * length * f64::from(step[place])) as f32;
                    }
                    measure(&params)
                };
                let slope = (moved(-1.0) - moved(1.0)) / (2.0 * length);
                assert!((slope / square - 1.0).abs() < 0.03, "{part:?}: {slope} {square}");
            }
        }
    }

    /// The waves that are taken out are gone and the others are as they were.
    #[test]
    fn waves_are_taken_out() {
        let (params, shape, _) = small();
        let (_, log) = discrete_log();
        let width = shape.width;
        let mut table = params[..P * width].to_vec();
        let marked: Vec<bool> = (1..=FREQUENCIES).map(|frequency| [3, 48].contains(&frequency)).collect();
        without(&mut table, width, &log, &marked);
        for frequency in 0..=FREQUENCIES {
            let [before, after] =
                [&params[..P * width], &table].map(|table| power(&coefficients(table, width, &log, frequency)));
            let expected = if [3, 48].contains(&frequency) { 0.0 } else { before };
            assert!((after - expected).abs() < 1e-6 * before, "{frequency}: {before} {after}");
        }
    }

    #[test]
    fn a_race_reads_back() -> Result<()> {

        let (params, shape, split) = small();
        let race = Race {
            run: "11".into(),
            readings: vec![reading(&params, shape, &split)],
            winners: winners(&params, shape),
        };
        let folder = std::env::temp_dir().join(format!("race-timeline-{}", std::process::id()));
        std::fs::create_dir_all(&folder)?;
        let (tones, steps) = (folder.join("tones.csv"), folder.join("steps.csv"));
        let (mut first, mut second) = (std::fs::File::create(&tones)?, std::fs::File::create(&steps)?);
        writeln!(first, "{TONES}")?;
        writeln!(second, "{STEPS}")?;
        write(&race, &mut first, &mut second)?;
        let back = load(&tones, &steps)?;
        std::fs::remove_dir_all(&folder)?;
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].winners, race.winners);
        let close = |x: f64, y: f64| (x - y).abs() <= 1e-4 * (x.abs() + y.abs());
        assert!(back[0].readings[0].tones.iter().zip(&race.readings[0].tones).all(|(x, y)| close(x.drive, y.drive)));
        Ok(())
    }
}
