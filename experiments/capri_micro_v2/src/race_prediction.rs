//! S16 of `task.md`: can the frequencies that win be told from the weights at epoch 0?
//!
//! Let `e_k ∈ C^width` be the wave of the normalized rows at frequency `k`, `r_{5^t} = Σ_k Re(e_k
//! e^{2πikt/96})` beside a constant. Unit `i` of the one block reads `u = ⟨Up_i, e_k⟩` and
//! `v = ⟨Up_i, J e_k⟩` and writes `w = ⟨Down_i, e_k⟩`, so the drive of `waves.rs` is one cubic form
//! `D(e_k) = Re Σ_i u v̄ w̄ / 8`, the same for all frequencies, taken at 48 vectors. A score is a number for
//! each frequency made of `e_k`, `Up` and `Down`, and of the gradient of the loss there: on the whole
//! table, which knows the weights only, or on the seed's own half, which knows the split too.
//!
//! `race-prediction features` writes the scores of each network, `judge` asks how well each foretells
//! the winners, one network at a time, `fit` finds the weights of a combined score, and `twins` uses the
//! end of another run in place of a score.

use crate::Result;
use crate::data::{P, Row, Split};
use crate::engine::State;
use crate::explain;
use crate::model::{self, RMS_EPS, Shape};
use crate::neurons;
use crate::spectrum::{C, discrete_log};
use std::f64::consts::TAU;
use std::io::Write;
use std::path::{Path, PathBuf};

mod checks;

/// The order of the unit group.
const ORDER: usize = P - 1;
const FREQUENCIES: usize = ORDER / 2;
/// Threads of a slot of the machine.
const THREADS: usize = 3;
/// How many of the highest scores are taken as the foretold winners.
const PICKED: usize = 8;

fn times((x, y): C, (z, t): C) -> C {
    (x * z - y * t, x * t + y * z)
}

fn conjugate((x, y): C) -> C {
    (x, -y)
}

fn length((x, y): C) -> f64 {
    x.hypot(y)
}

/// `J r`: each pair of channels a quarter further.
fn turned(row: &[f64]) -> Vec<f64> {
    (0..row.len()).map(|c| if c % 2 == 0 { -row[c + 1] } else { row[c - 1] }).collect()
}

/// The transpose of `J`, its inverse.
fn turned_back(row: &[f64]) -> Vec<f64> {
    (0..row.len()).map(|c| if c % 2 == 0 { row[c + 1] } else { -row[c - 1] }).collect()
}

/// `sum += factor * row`.
fn add(sum: &mut [f64], factor: f64, row: &[f64]) {
    sum.iter_mut().zip(row).for_each(|(sum, value)| *sum += factor * value);
}

fn dot(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(x, y)| x * y).sum()
}

fn normalized_rows(weights: &[f64], shape: Shape) -> Vec<Vec<f64>> {
    weights[..P * shape.width].chunks(shape.width).map(model::rms_norm).collect()
}

/// The derivative of the activation `c tanh(h/c) σ(h)`, or of SiLU without a bound.
fn slope(shape: Shape, value: f64) -> f64 {
    let sigmoid = 1.0 / (1.0 + (-value).exp());
    let (line, line_slope) = match shape.bound {
        None => (value, 1.0),
        Some(bound) => {
            let tanh = (value / bound).tanh();
            (bound * tanh, 1.0 - tanh * tanh)
        }
    };
    line_slope * sigmoid + line * sigmoid * (1.0 - sigmoid)
}

/// The gradient of the mean cross-entropy of `rows` in a one-block network, in binary64.
pub fn gradient(weights: &[f64], shape: Shape, rows: &[Row]) -> Vec<f64> {
    assert!(shape.depth == 1 && !shape.input_norm);
    let Shape { width, hidden, .. } = shape;
    let table = normalized_rows(weights, shape);
    let (up, down) = (&weights[shape.up(0)..shape.down(0)], &weights[shape.down(0)..]);
    let read_up = |row: &[f64]| {
        let mut sum = vec![0.0; hidden];
        row.iter().zip(up.chunks(hidden)).for_each(|(&value, up)| add(&mut sum, value, up));
        sum
    };
    let turned_table: Vec<Vec<f64>> = table.iter().map(|row| turned(row)).collect();
    let numerator: Vec<Vec<f64>> = table.iter().map(|row| read_up(row)).collect();
    let divisor: Vec<Vec<f64>> = turned_table.iter().map(|row| read_up(row)).collect();
    let (mut to_table, mut to_down) = (vec![vec![0.0; width]; P], vec![0.0; hidden * width]);
    let (mut to_numerator, mut to_divisor) = (vec![vec![0.0; hidden]; P], vec![vec![0.0; hidden]; P]);
    for &[a, b, answer] in rows {
        let (a, b) = (a as usize, b as usize);
        let raised: Vec<f64> = numerator[a].iter().zip(&divisor[b]).map(|(u, v)| u + v).collect();
        let active: Vec<f64> = raised.iter().map(|&value| shape.activate(value)).collect();
        let mut raw = vec![0.0; width];
        active.iter().zip(down.chunks(width)).for_each(|(&value, down)| add(&mut raw, value, down));
        let scale = (dot(&raw, &raw) / width as f64 + RMS_EPS).sqrt();
        let gain = shape.gain() / scale;
        let state: Vec<f64> = (0..width).map(|c| table[a][c] + turned_table[b][c] + gain * raw[c]).collect();
        let logits: Vec<f64> = table.iter().map(|row| dot(row, &state)).collect();
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = logits.iter().map(|value| (value - top).exp()).sum();
        let mut to_state = vec![0.0; width];
        for (candidate, value) in logits.iter().enumerate() {
            let right = f64::from(u8::from(candidate == answer as usize));
            let error = (value - top).exp() / total - right;
            if error.abs() > 1e-18 {
                add(&mut to_state, error, &table[candidate]);
                add(&mut to_table[candidate], error, &state);
            }
        }
        add(&mut to_table[a], 1.0, &to_state);
        add(&mut to_table[b], 1.0, &turned_back(&to_state));
        let along = dot(&raw, &to_state) / (width as f64 * scale * scale);
        let to_raw: Vec<f64> = to_state.iter().zip(&raw).map(|(d, r)| gain * (d - along * r)).collect();
        for unit in 0..hidden {
            let row = unit * width..(unit + 1) * width;
            add(&mut to_down[row.clone()], active[unit], &to_raw);
            let to_raised = dot(&down[row], &to_raw) * slope(shape, raised[unit]);
            to_numerator[a][unit] += to_raised;
            to_divisor[b][unit] += to_raised;
        }
    }
    let mut to_up = vec![0.0; width * hidden];
    for number in 0..P {
        for channel in 0..width {
            let place = channel * hidden..(channel + 1) * hidden;
            add(&mut to_up[place.clone()], table[number][channel], &to_numerator[number]);
            add(&mut to_up[place], turned_table[number][channel], &to_divisor[number]);
        }
        let back = |signal: &[f64]| -> Vec<f64> { up.chunks(hidden).map(|up| dot(up, signal)).collect() };
        add(&mut to_table[number], 1.0, &back(&to_numerator[number]));
        add(&mut to_table[number], 1.0, &turned_back(&back(&to_divisor[number])));
    }
    let mut all = Vec::with_capacity(weights.len());
    for ((row, to_row), entry) in table.iter().zip(&to_table).zip(weights.chunks(width)) {
        let scale = (dot(entry, entry) / width as f64 + RMS_EPS).sqrt();
        let along = dot(row, to_row) / width as f64;
        all.extend(to_row.iter().zip(row).map(|(d, r)| (d - along * r) / scale));
    }
    all.extend(to_up);
    all.extend(to_down);
    all.iter_mut().for_each(|value| *value /= rows.len() as f64);
    all
}

/// The trilinear parts of a network: the wave `e_k` of the rows, what the units make of it, and the
/// share of the rows' power, for the frequencies `1..=48`.
///
/// The waves of frequency 48 are signs, `cos(πt)`: one real number each, where the others hold two. All its
/// amplitudes are doubled here, as if 48 and 96 − 48 were two frequencies, and its share is twice its
/// true one (`table_share` in the scores). This is what puts it on the others' footing. In orthonormal
/// coordinates the mean over the table of `u v w` is `(1/96)^{3/2}` times `û v̂ ŵ` at 48 and
/// `(1/96)^{3/2} / √2` times `Re(û v̂* ŵ*)` elsewhere, so the aligned flow is `s' = s²` for
/// `s = |û|` at 48 and `|û| / √2` elsewhere: `√96` times the doubled amplitude over 2, and `√96` times
/// the amplitude over 2.
struct Waves {
    rows: Vec<Vec<C>>,
    /// `u`, `v` and `w`, by frequency, then by unit.
    units: Vec<Vec<[C; 3]>>,
    shares: Vec<f64>,
}

fn waves(weights: &[f64], shape: Shape) -> Waves {
    let Shape { width, hidden, .. } = shape;
    let table = normalized_rows(weights, shape);
    let (_, log) = discrete_log();
    let (up, down) = (&weights[shape.up(0)..shape.down(0)], &weights[shape.down(0)..]);
    let power: f64 = table[1..].iter().flatten().map(|value| value * value).sum();
    let mut all = Waves { rows: Vec::new(), units: Vec::new(), shares: Vec::new() };
    for frequency in 1..=FREQUENCIES {
        let weight = 2.0 / ORDER as f64;
        let (mut cosine, mut sine) = (vec![0.0; width], vec![0.0; width]);
        for number in 1..P {
            let angle = TAU * ((frequency * log[number]) % ORDER) as f64 / ORDER as f64;
            add(&mut cosine, weight * angle.cos(), &table[number]);
            add(&mut sine, -weight * angle.sin(), &table[number]);
        }
        let read_up = |row: &[f64]| {
            let mut sum = vec![0.0; hidden];
            row.iter().zip(up.chunks(hidden)).for_each(|(&value, up)| add(&mut sum, value, up));
            sum
        };
        let (u, v) = ([read_up(&cosine), read_up(&sine)], [read_up(&turned(&cosine)), read_up(&turned(&sine))]);
        let units = (0..hidden).map(|unit| {
            let write = &down[unit * width..(unit + 1) * width];
            [(u[0][unit], u[1][unit]), (v[0][unit], v[1][unit]), (dot(write, &cosine), dot(write, &sine))]
        });
        all.units.push(units.collect());
        let square = dot(&cosine, &cosine) + dot(&sine, &sine);
        all.shares.push(square * FREQUENCIES as f64 / power);
        all.rows.push(cosine.into_iter().zip(sine).collect());
    }
    all
}

/// `u v̄ w̄ / 8` of one unit: its real part is what it adds to the drive.
fn coupling([u, v, w]: &[C; 3]) -> C {
    let (real, imaginary) = times(times(*u, conjugate(*v)), conjugate(*w));
    (real / 8.0, imaginary / 8.0)
}

impl Waves {
    fn drives(&self) -> Vec<f64> {
        self.units.iter().map(|units| units.iter().map(|unit| coupling(unit).0).sum()).collect()
    }

    fn sizes(&self) -> Vec<f64> {
        self.units.iter().map(|units| units.iter().map(|unit| length(coupling(unit))).sum()).collect()
    }

    /// What tells one `e_k` from another beside its length, all without a dimension: `|e·e|² / |e|⁴`, 0
    /// for a circle; `|e* J e| / |e|²`; its mean squared overlap with the other frequencies' waves, plain
    /// and turned by `J`; and `(Σ_c |e_c|)² / (width · |e|²)`, 1 when all channels hold the same.
    fn shapes(&self) -> [Vec<f64>; 4] {
        let product = |first: &[C], second: &[C], conjugated: bool| {
            first.iter().zip(second).fold((0.0, 0.0), |sum: C, (&x, &y)| {
                let term = times(if conjugated { conjugate(x) } else { x }, y);
                (sum.0 + term.0, sum.1 + term.1)
            })
        };
        let turn = |row: &Vec<C>| -> Vec<C> {
            let part = |read: fn(&C) -> f64| turned(&row.iter().map(read).collect::<Vec<_>>());
            part(|value| value.0).into_iter().zip(part(|value| value.1)).collect()
        };
        let square = |row: &Vec<C>| row.iter().map(|value| value.0 * value.0 + value.1 * value.1).sum::<f64>();
        let turned_rows: Vec<Vec<C>> = self.rows.iter().map(turn).collect();
        let squares: Vec<f64> = self.rows.iter().map(square).collect();
        let mut all = [const { Vec::new() }; 4];
        for (place, row) in self.rows.iter().enumerate() {
            all[0].push((length(product(row, row, false)) / squares[place]).powi(2));
            all[1].push(length(product(row, &turned_rows[place], true)) / squares[place]);
            let overlap: f64 = (0..self.rows.len())
                .filter(|&other| other != place)
                .flat_map(|other| {
                    [&self.rows[other], &turned_rows[other]].map(|second| {
                        let both = [true, false].map(|conjugated| length(product(row, second, conjugated)).powi(2));
                        (both[0] + both[1]) / (squares[place] * squares[other])
                    })
                })
                .sum();
            all[2].push(overlap / (4 * (self.rows.len() - 1)) as f64);
            all[3].push(
                row.iter().map(|&value| length(value)).sum::<f64>().powi(2) / (row.len() as f64 * squares[place]),
            );
        }
        all
    }

    /// `Re(e·e) / |e|²`: how much more of the wave is cosine than sine, 1 for a pure cosine of `log x`.
    fn even_parts(&self) -> Vec<f64> {
        let part = |row: &Vec<C>| {
            let (even, odd) = row.iter().fold((0.0, 0.0), |sum: C, &(x, y)| (sum.0 + x * x, sum.1 + y * y));
            (even - odd) / (even + odd)
        };
        self.rows.iter().map(part).collect()
    }

    /// The length of the gradient of `D(e_k)`: by the table (through `e_k`, times `√(width / 48)`, the
    /// length of the gradient by the weights of the table) and by the units' weights.
    fn gains(&self, weights: &[f64], shape: Shape) -> [Vec<f64>; 2] {
        let Shape { width, hidden, .. } = shape;
        let (up, down) = (&weights[shape.up(0)..shape.down(0)], &weights[shape.down(0)..]);
        let mut gains = [Vec::new(), Vec::new()];
        for (row, units) in self.rows.iter().zip(&self.units) {
            // The conjugate of the gradient by `e_k`: `Σ_i Up_i v̄ w̄ + Jᵀ Up_i ū w + Down_i ū v`.
            let (mut by_row, mut by_units) = (vec![(0.0, 0.0); width], 0.0);
            let turned_row: Vec<C> =
                (0..width).map(|c| if c % 2 == 0 { (-row[c + 1].0, -row[c + 1].1) } else { row[c - 1] }).collect();
            for (unit, &[u, v, w]) in units.iter().enumerate() {
                let direct = times(conjugate(v), conjugate(w));
                let through_turn = times(conjugate(u), w);
                let write = times(conjugate(u), v);
                for channel in 0..width {
                    let read = up[channel * hidden + unit];
                    let paired = if channel % 2 == 0 { channel + 1 } else { channel - 1 };
                    let read_back = if channel % 2 == 0 { 1.0 } else { -1.0 } * up[paired * hidden + unit];
                    let written = down[unit * width + channel];
                    by_row[channel].0 += read * direct.0 + read_back * through_turn.0 + written * write.0;
                    by_row[channel].1 += read * direct.1 + read_back * through_turn.1 + written * write.1;
                    let to_up = times(row[channel], direct).0 + times(turned_row[channel], through_turn).0;
                    let to_down = times(row[channel], write).0;
                    by_units += to_up * to_up + to_down * to_down;
                }
            }
            let square: f64 = by_row.iter().map(|value| value.0 * value.0 + value.1 * value.1).sum();
            gains[0].push((square * width as f64 / FREQUENCIES as f64).sqrt() / 8.0);
            gains[1].push(by_units.sqrt() / 8.0);
        }
        gains
    }
}

/// `value` for each frequency over the columns of a file.
pub type Scores = Vec<(String, Vec<f64>)>;

/// The scores that the weights alone give.
fn scores_of_weights(weights: &[f64], shape: Shape) -> Scores {
    let waves = waves(weights, shape);
    let role = |place: usize| -> Vec<f64> {
        let square = |units: &Vec<[C; 3]>| units.iter().map(|unit| length(unit[place]).powi(2)).sum::<f64>();
        waves.units.iter().map(|units| square(units).sqrt()).collect()
    };
    let roles = [role(0), role(1), role(2)];
    let (drives, sizes) = (waves.drives(), waves.sizes());
    let over_units = |read: &dyn Fn(&[C; 3]) -> f64, fold: fn(f64, f64) -> f64| -> Vec<f64> {
        waves.units.iter().map(|units| units.iter().map(read).fold(0.0, fold)).collect()
    };
    // Each unit votes for the frequency it helps most.
    let mut votes = vec![0.0; FREQUENCIES];
    let mut votes_by_size = vec![0.0; FREQUENCIES];
    for unit in 0..shape.hidden {
        let aligned = |place: usize| coupling(&waves.units[place][unit]).0;
        let largest = |read: &dyn Fn(usize) -> f64| {
            (0..FREQUENCIES).max_by(|&x, &y| read(x).total_cmp(&read(y))).expect("48 frequencies")
        };
        votes[largest(&aligned)] += 1.0;
        votes_by_size[largest(&|place| length(coupling(&waves.units[place][unit])))] += 1.0;
    }
    let [table_gain, unit_gain] = waves.gains(weights, shape);
    let product = (0..FREQUENCIES).map(|k| roles[0][k] * roles[1][k] * roles[2][k]).collect();
    let alignment = drives.iter().zip(&sizes).map(|(drive, size)| drive / size).collect();
    let both = table_gain.iter().zip(&unit_gain).map(|(x, y)| x * x + y * y).collect();
    let [numerator, divisor, candidate] = roles;
    let shapes = waves.shapes();
    let [circular, turned_overlap, crowding, spread] = shapes;
    let mut table_share = waves.shares.clone();
    table_share[FREQUENCIES - 1] /= 2.0;
    let sign_wave = (1..=FREQUENCIES).map(|frequency| f64::from(u8::from(frequency == FREQUENCIES))).collect();
    // The block's copy of the numerator into its own logit, to first order.
    let self_copy = over_units(&|&[u, _, w]| times(u, conjugate(w)).0, |x, y| x + y);
    let named: [(&str, Vec<f64>); 24] = [
        ("self_copy", self_copy),
        ("table_share", table_share),
        ("wave_share", waves.shares.clone()),
        ("sign_wave", sign_wave),
        ("numerator", numerator),
        ("divisor", divisor),
        ("candidate", candidate),
        ("roles_product", product),
        ("size", sizes),
        ("drive", drives),
        ("alignment", alignment),
        ("helping_drive", over_units(&|unit| coupling(unit).0.max(0.0), |x, y| x + y)),
        ("squared_drive", over_units(&|unit| coupling(unit).0.max(0.0).powi(2), |x, y| x + y)),
        ("strongest_unit", over_units(&|unit| coupling(unit).0, f64::max)),
        ("votes", votes),
        ("votes_by_size", votes_by_size),
        ("table_gain", table_gain),
        ("unit_gain", unit_gain),
        ("drive_gain", both),
        ("circular", circular),
        ("turned_overlap", turned_overlap),
        ("crowding", crowding),
        ("channel_spread", spread),
        ("even_part", waves.even_parts()),
    ];
    named.into_iter().map(|(name, values)| (name.to_owned(), values)).collect()
}

/// How the drive, the size and the share move when the weights go down `gradient`, by a small step
/// (`flow`), or by its signs, as Adam's first update does, over 1, 10 and 40 updates of the rate 0.001.
fn scores_of_gradient(weights: &[f64], shape: Shape, gradient: &[f64], cells: &str) -> Scores {
    let before = waves(weights, shape);
    let (drives, sizes) = (before.drives(), before.sizes());
    let step = |distance: f64, direction: &dyn Fn(f64) -> f64| {
        let moved: Vec<f64> =
            weights.iter().zip(gradient).map(|(weight, slope)| weight - distance * direction(*slope)).collect();
        waves(&moved, shape)
    };
    let change = |after: &[f64], before: &[f64]| after.iter().zip(before).map(|(x, y)| x - y).collect::<Vec<_>>();
    let mut all = Scores::new();
    let largest = gradient.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
    let flow = step(1e-5 / largest, &|slope| slope);
    all.push((format!("flow_drive_{cells}"), change(&flow.drives(), &drives)));
    all.push((format!("flow_size_{cells}"), change(&flow.sizes(), &sizes)));
    all.push((format!("flow_share_{cells}"), change(&flow.shares, &before.shares)));
    for (updates, distance) in [(1, 0.001), (10, 0.01), (40, 0.04)] {
        let after = step(distance, &|slope| if slope == 0.0 { 0.0 } else { slope.signum() });
        if updates == 1 {
            all.push((format!("sign_drive_change_{cells}"), change(&after.drives(), &drives)));
            all.push((format!("sign_share_change_{cells}"), change(&after.shares, &before.shares)));
        } else {
            all.push((format!("drive_after_{updates}_{cells}"), after.drives()));
            all.push((format!("size_after_{updates}_{cells}"), after.sizes()));
            all.push((format!("share_after_{updates}_{cells}"), after.shares));
        }
    }
    all
}

/// The characters of the trained cells that fold frequency `k` onto itself. With `U`, `V` and `W` the
/// waves of a unit, the mean of `u(a) v(b) w(a/b)` over the trained cells is
/// `Re(U V̄ W̄ + U V W m(2k, 0) + U V W̄ m(0, 2k) + U V̄ W m(2k, −2k)) / 4`, `m(j, l)` the mean of
/// `χ_j(a) χ_l(b)` there, 0 over the whole table: the first term is the drive.
fn scores_of_split(weights: &[f64], shape: Shape, rows: &[Row]) -> Scores {
    let (_, log) = discrete_log();
    let cells: Vec<_> =
        rows.iter().filter(|row| row[0] != 0).map(|row| (log[row[0] as usize], log[row[1] as usize])).collect();
    let mean = |by_numerator: usize, by_divisor: usize| -> C {
        let sum = cells.iter().fold((0.0, 0.0), |sum: C, &(a, b)| {
            let angle = TAU * ((by_numerator * a + by_divisor * b) % ORDER) as f64 / ORDER as f64;
            (sum.0 + angle.cos(), sum.1 + angle.sin())
        });
        (sum.0 / cells.len() as f64, sum.1 / cells.len() as f64)
    };
    let waves = waves(weights, shape);
    let mut columns = vec![Vec::new(); 5];
    for frequency in 1..=FREQUENCIES {
        let twice = 2 * frequency % ORDER;
        let sums = [mean(twice, 0), mean(0, twice), mean(twice, (ORDER - twice) % ORDER)];
        for (column, sum) in columns.iter_mut().zip(sums) {
            column.push(length(sum));
        }
        columns[3].push(sums.iter().map(|&sum| length(sum).powi(2)).sum::<f64>().sqrt());
        let trained = waves.units[frequency - 1].iter().map(|&[u, v, w]| {
            let terms = [(v, w), (v, conjugate(w)), (conjugate(v), w)];
            let folded: f64 = terms.iter().zip(sums).map(|(&(v, w), sum)| times(times(times(u, v), w), sum).0).sum();
            coupling(&[u, v, w]).0 + folded / 8.0
        });
        columns[4].push(trained.sum());
    }
    let names = ["split_numerator", "split_divisor", "split_answer", "split_total", "trained_drive"];
    names.iter().zip(columns).map(|(name, column)| ((*name).to_owned(), column)).collect()
}

/// The cells of the whole table, in no order that matters.
fn whole_table() -> Vec<Row> {
    let Split { train, heldout } = Split::new(0);
    train.into_iter().chain(heldout).collect()
}

/// What share of the units' strength each frequency holds (`neurons.rs`).
fn unit_shares(params: &[f32], shape: Shape) -> Vec<f64> {
    let units = neurons::units(params, shape);
    let total: f64 = units.iter().map(|unit| unit.strength).sum();
    let mut shares = vec![0.0; FREQUENCIES];
    for unit in units {
        shares[unit.k[0] - 1] += unit.strength / total;
    }
    shares
}

/// Runs `work` on every item, `THREADS` at a time, and returns the results in order.
fn in_parallel<Item: Sync, Output: Send>(items: &[Item], work: impl Fn(&Item) -> Output + Sync) -> Vec<Output> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, Output)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let place = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(item) = items.get(place) else {
                            return done;
                        };
                        done.push((place, work(item)));
                    }
                })
            })
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().expect("a worker finishes")).collect()
    });
    all.sort_by_key(|(place, _)| *place);
    all.into_iter().map(|(_, output)| output).collect()
}

/// `FIRST-LAST`, both included, or a list `SEED,...`.
fn range(text: &str) -> Result<Vec<u32>> {
    match text.split_once('-') {
        Some((first, last)) => Ok((first.parse()?..=last.parse()?).collect()),
        None => Ok(text.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?),
    }
}

/// The checkpoint of `epoch`, or the last one for `usize::MAX`, of the run whose directory name holds
/// `-s{seed}-` followed by the trial, of decay 0.01.
fn checkpoint(root: &Path, seed: &str, epoch: usize) -> Result<PathBuf> {
    for entry in std::fs::read_dir(root)? {
        let path = entry?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if name.contains(&format!("-s{seed}-0.001_0.01_")) {
            if epoch == usize::MAX {
                let files = std::fs::read_dir(&path)?.map(|file| file.map(|file| file.path()));
                let files: Vec<PathBuf> = files.collect::<std::result::Result<_, _>>()?;
                return files.into_iter().max().ok_or_else(|| "an empty directory".into());
            }
            return Ok(path.join(format!("e{epoch:05}.bin")));
        }
    }
    Err(format!("no run of seed {seed} in {}", root.display()).into())
}

/// `features WIDTH DEPTH HIDDEN OUT.csv ROOT FIRST-LAST EPOCH,... FINAL [--plain]`: every score of every
/// frequency at each epoch, beside what the network holds at epoch `FINAL`, at its last checkpoint for `last`. `--plain` leaves the scores
/// of the gradient out.
fn write_features(shape: Shape, [out, root, seeds, epochs, last]: [&String; 5], plain: bool) -> Result<()> {
    let epochs: Vec<usize> = epochs.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    let last = if last == "last" { usize::MAX } else { last.parse()? };
    let seeds = range(seeds)?;
    let whole = whole_table();
    let read = |seed: &u32| -> Result<(String, Vec<String>)> {
        let seed = *seed;
        let root = Path::new(root);
        let end = State::load(&checkpoint(root, &seed.to_string(), last)?)?.params;
        let main = explain::main_frequencies(&end, shape);
        let shares = unit_shares(&end, shape);
        let split = Split::new(seed);
        let (mut header, mut lines) = (String::new(), Vec::new());
        for &epoch in &epochs {
            let state = State::load(&checkpoint(root, &seed.to_string(), epoch)?)?;
            let weights: Vec<f64> = state.params.iter().copied().map(f64::from).collect();
            let mut scores = scores_of_weights(&weights, shape);
            scores.extend(scores_of_split(&weights, shape, &split.train));
            if !plain {
                for (cells, rows) in [("whole", &whole), ("half", &split.train)] {
                    scores.extend(scores_of_gradient(&weights, shape, &gradient(&weights, shape, rows), cells));
                }
            }
            let names: Vec<&str> = scores.iter().map(|(name, _)| name.as_str()).collect();
            header = format!("seed,epoch,frequency,main,final_strength,{}", names.join(","));
            for place in 0..FREQUENCIES {
                let values: Vec<String> = scores.iter().map(|(_, values)| format!("{:.6e}", values[place])).collect();
                let won = u8::from(main.contains(&(place + 1)));
                lines.push(format!("{seed},{epoch},{},{won},{:.6e},{}", place + 1, shares[place], values.join(",")));
            }
        }
        Ok((header, lines))
    };
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    for (place, result) in in_parallel(&seeds, read).into_iter().enumerate() {
        let (header, lines) = result?;
        if place == 0 {
            writeln!(file, "{header}")?;
        }
        for line in lines {
            writeln!(file, "{line}")?;
        }
    }
    Ok(())
}

/// One network at one epoch: which frequencies won, and every column by frequency.
struct Network {
    seed: u32,
    won: Vec<bool>,
    columns: Vec<Vec<f64>>,
}

/// The networks of a file of `features` at `epoch`, and the names of its columns.
fn networks(file: &str, seeds: &[u32], epoch: usize) -> Result<(Vec<String>, Vec<Network>)> {
    let text = std::fs::read_to_string(file)?;
    let mut lines = text.lines();
    let names: Vec<String> = lines.next().ok_or("an empty file")?.split(',').skip(4).map(str::to_owned).collect();
    let mut all: Vec<Network> = Vec::new();
    for line in lines {
        let fields: Vec<&str> = line.split(',').collect();
        let seed: u32 = fields[0].parse()?;
        if !seeds.contains(&seed) || fields[1].parse::<usize>()? != epoch {
            continue;
        }
        if all.last().is_none_or(|network| network.seed != seed) {
            all.push(Network { seed, won: Vec::new(), columns: vec![Vec::new(); names.len()] });
        }
        let network = all.last_mut().expect("just pushed");
        network.won.push(fields[3] == "1");
        for (column, field) in network.columns.iter_mut().zip(&fields[4..]) {
            column.push(field.parse()?);
        }
    }
    if all.is_empty() { Err("no network in this range at this epoch".into()) } else { Ok((names, all)) }
}

/// The chance that a winner scores above a loser, ties counted half; `None` without both.
pub fn area(scores: &[f64], won: &[bool]) -> Option<f64> {
    let (mut sum, mut pairs) = (0.0, 0.0);
    for (winner, _) in won.iter().enumerate().filter(|(_, won)| **won) {
        for (loser, _) in won.iter().enumerate().filter(|(_, won)| !**won) {
            sum += match scores[winner].total_cmp(&scores[loser]) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Equal => 0.5,
                std::cmp::Ordering::Less => 0.0,
            };
            pairs += 1.0;
        }
    }
    (pairs > 0.0).then(|| sum / pairs)
}

/// The share of winners among the `PICKED` highest scores.
fn precision(scores: &[f64], won: &[bool]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]));
    order[..PICKED].iter().filter(|&&place| won[place]).count() as f64 / PICKED as f64
}

/// The median, the 10th and the 90th percentile, the mean and its standard error.
struct Spread {
    middle: f64,
    low: f64,
    high: f64,
    mean: f64,
    error: f64,
}

impl Spread {
    fn of(mut values: Vec<f64>) -> Self {
        values.sort_by(f64::total_cmp);
        let count = values.len() as f64;
        let mean = values.iter().sum::<f64>() / count;
        let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0).max(1.0);
        let at = |share: f64| values[(share * (count - 1.0)).round() as usize];
        Self { middle: at(0.5), low: at(0.1), high: at(0.9), mean, error: (variance / count).sqrt() }
    }
}

impl std::fmt::Display for Spread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { middle, low, high, mean, error } = self;
        write!(f, "{middle:.3} [{low:.3}, {high:.3}] mean {mean:.3} ± {error:.3}")
    }
}

/// How well `score` foretells the winners of each network, and those of the next network, the control
/// that keeps what the number of the frequency tells.
fn report(name: &str, all: &[Network], score: impl Fn(&Network) -> Vec<f64>) {
    report_scores(name, all, &all.iter().map(score).collect::<Vec<_>>());
}

/// `report` for scores in the order of the networks.
fn report_scores(name: &str, all: &[Network], scores: &[Vec<f64>]) {
    let areas = |shift: usize| -> Vec<f64> {
        let winners = (0..all.len()).map(|place| &all[(place + shift) % all.len()].won);
        scores.iter().zip(winners).filter_map(|(scores, won)| area(scores, won)).collect()
    };
    let own = areas(0);
    let above = own.iter().filter(|&&area| area > 0.5).count();
    let picked = Spread::of(scores.iter().zip(all).map(|(scores, network)| precision(scores, &network.won)).collect());
    let control = Spread::of(areas(1));
    println!(
        "{name:28} AUC {} | {above:3}/{} above 0.5 | among {PICKED}: {:.3} ± {:.3} | next seed's winners {:.3} ± {:.3}",
        Spread::of(own),
        all.len(),
        picked.mean,
        picked.error,
        control.mean,
        control.error,
    );
}

/// `judge FILE.csv FIRST-LAST EPOCH`: every column as a score, one network at a time.
fn judge([file, seeds, epoch]: [&String; 3]) -> Result<()> {
    let (names, all) = networks(file, &range(seeds)?, epoch.parse()?)?;
    let winners: Vec<f64> = all.iter().map(|network| network.won.iter().filter(|&&won| won).count() as f64).collect();
    println!(
        "{} networks, winners {}, chance among {PICKED}: {:.3}",
        all.len(),
        Spread::of(winners.clone()),
        winners.iter().sum::<f64>() / winners.len() as f64 / FREQUENCIES as f64
    );
    for (place, name) in names.iter().enumerate() {
        report(name, &all, |network| network.columns[place].clone());
    }
    Ok(())
}

/// The correlation of two values over all networks and frequencies, squared if asked, with its standard
/// error over the networks by leaving one out in turn (the jackknife).
fn shared_variance(first: &[Vec<f64>], second: &[Vec<f64>], squared: bool) -> String {
    let without = |left_out: Option<usize>| {
        let flat = |values: &[Vec<f64>]| -> Vec<f64> {
            let kept = values.iter().enumerate().filter(|&(place, _)| Some(place) != left_out);
            kept.flat_map(|(_, values)| values.iter().copied()).collect()
        };
        let value = correlation(&flat(first), &flat(second));
        if squared { value * value } else { value }
    };
    let count = first.len() as f64;
    let parts: Vec<f64> = (0..first.len()).map(|place| without(Some(place))).collect();
    let mean = parts.iter().sum::<f64>() / count;
    let error = (parts.iter().map(|part| (part - mean).powi(2)).sum::<f64>() * (count - 1.0) / count).sqrt();
    format!("{:.3} ± {error:.3}", without(None))
}

/// `twins WIDTH DEPTH HIDDEN ROOT TWINS FIRST-LAST EPOCH PATTERN`: how well the end of another run foretells
/// the winners. `PATTERN` names the twin of seed `S` with `S` for the seed and `T` for the seed plus 4000,
/// `S-T-T` for the same weights with another split and other batches.
fn judge_twins(shape: Shape, [root, twins, seeds, epoch, pattern]: [&String; 5]) -> Result<()> {
    let epoch: usize = epoch.parse()?;
    let seeds = range(seeds)?;
    let read = |&seed: &u32| -> Result<Network> {
        let name = pattern.replace('S', &seed.to_string()).replace('T', &(seed + 4000).to_string());
        let own = State::load(&checkpoint(Path::new(root), &seed.to_string(), epoch)?)?.params;
        let twin = State::load(&checkpoint(Path::new(twins), &name, epoch)?)?.params;
        let weights: Vec<f64> = twin.iter().copied().map(f64::from).collect();
        let own_strengths = unit_shares(&own, shape);
        let (own, other) = (explain::main_frequencies(&own, shape), explain::main_frequencies(&twin, shape));
        let member = |list: &[usize]| -> Vec<bool> { (1..=FREQUENCIES).map(|k| list.contains(&k)).collect() };
        let binary = member(&other).into_iter().map(|won| f64::from(u8::from(won))).collect();
        let columns = vec![unit_shares(&twin, shape), waves(&weights, shape).shares, binary, own_strengths];
        Ok(Network { seed, won: member(&own), columns })
    };
    let all: Vec<Network> = in_parallel(&seeds, read).into_iter().collect::<Result<_>>()?;
    for (place, name) in ["units' strength", "table_share", "main or not"].into_iter().enumerate() {
        report(&format!("{pattern} {name}"), &all, |network| network.columns[place].clone());
    }
    let shared = |network: &Network| {
        let count = |keep: &dyn Fn(bool, bool) -> bool| {
            network.won.iter().zip(&network.columns[2]).filter(|&(&own, &twin)| keep(own, twin == 1.0)).count() as f64
        };
        // Common winners over the winners of either; by chance about n m / 48 are common.
        [count(&|own, twin| own && twin) / count(&|own, _| own), count(&|_, twin| twin) / FREQUENCIES as f64]
    };
    let [common, chance] = [0, 1].map(|place| Spread::of(all.iter().map(|network| shared(network)[place]).collect()));
    let own: Vec<Vec<f64>> =
        all.iter().map(|network| network.won.iter().map(|&won| f64::from(u8::from(won))).collect()).collect();
    let twin: Vec<Vec<f64>> = all.iter().map(|network| network.columns[2].clone()).collect();
    println!("{pattern} correlation of the winners of the two {}", shared_variance(&own, &twin, false));
    let strengths =
        |place: usize| -> Vec<Vec<f64>> { all.iter().map(|network| network.columns[place].clone()).collect() };
    println!(
        "{pattern} correlation of the units' strengths of the two {}",
        shared_variance(&strengths(3), &strengths(0), false)
    );
    println!("{pattern} share of the winners that the twin has too {common} | by chance {:.3}", chance.mean);
    Ok(())
}

/// The logarithms of the columns `places` of a network (of a column with a value that is not positive, the
/// values themselves), each with mean 0 and variance 1 over the 48 frequencies. A column of 0 and 1 stays.
fn standardized(network: &Network, places: &[usize]) -> Vec<Vec<f64>> {
    let read = |&place: &usize| {
        let column = &network.columns[place];
        let positive = column.iter().all(|&value| value > 0.0);
        if column.iter().all(|value| [0.0, 1.0].contains(value)) {
            return column.clone();
        }
        let values: Vec<f64> = column.iter().map(|&value| if positive { value.ln() } else { value }).collect();
        let count = values.len() as f64;
        let mean = values.iter().sum::<f64>() / count;
        let deviation = (values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / count).sqrt();
        values.into_iter().map(|value| (value - mean) / deviation.max(1e-300)).collect()
    };
    places.iter().map(read).collect()
}

fn combined(network: &Network, places: &[usize], weights: &[f64]) -> Vec<f64> {
    let columns = standardized(network, places);
    (0..network.won.len())
        .map(|k| columns.iter().zip(weights).map(|(column, weight)| weight * column[k]).sum())
        .collect()
}

/// The solution of a small linear system, by elimination with the largest pivot.
fn solve(mut matrix: Vec<Vec<f64>>, mut right: Vec<f64>) -> Vec<f64> {
    let count = right.len();
    for place in 0..count {
        let pivot = (place..count)
            .max_by(|&x, &y| matrix[x][place].abs().total_cmp(&matrix[y][place].abs()))
            .expect("a row is left");
        matrix.swap(place, pivot);
        right.swap(place, pivot);
        for row in 0..count {
            if row != place {
                let factor = matrix[row][place] / matrix[place][place];
                let source = matrix[place].clone();
                add(&mut matrix[row], -factor, &source);
                right[row] -= factor * right[place];
            }
        }
    }
    (0..count).map(|place| right[place] / matrix[place][place]).collect()
}

/// The weights of the standardized columns `places` (and a constant, last) in a logistic regression of
/// winning, by Newton's method, with the penalty `|weights|² / 2` on all but the constant.
fn logistic(all: &[&Network], places: &[usize]) -> Vec<f64> {
    let count = places.len() + 1;
    let mut weights = vec![0.0; count];
    let cells: Vec<(Vec<f64>, f64)> = all
        .iter()
        .flat_map(|network| {
            let columns = standardized(network, places);
            (0..network.won.len()).map(move |k| {
                let values = columns.iter().map(|column| column[k]).chain([1.0]).collect();
                (values, f64::from(u8::from(network.won[k])))
            })
        })
        .collect();
    for _ in 0..12 {
        let penalty = |place: usize| if place + 1 < count { 1.0 } else { 0.0 };
        let mut slope: Vec<f64> = (0..count).map(|place| penalty(place) * weights[place]).collect();
        let mut curvature: Vec<Vec<f64>> =
            (0..count).map(|x| (0..count).map(|y| if x == y { penalty(x) } else { 0.0 }).collect()).collect();
        for (values, won) in &cells {
            let chance = 1.0 / (1.0 + (-dot(values, &weights)).exp());
            add(&mut slope, chance - won, values);
            for (row, &value) in curvature.iter_mut().zip(values) {
                add(row, chance * (1.0 - chance) * value, values);
            }
        }
        let step = solve(curvature, slope);
        add(&mut weights, -1.0, &step);
    }
    weights
}

fn places(names: &[String], wanted: &str) -> Result<Vec<usize>> {
    wanted
        .split(',')
        .map(|name| names.iter().position(|own| own == name).ok_or_else(|| format!("no column {name}").into()))
        .collect()
}

/// `fit FILE.csv FIRST-LAST EPOCH COLUMN,... ...`: for each list of columns the logistic score, its
/// weights on all the networks, and how well it foretells networks that it was not fitted on, by ten folds.
fn fit(file: &str, seeds: &str, epoch: &str, lists: &[String]) -> Result<()> {
    const FOLDS: usize = 10;
    let (names, all) = networks(file, &range(seeds)?, epoch.parse()?)?;
    for list in lists {
        let places = places(&names, list)?;
        let folds: Vec<Vec<f64>> = (0..FOLDS)
            .map(|fold| {
                let others: Vec<&Network> =
                    all.iter().enumerate().filter(|(place, _)| place % FOLDS != fold).map(|(_, own)| own).collect();
                logistic(&others, &places)
            })
            .collect();
        println!("{list}\n  weights {:.3?}", logistic(&all.iter().collect::<Vec<_>>(), &places));
        let first = all[0].seed as usize;
        report("  on networks left out", &all, |network| {
            // The seeds of a file follow one another.
            combined(network, &places, &folds[(network.seed as usize - first) % FOLDS][..places.len()])
        });
    }
    Ok(())
}

/// A score with its weights: the names of its columns, and what each counts once `standardized`.
type Frozen = (&'static str, &'static [(&'static str, f64)]);

/// The scores that were chosen and fitted on seeds 1001–1060 at epoch 0, and frozen before a network of
/// seeds 1101–1200 was read. The first has nothing fitted. The second knows the weights alone, the third,
/// the main one, the gradient of the whole table there. The last two bring in the split: by the gradient on
/// the trained half in place of the whole table, and by the character sums of the trained cells.
const FROZEN: [Frozen; 5] = [
    ("length of the wave", &[("wave_share", 1.0)]),
    ("weights alone", &[("wave_share", 1.037), ("unit_gain", 0.876), ("sign_wave", 1.294), ("self_copy", -0.773)]),
    ("main", &[("wave_share", 1.083), ("unit_gain", 0.889), ("sign_wave", 1.235), ("flow_share_whole", 0.835)]),
    (
        "gradient on the half",
        &[("wave_share", 1.080), ("unit_gain", 0.906), ("sign_wave", 1.218), ("flow_share_half", 0.874)],
    ),
    (
        "main and the split's sums",
        &[
            ("wave_share", 1.120),
            ("unit_gain", 0.850),
            ("sign_wave", 0.595),
            ("flow_share_whole", 0.838),
            ("split_numerator", -0.039),
            ("split_divisor", -0.030),
            ("split_answer", 0.016),
            ("split_total", 0.169),
        ],
    ),
];
/// The constant of the logistic of the main score, fitted with it.
const MAIN_CONSTANT: f64 = -3.134;
/// The place of the main score in `FROZEN`.
const MAIN: usize = 2;

fn frozen_score(names: &[String], network: &Network, frozen: Frozen) -> Vec<f64> {
    let place = |wanted: &str| names.iter().position(|name| name == wanted).expect("a column of `features`");
    let (columns, weights): (Vec<usize>, Vec<f64>) =
        frozen.1.iter().map(|&(name, weight)| (place(name), weight)).unzip();
    combined(network, &columns, &weights)
}

/// `test FILE.csv FIRST-LAST EPOCH,...`: the frozen scores at each epoch; at the first of them also
/// without frequency 48, what the split adds, and how often each rank of the main score wins.
fn test_frozen(file: &str, seeds: &str, epochs: &str) -> Result<()> {
    let epochs: Vec<usize> = epochs.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    for (turn, &epoch) in epochs.iter().enumerate() {
        let (names, mut all) = networks(file, &range(seeds)?, epoch)?;
        println!("epoch {epoch}, {} networks", all.len());
        let scores: Vec<Vec<Vec<f64>>> =
            FROZEN.iter().map(|&frozen| all.iter().map(|own| frozen_score(&names, own, frozen)).collect()).collect();
        for (&(name, _), scores) in FROZEN.iter().zip(&scores) {
            report_scores(name, &all, scores);
        }
        if turn > 0 {
            continue;
        }
        let areas = |place: usize| -> Vec<f64> {
            scores[place].iter().zip(&all).filter_map(|(scores, network)| area(scores, &network.won)).collect()
        };
        for place in MAIN + 1..FROZEN.len() {
            let gain = areas(place).iter().zip(areas(MAIN)).map(|(with, without)| with - without).collect();
            println!("{} less main, network by network: {}", FROZEN[place].0, Spread::of(gain));
        }
        let mut wins = [0.0; FREQUENCIES];
        let mut own_count = Vec::new();
        for (scores, network) in scores[MAIN].iter().zip(&all) {
            let mut order: Vec<usize> = (0..FREQUENCIES).collect();
            order.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]));
            order.iter().enumerate().for_each(|(rank, &k)| wins[rank] += f64::from(u8::from(network.won[k])));
            let count = network.won.iter().filter(|&&won| won).count();
            own_count.push(order[..count].iter().filter(|&&k| network.won[k]).count() as f64 / count as f64);
        }
        let zero_or_one = |won: &bool| f64::from(u8::from(*won));
        let chances: Vec<Vec<f64>> = scores[MAIN]
            .iter()
            .map(|scores| scores.iter().map(|score| 1.0 / (1.0 + (-score - MAIN_CONSTANT).exp())).collect())
            .collect();
        let won: Vec<Vec<f64>> = all.iter().map(|network| network.won.iter().map(zero_or_one).collect()).collect();
        println!(
            "winners foretold by the main score's logistic {:.2} a network, seen {:.2}; it catches {} of the variance of winning",
            chances.iter().flatten().sum::<f64>() / all.len() as f64,
            won.iter().flatten().sum::<f64>() / all.len() as f64,
            shared_variance(&chances, &won, true)
        );
        println!("of as many picks as there are winners, right: {}", Spread::of(own_count));
        let shares: Vec<String> = wins.iter().map(|wins| format!("{:.2}", wins / all.len() as f64)).collect();
        println!(
            "share of networks in which the frequency ranked 1, 2, ... by the main score wins: {}",
            shares.join(" ")
        );
        for network in &mut all {
            network.won.truncate(FREQUENCIES - 1);
        }
        for (&(name, _), scores) in FROZEN.iter().zip(&scores) {
            let cut: Vec<Vec<f64>> = scores.iter().map(|scores| scores[..FREQUENCIES - 1].to_vec()).collect();
            report_scores(&format!("{name}, 48 left out"), &all, &cut);
        }
    }
    Ok(())
}

/// The ranks of `values`, 0 for the least.
fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&x, &y| values[x].total_cmp(&values[y]));
    let mut ranks = vec![0.0; values.len()];
    order.into_iter().enumerate().for_each(|(rank, place)| ranks[place] = rank as f64);
    ranks
}

/// Pearson's correlation; of `ranks`, Spearman's.
pub fn correlation(first: &[f64], second: &[f64]) -> f64 {
    let count = first.len() as f64;
    let means = [first, second].map(|values| values.iter().sum::<f64>() / count);
    let product = |x: &[f64], m: f64, y: &[f64], n: f64| x.iter().zip(y).map(|(x, y)| (x - m) * (y - n)).sum::<f64>();
    let [mean, other] = means;
    product(first, mean, second, other)
        / (product(first, mean, first, mean) * product(second, other, second, other)).sqrt()
}

/// `correlate FILE.csv FIRST-LAST EPOCH LATER COLUMN,OTHER ...`: over the 48 frequencies of each network,
/// the correlations of the column at `EPOCH` with the other column at `LATER`.
fn correlate(file: &str, seeds: &str, [epoch, later]: [&str; 2], pairs: &[String]) -> Result<()> {
    let seeds = range(seeds)?;
    let (names, before) = networks(file, &seeds, epoch.parse()?)?;
    let (_, after) = networks(file, &seeds, later.parse()?)?;
    for pair in pairs {
        let places = places(&names, pair)?;
        let read = |ranked: bool| {
            let both = before.iter().zip(&after).map(|(before, after)| {
                let (first, second) = (&before.columns[places[0]], &after.columns[places[1]]);
                if ranked { correlation(&ranks(first), &ranks(second)) } else { correlation(first, second) }
            });
            Spread::of(both.collect())
        };
        println!("{pair}: epoch {epoch} with {later}: correlation {} | of ranks {}", read(false), read(true));
    }
    Ok(())
}

pub const USAGE: &str = "usage: race-prediction features WIDTH DEPTH HIDDEN OUT.csv ROOT FIRST-LAST EPOCH,... FINAL [--plain] \
| judge FILE.csv FIRST-LAST EPOCH | test FILE.csv FIRST-LAST EPOCH,... | fit FILE.csv FIRST-LAST EPOCH COLUMN,...... \
| correlate FILE.csv FIRST-LAST EPOCH LATER COLUMN,OTHER... \
| twins WIDTH DEPTH HIDDEN ROOT TWINS FIRST-LAST EPOCH PATTERN";

pub fn command(args: &[String], variant: model::Variant) -> Result<()> {
    match args {
        [command, width, depth, hidden, out, root, seeds, epochs, last, plain @ ..] if command == "features" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            write_features(shape, [out, root, seeds, epochs, last], plain.iter().any(|flag| flag == "--plain"))
        }
        [command, file, seeds, epochs] if command == "test" => test_frozen(file, seeds, epochs),
        [command, file, seeds, epoch, later, pairs @ ..] if command == "correlate" => {
            correlate(file, seeds, [epoch, later], pairs)
        }
        [command, file, seeds, epoch, lists @ ..] if command == "fit" => fit(file, seeds, epoch, lists),
        [command, width, depth, hidden, root, twins, seeds, epoch, pattern] if command == "twins" => {
            judge_twins(Shape::parse(width, depth, hidden, variant)?, [root, twins, seeds, epoch, pattern])
        }
        [command, file, seeds, epoch] if command == "judge" => judge([file, seeds, epoch]),
        _ => checks::command(args, variant),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;
    use crate::waves::strengths;

    fn small() -> (Shape, Vec<f32>, Vec<f64>) {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let params = data::initial(11, 12, 1, 16);
        let weights = params.iter().copied().map(f64::from).collect();
        (shape, params, weights)
    }

    #[test]
    fn the_gradient_is_that_of_the_loss() {
        let (shape, _, weights) = small();
        let rows: Vec<Row> = Split::new(11).train[..40].to_vec();
        let gradient = gradient(&weights, shape, &rows);
        // A row of the table, a weight of each number, `Up` and `Down`.
        for place in [0, 13, 500, 97 * 12 - 1, 97 * 12 + 7, shape.down(0) - 1, shape.down(0), weights.len() - 1] {
            let shifted = |step: f64| {
                let mut moved = weights.clone();
                moved[place] += step;
                model::loss(&moved, shape, &rows)
            };
            let slope = (shifted(1e-6) - shifted(-1e-6)) / 2e-6;
            assert!(
                (slope - gradient[place]).abs() < 1e-6 * (1.0 + slope.abs()),
                "{place}: {slope} {}",
                gradient[place]
            );
        }
    }

    #[test]
    fn the_scores_agree_with_the_strengths_of_waves() {
        let (shape, params, weights) = small();
        let scores = scores_of_weights(&weights, shape);
        let column = |name: &str| &scores.iter().find(|(column, _)| column == name).unwrap().1;
        for (place, strength) in strengths(&params, shape).iter().enumerate() {
            let close = |name: &str, value: f64| {
                // The amplitudes of frequency 48 are doubled.
                let doublings = [("drive", 8.0), ("size", 8.0), ("table_share", 1.0)];
                let factor = doublings.iter().find(|(own, _)| *own == name).map_or(2.0, |(_, factor)| *factor);
                let own = column(name)[place] / if place + 1 == FREQUENCIES { factor } else { 1.0 };
                assert!((own - value).abs() < 1e-9 * (1.0 + value.abs()), "{name} {place}: {own} {value}");
            };
            close("drive", strength.drive);
            close("size", strength.size);
            close("table_share", strength.table);
            close("numerator", strength.roles[0]);
            close("divisor", strength.roles[1]);
            close("candidate", strength.roles[2]);
        }
    }

    /// The gains are the lengths of the gradient of the drive by the units' weights.
    #[test]
    fn the_unit_gain_is_the_slope_of_the_drive() {
        let (shape, _, weights) = small();
        let gain = waves(&weights, shape).gains(&weights, shape)[1][4];
        let square: f64 = (shape.up(0)..weights.len())
            .map(|place| {
                let shifted = |step: f64| {
                    let mut moved = weights.clone();
                    moved[place] += step;
                    waves(&moved, shape).drives()[4]
                };
                ((shifted(1e-4) - shifted(-1e-4)) / 2e-4).powi(2)
            })
            .sum();
        assert!((square.sqrt() - gain).abs() < 1e-6 * gain, "{} {gain}", square.sqrt());
    }

    /// The trained drive is the mean over the trained cells of the units' products of waves, times 1/2.
    #[test]
    fn the_trained_drive_counts_the_trained_cells() {
        let (shape, _, weights) = small();
        let rows: Vec<Row> = Split::new(11).train.into_iter().filter(|row| row[0] != 0).collect();
        let frequency = 7;
        let (_, log) = discrete_log();
        let units = &waves(&weights, shape).units[frequency - 1];
        let at = |(real, imaginary): C, number: u32| {
            let angle = TAU * ((frequency * log[number as usize]) % ORDER) as f64 / ORDER as f64;
            real * angle.cos() - imaginary * angle.sin()
        };
        let sum: f64 = rows
            .iter()
            .map(|&[a, b, q]| units.iter().map(|&[u, v, w]| at(u, a) * at(v, b) * at(w, q)).sum::<f64>())
            .sum();
        let scores = scores_of_split(&weights, shape, &rows);
        let trained = scores.iter().find(|(name, _)| name == "trained_drive").unwrap().1[frequency - 1];
        assert!((sum / rows.len() as f64 / 2.0 - trained).abs() < 1e-9, "{sum} {trained}");
    }

    /// The logistic finds the column that decides, leaves the one that does not, and its chances add up to
    /// the number of winners.
    #[test]
    fn the_logistic_finds_the_column_that_decides() {
        let mut random = data::Random(7);
        let all: Vec<Network> = (0..40)
            .map(|seed| {
                let columns: Vec<Vec<f64>> =
                    (0..2).map(|_| random.normals(FREQUENCIES, 1.0).into_iter().map(f64::from).collect()).collect();
                let noise = random.normals(FREQUENCIES, 0.5);
                let won = columns[0].iter().zip(noise).map(|(value, noise)| value + f64::from(noise) > 1.0).collect();
                Network { seed, won, columns }
            })
            .collect();
        let weights = logistic(&all.iter().collect::<Vec<_>>(), &[0, 1]);
        assert!(weights[0] > 2.0 && weights[1].abs() < 0.3, "{weights:?}");
        let (mut foretold, mut seen) = (0.0, 0.0);
        for network in &all {
            let scores = combined(network, &[0, 1], &weights);
            foretold += scores.iter().map(|score| 1.0 / (1.0 + (-score - weights[2]).exp())).sum::<f64>();
            seen += network.won.iter().filter(|&&won| won).count() as f64;
        }
        assert!((foretold - seen).abs() < 1e-6 * seen, "{foretold} {seen}");
    }

    #[test]
    fn the_correlation_of_ranks_sees_order_only() {
        let values = [3.0, 1.0, 4.0, 1.5, 9.0];
        let cubes = values.map(|value: f64| value.powi(3));
        assert!((correlation(&ranks(&values), &ranks(&cubes)) - 1.0).abs() < 1e-12);
        assert!(correlation(&values, &cubes) < 0.99);
        assert!((correlation(&values, &values.map(|value| -2.0 * value)) + 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_area_counts_ordered_pairs() {
        let won = [true, false, true, false];
        assert_eq!(area(&[4.0, 1.0, 3.0, 2.0], &won), Some(1.0));
        assert_eq!(area(&[1.0, 1.0, 1.0, 1.0], &won), Some(0.5));
        assert_eq!(area(&[1.0, 2.0, 3.0, 4.0], &won), Some(0.25));
        assert_eq!(area(&[1.0], &[true]), None);
    }
}
