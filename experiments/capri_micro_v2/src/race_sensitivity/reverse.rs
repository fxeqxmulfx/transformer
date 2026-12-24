//! The training of one block in reverse: how a number read from the weights after many updates of AdamW
//! depends on the first weights.
//!
//! An update takes the weights `w`, the moments `m`, `v` and the gradient `g(w)` of its minibatch to
//! `m' = β₁m + (1 − β₁)g`, `v' = β₂v + (1 − β₂)g²`, `w' = κw − ηm'/(√v'/ρ + ε)`. With `p`, `q`, `r` the slopes of the
//! outcome in `w'`, `m'`, `v'`, the slopes in `w`, `m`, `v` are, `D` the denominator,
//!
//! ```text
//! q̃ = q − ηp/D,   r̃ = r + ηpm'/(2ρ√v' D²),   s = (1 − β₁)q̃ + 2(1 − β₂)g r̃,
//! w: κp + Hs,     m: β₁q̃,                     v: β₂r̃,
//! ```
//!
//! `H` the Hessian of the minibatch's loss. `Pass::curvature` works `Hs` out as the derivative of the backward
//! pass of `host.rs` along `s`, operation by operation. The first update is `−η sign(g)`: its slope is 0 but
//! where `g` is near 0, so what a change of sign does there is missed.

use crate::data::{P, Row};
use crate::engine::AdamW;
use crate::model::Shape;
use crate::race_causes::host::{Host, add, normalized, through_norm, transposed, turned};

/// Columns that a block of the product holds in registers, and its rows.
const BLOCK: usize = 16;
const LINES: usize = 6;

/// `COUNT` rows of `left` times a panel of `right`, added to the block of `out` that starts at column `from`.
#[inline(always)]
fn block<const COUNT: usize>(left: &[f32], panel: &[[f32; BLOCK]], out: &mut [f32], columns: usize, from: usize) {
    let inner = panel.len();
    let rows: [&[f32]; COUNT] = std::array::from_fn(|line| &left[line * inner..][..inner]);
    let mut sums = [[0.0f32; BLOCK]; COUNT];
    for (at, packed) in panel.iter().enumerate() {
        for line in 0..COUNT {
            let factor = rows[line][at];
            for column in 0..BLOCK {
                sums[line][column] = factor.mul_add(packed[column], sums[line][column]);
            }
        }
    }
    let width = BLOCK.min(columns - from);
    for (line, sum) in sums.iter().enumerate() {
        add(&mut out[line * columns + from..][..width], &sum[..width]);
    }
}

/// `out += left · right`, as in `host.rs`, twice as fast: blocks of 6 rows and 16 columns stay in registers.
fn multiply(left: &[f32], right: &[f32], out: &mut [f32], inner: usize, columns: usize) {
    let mut panel = vec![[0.0f32; BLOCK]; inner];
    for from in (0..columns).step_by(BLOCK) {
        let width = BLOCK.min(columns - from);
        for (packed, row) in panel.iter_mut().zip(right.chunks_exact(columns)) {
            packed[width..].fill(0.0);
            packed[..width].copy_from_slice(&row[from..from + width]);
        }
        for (left, out) in left.chunks(LINES * inner).zip(out.chunks_mut(LINES * columns)) {
            if left.len() == LINES * inner {
                block::<LINES>(left, &panel, out, columns, from);
            } else {
                for (left, out) in left.chunks_exact(inner).zip(out.chunks_exact_mut(columns)) {
                    block::<1>(left, &panel, out, columns, from);
                }
            }
        }
    }
}

fn product(left: &[f32], right: &[f32], inner: usize, columns: usize) -> Vec<f32> {
    let mut out = vec![0.0; left.len() / inner * columns];
    multiply(left, right, &mut out, inner, columns);
    out
}

/// The change of `RMSNorm(x)` and of its root along a change of `x`.
fn along_norm(rows: &[f32], scales: &[f32], change: &mut [f32], columns: usize) -> Vec<f32> {
    rows.chunks_exact(columns)
        .zip(scales)
        .zip(change.chunks_exact_mut(columns))
        .map(|((row, &scale), change)| {
            let along = row.iter().zip(&*change).map(|(row, change)| row * change).sum::<f32>() / columns as f32;
            change.iter_mut().zip(row).for_each(|(change, row)| *change = (*change - along * row) / scale);
            along
        })
        .collect()
}

/// A norm in the backward pass: `outer` is the slope in `y = RMSNorm(x)`, `inner = (outer − y⟨y, outer⟩/n)/s` that in `x`.
struct Norm<'a> {
    rows: &'a [f32],
    scales: &'a [f32],
    outer: &'a [f32],
    inner: &'a [f32],
    columns: usize,
}

impl Norm<'_> {
    /// The change of `inner` along changes of `outer` (given in `change` and replaced), `y` and `s`.
    fn along(&self, change: &mut [f32], row_change: &[f32], scale_change: &[f32]) {
        let columns = self.columns;
        for (place, change) in change.chunks_exact_mut(columns).enumerate() {
            let part = |values: &'_ [f32]| -> Vec<f32> { values[place * columns..][..columns].to_vec() };
            let (row, outer, inner, turn) = (part(self.rows), part(self.outer), part(self.inner), part(row_change));
            let dot =
                |left: &[f32], right: &[f32]| left.iter().zip(right).map(|(l, r)| l * r).sum::<f32>() / columns as f32;
            let (along, along_change) = (dot(&row, &outer), dot(&turn, &outer) + dot(&row, change));
            let (scale, stretch) = (self.scales[place], scale_change[place]);
            for column in 0..columns {
                change[column] = (change[column]
                    - along * turn[column]
                    - along_change * row[column]
                    - stretch * inner[column])
                    / scale;
            }
        }
    }
}

/// The forward and the backward pass of a minibatch, kept for the products with its Hessian.
pub struct Pass<'a> {
    shape: Shape,
    batch: &'a [Row],
    up: Vec<f32>,
    down: Vec<f32>,
    up_back: Vec<f32>,
    down_back: Vec<f32>,
    rows: Vec<f32>,
    row_scales: Vec<f32>,
    turned_rows: Vec<f32>,
    rows_back: Vec<f32>,
    turned_back: Vec<f32>,
    /// `f'(h)` and `f''(h)` of every unit on every equation.
    slope: Vec<f32>,
    bend: Vec<f32>,
    active: Vec<f32>,
    active_back: Vec<f32>,
    write: Vec<f32>,
    write_scales: Vec<f32>,
    state: Vec<f32>,
    /// The softmax over the batch's size, and that less the labels.
    chances: Vec<f32>,
    errors: Vec<f32>,
    errors_back: Vec<f32>,
    write_outer: Vec<f32>,
    write_inner: Vec<f32>,
    raised_outer: Vec<f32>,
    by_numerator: Vec<f32>,
    by_divisor: Vec<f32>,
    row_outer: Vec<f32>,
    row_inner: Vec<f32>,
    pub gradient: Vec<f32>,
}

fn gather(numerator: &[f32], divisor: &[f32], batch: &[Row], columns: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(batch.len() * columns);
    for &[a, b, _] in batch {
        let (a, b) = (&numerator[a as usize * columns..][..columns], &divisor[b as usize * columns..][..columns]);
        out.extend(a.iter().zip(b).map(|(a, b)| a + b));
    }
    out
}

/// `f`, `f'` and `f''` of `f(h) = c tanh(h/c) σ(h)`.
fn activation(bound: Option<f64>, value: f32) -> [f32; 3] {
    let gate = 1.0 / (1.0 + (-value).exp());
    let [odd, odd_slope, odd_bend] = bound.map_or([value, 1.0, 0.0], |bound| {
        let bound = bound as f32;
        let tanh = (value / bound).tanh();
        [bound * tanh, 1.0 - tanh * tanh, -2.0 * tanh * (1.0 - tanh * tanh) / bound]
    });
    let gate_slope = gate * (1.0 - gate);
    let gate_bend = gate_slope * (1.0 - 2.0 * gate);
    [odd * gate, odd_slope * gate + odd * gate_slope, odd_bend * gate + 2.0 * odd_slope * gate_slope + odd * gate_bend]
}

impl<'a> Pass<'a> {
    pub fn new(weights: &[f32], shape: Shape, batch: &'a [Row]) -> Self {
        let Shape { width, hidden, bound, .. } = shape;
        let count = batch.len();
        let (up, down) = (weights[shape.up(0)..shape.down(0)].to_vec(), weights[shape.down(0)..].to_vec());
        let (up_back, down_back) = (transposed(&up, hidden), transposed(&down, width));
        let (rows, row_scales) = normalized(&weights[..shape.up(0)], width);
        let turned_rows = turned(&rows);
        let (rows_back, turned_back) = (transposed(&rows, width), transposed(&turned_rows, width));
        let raised = gather(&product(&rows, &up, width, hidden), &product(&turned_rows, &up, width, hidden), batch, hidden);
        let parts: Vec<[f32; 3]> = raised.iter().map(|&value| activation(bound, value)).collect();
        let [active, slope, bend] = [0, 1, 2].map(|part| parts.iter().map(|all| all[part]).collect::<Vec<f32>>());
        let (write, write_scales) = normalized(&product(&active, &down, hidden, width), width);
        let gain = shape.gain() as f32;
        let mut state = gather(&rows, &turned_rows, batch, width);
        state.iter_mut().zip(&write).for_each(|(state, write)| *state += gain * write);
        let mut chances = product(&state, &rows_back, width, P);
        for row in chances.chunks_exact_mut(P) {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            row.iter_mut().for_each(|value| *value = (*value - top).exp());
            let scale = 1.0 / (row.iter().sum::<f32>() * count as f32);
            row.iter_mut().for_each(|value| *value *= scale);
        }
        let mut errors = chances.clone();
        for (row, &[_, _, label]) in errors.chunks_exact_mut(P).zip(batch) {
            row[label as usize] -= 1.0 / count as f32;
        }
        let errors_back = transposed(&errors, P);
        let state_slopes = product(&errors, &rows, P, width);
        let mut row_outer = product(&errors_back, &state, count, width);
        let write_outer: Vec<f32> = state_slopes.iter().map(|slope| gain * slope).collect();
        let mut write_inner = write_outer.clone();
        for ((inner, write), &scale) in
            write_inner.chunks_exact_mut(width).zip(write.chunks_exact(width)).zip(&write_scales)
        {
            through_norm(write, scale, inner);
        }
        let active_back = transposed(&active, hidden);
        let down_slopes = product(&active_back, &write_inner, count, width);
        let raised_outer = product(&write_inner, &down_back, width, hidden);
        let raised_slopes: Vec<f32> = raised_outer.iter().zip(&slope).map(|(outer, slope)| outer * slope).collect();
        let (by_numerator, by_divisor) = scatter(&raised_slopes, batch, hidden);
        let (by_row, by_turned) = scatter(&state_slopes, batch, width);
        add(&mut row_outer, &by_row);
        multiply(&by_numerator, &up_back, &mut row_outer, hidden, width);
        let mut turned_slopes = by_turned;
        multiply(&by_divisor, &up_back, &mut turned_slopes, hidden, width);
        let mut up_slopes = product(&rows_back, &by_numerator, P, hidden);
        multiply(&turned_back, &by_divisor, &mut up_slopes, P, hidden);
        row_outer.iter_mut().zip(turned(&turned_slopes)).for_each(|(slope, turned)| *slope -= turned);
        let mut row_inner = row_outer.clone();
        for ((inner, row), &scale) in row_inner.chunks_exact_mut(width).zip(rows.chunks_exact(width)).zip(&row_scales) {
            through_norm(row, scale, inner);
        }
        let gradient = [&row_inner[..], &up_slopes, &down_slopes].concat();
        Self {
            shape,
            batch,
            up,
            down,
            up_back,
            down_back,
            rows,
            row_scales,
            turned_rows,
            rows_back,
            turned_back,
            slope,
            bend,
            active,
            active_back,
            write,
            write_scales,
            state,
            chances,
            errors,
            errors_back,
            write_outer,
            write_inner,
            raised_outer,
            by_numerator,
            by_divisor,
            row_outer,
            row_inner,
            gradient,
        }
    }

    /// The Hessian of the minibatch's mean cross-entropy times `direction`.
    pub fn curvature(&self, direction: &[f32]) -> Vec<f32> {
        let Shape { width, hidden, .. } = self.shape;
        let (batch, count, gain) = (self.batch, self.batch.len(), self.shape.gain() as f32);
        let (table, matrices) = direction.split_at(self.shape.up(0));
        let (up, down) = matrices.split_at(width * hidden);
        // Forward.
        let mut rows = table.to_vec();
        let row_scales = along_norm(&self.rows, &self.row_scales, &mut rows, width);
        let turned_rows = turned(&rows);
        let mut numerators = product(&rows, &self.up, width, hidden);
        multiply(&self.rows, up, &mut numerators, width, hidden);
        let mut divisors = product(&turned_rows, &self.up, width, hidden);
        multiply(&self.turned_rows, up, &mut divisors, width, hidden);
        let raised = gather(&numerators, &divisors, batch, hidden);
        let active: Vec<f32> = raised.iter().zip(&self.slope).map(|(raised, slope)| raised * slope).collect();
        let mut write = product(&active, &self.down, hidden, width);
        multiply(&self.active, down, &mut write, hidden, width);
        let write_scales = along_norm(&self.write, &self.write_scales, &mut write, width);
        let mut state = gather(&rows, &turned_rows, batch, width);
        state.iter_mut().zip(&write).for_each(|(state, write)| *state += gain * write);
        let mut errors = product(&state, &self.rows_back, width, P);
        multiply(&self.state, &transposed(&rows, width), &mut errors, width, P);
        for (row, chances) in errors.chunks_exact_mut(P).zip(self.chances.chunks_exact(P)) {
            let mean = row.iter().zip(chances).map(|(value, chance)| value * chance).sum::<f32>() * count as f32;
            row.iter_mut().zip(chances).for_each(|(value, chance)| *value = chance * (*value - mean));
        }
        // Backward.
        let mut state_slopes = product(&errors, &self.rows, P, width);
        multiply(&self.errors, &rows, &mut state_slopes, P, width);
        let mut row_slopes = product(&transposed(&errors, P), &self.state, count, width);
        multiply(&self.errors_back, &state, &mut row_slopes, count, width);
        let mut write_slopes: Vec<f32> = state_slopes.iter().map(|slope| gain * slope).collect();
        Norm {
            rows: &self.write,
            scales: &self.write_scales,
            outer: &self.write_outer,
            inner: &self.write_inner,
            columns: width,
        }
        .along(&mut write_slopes, &write, &write_scales);
        let mut down_slopes = product(&transposed(&active, hidden), &self.write_inner, count, width);
        multiply(&self.active_back, &write_slopes, &mut down_slopes, count, width);
        let mut raised_slopes = product(&write_slopes, &self.down_back, width, hidden);
        multiply(&self.write_inner, &transposed(down, width), &mut raised_slopes, width, hidden);
        for (place, slope) in raised_slopes.iter_mut().enumerate() {
            *slope = *slope * self.slope[place] + self.raised_outer[place] * self.bend[place] * raised[place];
        }
        let (by_numerator, by_divisor) = scatter(&raised_slopes, batch, hidden);
        let (by_row, mut turned_slopes) = scatter(&state_slopes, batch, width);
        add(&mut row_slopes, &by_row);
        let up_change = transposed(up, hidden);
        multiply(&by_numerator, &self.up_back, &mut row_slopes, hidden, width);
        multiply(&self.by_numerator, &up_change, &mut row_slopes, hidden, width);
        multiply(&by_divisor, &self.up_back, &mut turned_slopes, hidden, width);
        multiply(&self.by_divisor, &up_change, &mut turned_slopes, hidden, width);
        let mut up_slopes = product(&transposed(&rows, width), &self.by_numerator, P, hidden);
        multiply(&self.rows_back, &by_numerator, &mut up_slopes, P, hidden);
        multiply(&transposed(&turned_rows, width), &self.by_divisor, &mut up_slopes, P, hidden);
        multiply(&self.turned_back, &by_divisor, &mut up_slopes, P, hidden);
        row_slopes.iter_mut().zip(turned(&turned_slopes)).for_each(|(slope, turned)| *slope -= turned);
        Norm {
            rows: &self.rows,
            scales: &self.row_scales,
            outer: &self.row_outer,
            inner: &self.row_inner,
            columns: width,
        }
        .along(&mut row_slopes, &rows, &row_scales);
        [row_slopes, up_slopes, down_slopes].concat()
    }
}

/// The sums of the rows of `values`, one for each equation, by numerator and by divisor.
fn scatter(values: &[f32], batch: &[Row], columns: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut by_numerator, mut by_divisor) = (vec![0.0; P * columns], vec![0.0; P * columns]);
    for (&[a, b, _], values) in batch.iter().zip(values.chunks_exact(columns)) {
        add(&mut by_numerator[a as usize * columns..][..columns], values);
        add(&mut by_divisor[b as usize * columns..][..columns], values);
    }
    (by_numerator, by_divisor)
}

/// One update as it was run: the weights before it, the moments after it.
struct Update {
    weights: Vec<f32>,
    moments: Vec<f32>,
    variances: Vec<f32>,
}

/// A run of AdamW from given weights, all of it.
pub struct Trajectory {
    shape: Shape,
    adamw: AdamW,
    batches: Vec<Vec<Row>>,
    updates: Vec<Update>,
    pub last: Vec<f32>,
}

impl Trajectory {
    pub fn run(shape: Shape, first: &[f32], batches: Vec<Vec<Row>>, adamw: AdamW) -> Self {
        let mut host = Host::new(shape, first.to_vec());
        let updates = batches
            .iter()
            .map(|batch| {
                let weights = host.state().params.clone();
                let gradient = Pass::new(&weights, shape, batch).gradient;
                host.follow(&gradient, adamw);
                let state = host.state();
                Update { weights, moments: state.moments.clone(), variances: state.variances.clone() }
            })
            .collect();
        Self { shape, adamw, batches, updates, last: host.state().params.clone() }
    }

    /// The weights after each of `reads` updates, the greatest of them the last, without the rest of the run.
    pub fn passed(shape: Shape, first: &[f32], batches: &[Vec<Row>], adamw: AdamW, reads: &[usize]) -> Vec<Vec<f32>> {
        let mut host = Host::new(shape, first.to_vec());
        let mut found = Vec::new();
        for (place, batch) in batches.iter().enumerate() {
            let gradient = Pass::new(&host.state().params, shape, batch).gradient;
            host.follow(&gradient, adamw);
            if reads.contains(&(place + 1)) {
                found.push(host.state().params.clone());
            }
        }
        found
    }

    /// The slopes in the first weights of numbers whose slopes in the last ones are `slopes`.
    pub fn back(&self, mut slopes: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let AdamW { rate, decay, beta1, beta2, epsilon } = self.adamw;
        let count = self.last.len();
        let mut memories = vec![(vec![0.0f32; count], vec![0.0f32; count]); slopes.len()];
        let (first, second) = (beta1 as f32, beta2 as f32);
        let kept = (1.0 - rate * decay) as f32;
        for (place, update) in self.updates.iter().enumerate().rev() {
            let step = place as i32 + 1;
            let eta = (rate / (1.0 - beta1.powi(step))) as f32;
            let root = (1.0 - beta2.powi(step)).sqrt() as f32;
            let pass = Pass::new(&update.weights, self.shape, &self.batches[place]);
            for (slope, (moment, variance)) in slopes.iter_mut().zip(&mut memories) {
                let mut push = vec![0.0f32; count];
                for index in 0..count {
                    let deviation = update.variances[index].sqrt();
                    let denominator = deviation / root + epsilon as f32;
                    let pull = eta * slope[index] / denominator;
                    let by_moment = moment[index] - pull;
                    let by_variance = variance[index]
                        + if deviation > 0.0 {
                            pull * update.moments[index] / denominator / (2.0 * root * deviation)
                        } else {
                            0.0
                        };
                    push[index] =
                        (1.0 - first) * by_moment + 2.0 * (1.0 - second) * pass.gradient[index] * by_variance;
                    moment[index] = first * by_moment;
                    variance[index] = second * by_variance;
                }
                let bent = pass.curvature(&push);
                slope.iter_mut().zip(bent).for_each(|(slope, bent)| *slope = kept * *slope + bent);
            }
        }
        slopes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    const PLAIN: AdamW = AdamW { rate: 1e-3, decay: 1e-2, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };

    fn waving(count: usize, seed: usize) -> Vec<f32> {
        (0..count).map(|place| ((place * 17 + seed * 5) % 23) as f32 / 11.0 - 1.0).collect()
    }

    /// The backward pass is that of `host.rs`, and `H d` the central difference of the gradient along `d`.
    #[test]
    fn the_curvature_is_the_difference_of_gradients() {
        for bound in [None, Some(6.0), Some(0.7)] {
            let shape = Shape { bound, ..Shape::new(16, 1, 24) };
            let weights = data::initial(11, 16, 1, 24);
            let batch = &data::Split::new(11).train[..64];
            let pass = Pass::new(&weights, shape, batch);
            for (own, host) in pass.gradient.iter().zip(Host::new(shape, weights.clone()).gradient(batch)) {
                assert!((own - host).abs() < 1e-5 * host.abs().max(0.1), "{own} {host}");
            }
            let direction = waving(weights.len(), 3);
            let moved = |step: f32| -> Vec<f32> {
                let weights: Vec<f32> = weights.iter().zip(&direction).map(|(w, d)| w + step * d).collect();
                Pass::new(&weights, shape, batch).gradient
            };
            let (plus, minus, bent) = (moved(1e-3), moved(-1e-3), pass.curvature(&direction));
            let differences: Vec<f32> = plus.iter().zip(&minus).map(|(plus, minus)| (plus - minus) / 2e-3).collect();
            let size = |values: &[f32]| values.iter().map(|value| value * value).sum::<f32>().sqrt();
            for part in [0..shape.up(0), shape.up(0)..shape.down(0), shape.down(0)..shape.parameters()] {
                let gap: Vec<f32> =
                    part.clone().map(|place| differences[place] - bent[place]).collect();
                let relative = size(&gap) / size(&bent[part]);
                assert!(relative < 2e-3, "{relative}");
            }
        }
    }

    /// The slope of a linear reading of the last weights is its difference over the first ones, once the first updates,
    /// which are signs, are past: the run starts with moments that are not 0.
    #[test]
    fn the_run_backwards_is_its_difference() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(16, 1, 24) };
        let first = data::initial(17, 16, 1, 24);
        let split = data::Split::new(17);
        let mut sampler = data::Sampler::new(17, split.train.len());
        let batches: Vec<Vec<Row>> =
            (0..12).map(|_| sampler.next().iter().map(|&place| split.train[place]).collect()).collect();
        // A large epsilon, so that no weight's step is a sign.
        let adamw = AdamW { epsilon: 1e-2, rate: 1e-2, ..PLAIN };
        let (reading, direction) = (waving(first.len(), 1), waving(first.len(), 4));
        let run = |step: f32| -> f64 {
            let start: Vec<f32> = first.iter().zip(&direction).map(|(w, d)| w + step * d).collect();
            let last = Trajectory::run(shape, &start, batches.clone(), adamw).last;
            last.iter().zip(&reading).map(|(w, r)| f64::from(w * r)).sum()
        };
        let slope = &Trajectory::run(shape, &first, batches.clone(), adamw).back(vec![reading.clone()])[0];
        let analytic: f64 = slope.iter().zip(&direction).map(|(s, d)| f64::from(s * d)).sum();
        let numerical = (run(1e-3) - run(-1e-3)) / 2e-3;
        assert!((analytic - numerical).abs() < 1e-2 * numerical.abs(), "{analytic} {numerical}");
    }
}
