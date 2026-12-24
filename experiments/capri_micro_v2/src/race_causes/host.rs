//! One block of mask 643 trained on the processor, in FP32, for when the graphics card is taken: the
//! network, the loss and AdamW of `engine.rs`, without its bits, since the sums are taken in another order.
//!
//! A unit reads `u(a) + v(b)`, so `Up` is applied to the 97 rows and not to the batch.

use crate::data::{P, Row};
use crate::engine::{AdamW, State};
use crate::model::{RMS_EPS, Shape};

/// `first · second + third`, in one rounding where the processor built for has that instruction. Elsewhere `mul_add` is a call
/// of a library, some ten times slower, so the product is rounded too.
fn fused(first: f32, second: f32, third: f32) -> f32 {
    if cfg!(target_feature = "fma") { first.mul_add(second, third) } else { first * second + third }
}

/// `out += left · right`, `left` of `rows × inner`, `right` of `inner × columns`.
fn multiply(left: &[f32], right: &[f32], out: &mut [f32], inner: usize, columns: usize) {
    for (factors, out) in left.chunks_exact(inner).zip(out.chunks_exact_mut(columns)) {
        for (factors, block) in factors.chunks(4).zip(right.chunks(4 * columns)) {
            if let [first, second, third, fourth] = *factors {
                let (one, rest) = block.split_at(columns);
                let (two, rest) = rest.split_at(columns);
                let (three, four) = rest.split_at(columns);
                for ((((out, one), two), three), four) in out.iter_mut().zip(one).zip(two).zip(three).zip(four) {
                    *out = fused(first, *one, fused(second, *two, fused(third, *three, fused(fourth, *four, *out))));
                }
            } else {
                for (factor, row) in factors.iter().zip(block.chunks_exact(columns)) {
                    out.iter_mut().zip(row).for_each(|(out, value)| *out += factor * value);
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

pub(crate) fn transposed(matrix: &[f32], columns: usize) -> Vec<f32> {
    let rows = matrix.len() / columns;
    let mut out = vec![0.0; matrix.len()];
    for (place, row) in matrix.chunks_exact(columns).enumerate() {
        row.iter().enumerate().for_each(|(column, &value)| out[column * rows + place] = value);
    }
    out
}

/// Each row over its root mean square, and those roots.
pub(crate) fn normalized(matrix: &[f32], columns: usize) -> (Vec<f32>, Vec<f32>) {
    let root =
        |row: &[f32]| (row.iter().map(|value| value * value).sum::<f32>() / columns as f32 + RMS_EPS as f32).sqrt();
    let scales: Vec<f32> = matrix.chunks_exact(columns).map(root).collect();
    let rows =
        matrix.chunks_exact(columns).zip(&scales).flat_map(|(row, scale)| row.iter().map(move |value| value / scale));
    (rows.collect(), scales)
}

/// The gradient in `x` from the gradient `slope` in `RMSNorm(x)`, `row = RMSNorm(x)` and `scale` its root.
pub(crate) fn through_norm(row: &[f32], scale: f32, slope: &mut [f32]) {
    let along = row.iter().zip(&*slope).map(|(row, slope)| row * slope).sum::<f32>() / row.len() as f32;
    slope.iter_mut().zip(row).for_each(|(slope, row)| *slope = (*slope - along * row) / scale);
}

/// `J r` for every row, `(u, v) ↦ (−v, u)` on each pair of channels.
pub(crate) fn turned(rows: &[f32]) -> Vec<f32> {
    rows.chunks_exact(2).flat_map(|pair| [-pair[1], pair[0]]).collect()
}

pub(crate) fn add(sum: &mut [f32], row: &[f32]) {
    sum.iter_mut().zip(row).for_each(|(sum, value)| *sum += value);
}

/// `eˣ` to about a rounding of FP32 (the polynomial of Cephes), without a branch, so that loops over it are vectorized.
fn exponential(value: f32) -> f32 {
    let value = value.clamp(-87.0, 88.0);
    let whole = (value * std::f32::consts::LOG2_E + 0.5).floor();
    let rest = fused(whole, 2.121_944_4e-4, fused(whole, -0.693_359_4, value));
    let series = [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_66, 0.5]
        .iter()
        .fold(1.987_569_1e-4_f32, |series, &term| fused(series, rest, term));
    let part = fused(series * rest, rest, rest + 1.0);
    part * f32::from_bits(((whole as i32 + 127) << 23) as u32)
}

/// The activation with the share `even` of its even half, and its slope.
fn activation(value: f32, bound: Option<f32>, even: f32) -> (f32, f32) {
    let gate = 1.0 / (1.0 + exponential(-value));
    let (odd, odd_slope) = match bound {
        None => (value, 1.0),
        Some(bound) => {
            let tanh = 1.0 - 2.0 / (1.0 + exponential(2.0 * value / bound));
            (bound * tanh, 1.0 - tanh * tanh)
        }
    };
    if even == 1.0 {
        (odd * gate, gate * (odd_slope + odd * (1.0 - gate)))
    } else {
        let kept = 0.5 + even * (gate - 0.5);
        (odd * kept, kept * odd_slope + even * gate * (1.0 - gate) * odd)
    }
}

/// What an experiment changes in the training: the share of the activation's even half that is kept, and whether AdamW takes one variance
/// for each matrix, the mean over its weights, in place of one for each weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub even: f32,
    pub one_variance: bool,
}

/// The training as it is.
pub const PLAIN: Rule = Rule { even: 1.0, one_variance: false };

/// The weights and moments of one network of one block.
pub struct Host {
    shape: Shape,
    state: State,
    rule: Rule,
}

/// What the forward pass of a batch leaves for the backward one.
struct Forward {
    rows: Vec<f32>,
    row_scales: Vec<f32>,
    active: Vec<f32>,
    /// The slopes of the activation.
    slopes: Vec<f32>,
    write: Vec<f32>,
    write_scales: Vec<f32>,
    state: Vec<f32>,
    logits: Vec<f32>,
}

impl Host {
    pub fn new(shape: Shape, params: Vec<f32>) -> Self {
        assert!(shape.depth == 1 && !shape.input_norm && params.len() == shape.parameters());
        let zeros = vec![0.0; params.len()];
        Self {
            shape,
            state: State { params, moments: zeros.clone(), variances: zeros, maxima: Vec::new(), step: 0 },
            rule: PLAIN,
        }
    }

    pub fn with_rule(self, rule: Rule) -> Self {
        Self { rule, ..self }
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    fn parts(&self) -> [&[f32]; 3] {
        let (params, shape) = (&self.state.params, self.shape);
        [&params[..shape.up(0)], &params[shape.up(0)..shape.down(0)], &params[shape.down(0)..]]
    }

    fn forward(&self, batch: &[Row]) -> Forward {
        let Shape { width, hidden, bound, .. } = self.shape;
        let [table, up, down] = self.parts();
        let (rows, row_scales) = normalized(table, width);
        let turned_rows = turned(&rows);
        let (numerators, divisors) = (product(&rows, up, width, hidden), product(&turned_rows, up, width, hidden));
        let pair = |numerator: &[f32], divisor: &[f32], columns: usize| -> Vec<f32> {
            let of =
                |matrix: &'_ [f32], place: u32| -> Vec<f32> { matrix[place as usize * columns..][..columns].to_vec() };
            batch
                .iter()
                .flat_map(|&[a, b, _]| of(numerator, a).into_iter().zip(of(divisor, b)).map(|(a, b)| a + b))
                .collect()
        };
        let raised = pair(&numerators, &divisors, hidden);
        let (mut active, mut slopes) = (vec![0.0; raised.len()], vec![0.0; raised.len()]);
        let activate = |bound: Option<f32>, even: f32, active: &mut [f32], slopes: &mut [f32]| {
            for ((active, slope), &value) in active.iter_mut().zip(slopes).zip(&raised) {
                (*active, *slope) = activation(value, bound, even);
            }
        };
        // Constants, so that each of the usual loops is compiled without a branch.
        match (bound.map(|bound| bound as f32), self.rule.even == 1.0) {
            (None, true) => activate(None, 1.0, &mut active, &mut slopes),
            (Some(bound), true) => activate(Some(bound), 1.0, &mut active, &mut slopes),
            (bound, false) => activate(bound, self.rule.even, &mut active, &mut slopes),
        }
        let (write, write_scales) = normalized(&product(&active, down, hidden, width), width);
        let mut state = pair(&rows, &turned_rows, width);
        let gain = self.shape.gain() as f32;
        state.iter_mut().zip(&write).for_each(|(state, write)| *state += gain * write);
        let logits = product(&state, &transposed(&rows, width), width, P);
        Forward { rows, row_scales, active, slopes, write, write_scales, state, logits }
    }

    /// The gradient of the mean cross-entropy of `batch`.
    pub fn gradient(&self, batch: &[Row]) -> Vec<f32> {
        let Shape { width, hidden, .. } = self.shape;
        let [_, up, down] = self.parts();
        let pass = self.forward(batch);
        let mut errors = pass.logits;
        for (row, &[_, _, label]) in errors.chunks_exact_mut(P).zip(batch) {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            row.iter_mut().for_each(|value| *value = exponential(*value - top));
            let scale = 1.0 / (row.iter().sum::<f32>() * batch.len() as f32);
            row.iter_mut().for_each(|value| *value *= scale);
            row[label as usize] -= 1.0 / batch.len() as f32;
        }
        let state_slopes = product(&errors, &pass.rows, P, width);
        let mut row_slopes = product(&transposed(&errors, P), &pass.state, batch.len(), width);
        let gain = self.shape.gain() as f32;
        let mut write_slopes: Vec<f32> = state_slopes.iter().map(|slope| gain * slope).collect();
        for ((slope, write), &scale) in
            write_slopes.chunks_exact_mut(width).zip(pass.write.chunks_exact(width)).zip(&pass.write_scales)
        {
            through_norm(write, scale, slope);
        }
        let down_slopes = product(&transposed(&pass.active, hidden), &write_slopes, batch.len(), width);
        let mut raised_slopes = product(&write_slopes, &transposed(down, width), width, hidden);
        raised_slopes.iter_mut().zip(&pass.slopes).for_each(|(slope, own)| *slope *= own);
        // By number: what reaches `Up` and the rows through the numerator and through the divisor.
        let (mut by_numerator, mut by_divisor) = (vec![0.0; P * hidden], vec![0.0; P * hidden]);
        let mut turned_slopes = vec![0.0; P * width];
        for ((&[a, b, _], raised), state) in
            batch.iter().zip(raised_slopes.chunks_exact(hidden)).zip(state_slopes.chunks_exact(width))
        {
            let (a, b) = (a as usize, b as usize);
            add(&mut by_numerator[a * hidden..][..hidden], raised);
            add(&mut by_divisor[b * hidden..][..hidden], raised);
            add(&mut row_slopes[a * width..][..width], state);
            add(&mut turned_slopes[b * width..][..width], state);
        }
        let back = transposed(up, hidden);
        multiply(&by_numerator, &back, &mut row_slopes, hidden, width);
        multiply(&by_divisor, &back, &mut turned_slopes, hidden, width);
        let mut up_slopes = product(&transposed(&pass.rows, width), &by_numerator, P, hidden);
        multiply(&transposed(&turned(&pass.rows), width), &by_divisor, &mut up_slopes, P, hidden);
        // `⟨s, J r⟩ = ⟨Jᵀ s, r⟩`, and `Jᵀ = −J`.
        row_slopes.iter_mut().zip(turned(&turned_slopes)).for_each(|(slope, turned)| *slope -= turned);
        for ((slope, row), &scale) in
            row_slopes.chunks_exact_mut(width).zip(pass.rows.chunks_exact(width)).zip(&pass.row_scales)
        {
            through_norm(row, scale, slope);
        }
        [row_slopes, up_slopes, down_slopes].concat()
    }

    /// One update of AdamW on `batch`.
    pub fn update(&mut self, batch: &[Row], adamw: AdamW) {
        self.follow(&self.gradient(batch), adamw);
    }

    /// One update of AdamW with this gradient.
    pub fn follow(&mut self, gradient: &[f32], adamw: AdamW) {
        let mut squares: Vec<f32> = gradient.iter().map(|slope| slope * slope).collect();
        if self.rule.one_variance {
            let (up, down) = (self.shape.up(0), self.shape.down(0));
            for part in [0..up, up..down, down..gradient.len()] {
                let mean = squares[part.clone()].iter().sum::<f32>() / part.len() as f32;
                squares[part].fill(mean);
            }
        }
        let State { params, moments, variances, step, .. } = &mut self.state;
        *step += 1;
        let (first, second) = (adamw.beta1 as f32, adamw.beta2 as f32);
        let rate = (adamw.rate / (1.0 - adamw.beta1.powi(*step as i32))) as f32;
        let root = (1.0 - adamw.beta2.powi(*step as i32)).sqrt() as f32;
        let (kept, epsilon) = ((1.0 - adamw.rate * adamw.decay) as f32, adamw.epsilon as f32);
        let slopes = gradient.iter().zip(squares);
        for (((weight, moment), variance), (slope, square)) in params.iter_mut().zip(moments).zip(variances).zip(slopes)
        {
            *moment = first * *moment + (1.0 - first) * slope;
            *variance = second * *variance + (1.0 - second) * square;
            *weight = *weight * kept - rate * *moment / (variance.sqrt() / root + epsilon);
        }
    }

    /// How many of `cells` are answered, and their mean cross-entropy.
    pub fn score(&self, cells: &[Row]) -> (usize, f64) {
        let (mut hits, mut loss) = (0, 0.0);
        for batch in cells.chunks(512) {
            for (row, &[_, _, label]) in self.forward(batch).logits.chunks_exact(P).zip(batch) {
                let own = row[label as usize];
                hits +=
                    usize::from(row.iter().enumerate().all(|(place, &value)| place == label as usize || value < own));
                loss += row.iter().map(|&value| f64::from(value - own).exp()).sum::<f64>().ln();
            }
        }
        (hits, loss / cells.len() as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;
    use crate::model;

    /// The logits and, by central differences in every part, the gradient are those of the binary64 model.
    #[test]
    fn the_host_matches_the_binary64_reference() {
        for bound in [None, Some(6.0), Some(0.5)] {
            let shape = Shape { bound, ..Shape::new(16, 1, 24) };
            let host = Host::new(shape, data::initial(11, 16, 1, 24));
            let batch = [[7, 7, 1], [0, 9, 0], [6, 3, 2], [96, 95, 50], [5, 1, 5]];
            let weights: Vec<f64> = host.state.params.iter().map(|&value| f64::from(value)).collect();
            let expected = batch.iter().flat_map(|&[a, b, _]| model::logits(&weights, shape, a, b));
            for (actual, expected) in host.forward(&batch).logits.iter().zip(expected) {
                assert!((f64::from(*actual) - expected).abs() < 1e-4 * expected.abs().max(1.0), "{actual} {expected}");
            }
            let gradient = host.gradient(&batch);
            for part in [0..shape.up(0), shape.up(0)..shape.down(0), shape.down(0)..shape.parameters()] {
                let (mut plus, mut minus, mut analytic) = (weights.clone(), weights.clone(), 0.0);
                for place in part {
                    let direction = (((place * 17 + 5) % 23) as f64 - 11.0) / 11.0;
                    plus[place] += 1e-6 * direction;
                    minus[place] -= 1e-6 * direction;
                    analytic += f64::from(gradient[place]) * direction;
                }
                let numerical = (model::loss(&plus, shape, &batch) - model::loss(&minus, shape, &batch)) / 2e-6;
                assert!((analytic - numerical).abs() < 1e-3 * numerical.abs().max(1.0), "{analytic} {numerical}");
            }
        }
    }

    #[test]
    fn the_exponential_is_right_to_a_rounding() {
        for place in -8000..8000 {
            let value = place as f32 * 0.01;
            let (own, exact) = (f64::from(exponential(value)), f64::from(value).exp());
            assert!((own / exact - 1.0).abs() < 3e-7, "{value}: {own} {exact}");
        }
    }

    /// The gradient with half of the even half kept, by central differences of the loss; and a network whose rows change their sign is the
    /// network with the even half reversed.
    #[test]
    fn the_even_half_can_be_taken_out_or_reversed() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(16, 1, 24) };
        let start = data::initial(12, 16, 1, 24);
        let batch = &data::Split::new(12).train[..64];
        let half = Rule { even: 0.5, one_variance: false };
        let gradient = Host::new(shape, start.clone()).with_rule(half).gradient(batch);
        let loss = |sign: f32| {
            let moved = start.iter().zip(&gradient).map(|(weight, slope)| weight + sign * 1e-3 * slope).collect();
            Host::new(shape, moved).with_rule(half).score(batch).1
        };
        let expected = gradient.iter().map(|slope| f64::from(*slope).powi(2)).sum::<f64>();
        let numerical = (loss(1.0) - loss(-1.0)) / 2e-3;
        assert!((numerical / expected - 1.0).abs() < 0.02, "{numerical} {expected}");
        let mirrored = start
            .iter()
            .enumerate()
            .map(|(place, &weight)| if place < shape.up(0) { -weight } else { weight })
            .collect();
        let mut one = Host::new(shape, mirrored);
        let mut other = Host::new(shape, start).with_rule(Rule { even: -1.0, one_variance: false });
        let adamw = AdamW { rate: 1e-3, decay: 0.01, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
        (0..5).for_each(|_| {
            one.update(batch, adamw);
            other.update(batch, adamw);
        });
        for (place, (one, other)) in one.state.params.iter().zip(&other.state.params).enumerate() {
            let sign = if place < shape.up(0) { -1.0 } else { 1.0 };
            assert!((sign * one - other).abs() < 1e-3, "{place}: {one} {other}");
        }
    }

    /// `m̂ = g` and `√v̂ = |g|` at the first update: each weight moves by the rate, less the decay.
    #[test]
    fn the_first_update_is_a_signed_step() {
        let shape = Shape::new(16, 1, 16);
        let mut host = Host::new(shape, data::initial(17, 16, 1, 16));
        let batch = &data::Split::new(17).train[..512];
        let (before, gradient) = (host.state.params.clone(), host.gradient(batch));
        let adamw = AdamW { rate: 0.01, decay: 0.1, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
        host.update(batch, adamw);
        for ((&before, &after), &slope) in before.iter().zip(&host.state.params).zip(&gradient) {
            let expected = f64::from(before) * 0.999 - 0.01 * f64::from(slope) / (f64::from(slope).abs() + 1e-8);
            assert!((f64::from(after) - expected).abs() < 1e-6, "{before} → {after}, expected {expected}");
        }
    }
}
