//! One block of Capri-Micro v2 on the processor, in FP32: the forward pass, the gradient and AdamW of
//! `engine.rs`, for measurements that need another residual than cross-entropy's or no GPU. Fast with
//! `RUSTFLAGS="-C target-cpu=native"`.

use crate::data::{P, Row};
use crate::engine::AdamW;
use crate::model::{RMS_EPS, Shape};

/// `left · right`, `rows × inner` by `inner × columns`.
fn multiply(left: &[f32], right: &[f32], inner: usize, columns: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; left.len() / inner * columns];
    for (row, weights) in out.chunks_exact_mut(columns).zip(left.chunks_exact(inner)) {
        for (four, lines) in weights.chunks(4).zip(right.chunks(4 * columns)) {
            if let &[first, second, third, fourth] = four {
                let (one, rest) = lines.split_at(columns);
                let (two, rest) = rest.split_at(columns);
                let (three, four) = rest.split_at(columns);
                for ((((value, one), two), three), four) in row.iter_mut().zip(one).zip(two).zip(three).zip(four) {
                    *value += first * one + second * two + third * three + fourth * four;
                }
            } else {
                for (weight, line) in four.iter().zip(lines.chunks_exact(columns)) {
                    row.iter_mut().zip(line).for_each(|(value, entry)| *value += weight * entry);
                }
            }
        }
    }
    out
}

fn transposed(matrix: &[f32], columns: usize) -> Vec<f32> {
    let rows = matrix.len() / columns;
    let mut out = vec![0.0; matrix.len()];
    for (place, row) in matrix.chunks_exact(columns).enumerate() {
        row.iter().enumerate().for_each(|(column, &value)| out[column * rows + place] = value);
    }
    out
}

/// `gain · RMSNorm` of every row, and the scales.
fn normalized(matrix: &[f32], width: usize) -> (Vec<f32>, Vec<f32>) {
    let scales: Vec<f32> = matrix
        .chunks_exact(width)
        .map(|row| (row.iter().map(|value| value * value).sum::<f32>() / width as f32 + RMS_EPS as f32).sqrt())
        .collect();
    let rows =
        matrix.chunks_exact(width).zip(&scales).flat_map(|(row, &scale)| row.iter().map(move |value| value / scale));
    (rows.collect(), scales)
}

/// The gradient of the rows from that of their normalized rows, times `gain`.
fn normalized_back(rows: &[f32], scales: &[f32], slopes: &[f32], width: usize, gain: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(slopes.len());
    for ((row, slope), &scale) in rows.chunks_exact(width).zip(slopes.chunks_exact(width)).zip(scales) {
        let along = row.iter().zip(slope).map(|(x, y)| x * y).sum::<f32>() / (width as f32 * scale * scale);
        out.extend(row.iter().zip(slope).map(|(value, slope)| gain * (slope - along * value) / scale));
    }
    out
}

/// What pulls on the logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Residual<'a> {
    /// Cross-entropy: the probabilities less the answer.
    Loss,
    /// `1/97` less the answer: what is left of the loss's when the network knows nothing, so that the
    /// table alone pulls.
    Table,
    /// These residuals, a row of 97 for each cell, divided by the number of cells: with those of another
    /// state, the slope with its probabilities held.
    Held(&'a [f32]),
}

/// The part of the activation that the units write: `f = h̃ / 2 + h̃ (σ(h) − 1/2)`, `h̃ = c tanh(h / c)`, is
/// the sum of an odd and an even function.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Whole,
    Odd,
    Even,
    /// The units write nothing.
    Absent,
}

impl Part {
    /// The value and the slope.
    fn of(self, value: f32, bound: f32) -> (f32, f32) {
        let (gate, curve) = (1.0 / (1.0 + (-value).exp()), (value / bound).tanh());
        let (weight, growth) = match self {
            Part::Whole => (gate, gate * (1.0 - gate)),
            Part::Odd => (0.5, 0.0),
            Part::Even => (gate - 0.5, gate * (1.0 - gate)),
            Part::Absent => (0.0, 0.0),
        };
        (bound * curve * weight, (1.0 - curve * curve) * weight + bound * curve * growth)
    }
}

/// Which terms of the logits there are. With `scales`, one for each cell, the RMSNorm of the units' write
/// divides by these and has no slope of its own, so that the slopes of the parts add up.
#[derive(Clone, Copy, Debug)]
pub struct Terms<'a> {
    /// `⟨r_a, r_q⟩ + ⟨J r_b, r_q⟩`, the path past the block.
    pub past: bool,
    pub part: Part,
    pub scales: Option<&'a [f32]>,
}

pub const WHOLE: Terms = Terms { past: true, part: Part::Whole, scales: None };

/// The slope of every weight, the residuals of the cells divided by their number, and the scales of
/// the units' writes.
pub struct Slopes {
    pub weights: Vec<f32>,
    pub residuals: Vec<f32>,
    pub scales: Vec<f32>,
}

/// The gradient of every weight for the mean over `cells` of the loss with this residual.
pub fn gradient(weights: &[f32], shape: Shape, cells: &[Row], residual: Residual) -> Vec<f32> {
    slopes(weights, shape, cells, residual, WHOLE).weights
}

/// `gradient` for some of the terms of the logits.
pub fn slopes(weights: &[f32], shape: Shape, cells: &[Row], residual: Residual, terms: Terms) -> Slopes {
    let Shape { width, hidden, .. } = shape;
    let bound = shape.bound.expect("bounded-silu") as f32;
    let gain = shape.gain() as f32;
    let (raw, up, down) = (&weights[..P * width], &weights[shape.up(0)..shape.down(0)], &weights[shape.down(0)..]);
    let (table, scales) = normalized(raw, width);
    let row = |number: u32| &table[number as usize * width..][..width];
    let mut state = Vec::with_capacity(cells.len() * width);
    for &[numerator, divisor, _] in cells {
        for (first, second) in row(numerator).chunks_exact(2).zip(row(divisor).chunks_exact(2)) {
            state.extend([first[0] - second[1], first[1] + second[0]]);
        }
    }
    let before = multiply(&state, up, width, hidden);
    let (activations, bends): (Vec<f32>, Vec<f32>) = before.iter().map(|&value| terms.part.of(value, bound)).unzip();
    let write = multiply(&activations, down, hidden, width);
    let (unit_write, write_scales) = match terms.scales {
        None => normalized(&write, width),
        Some(scales) => {
            let rows = write.chunks_exact(width).zip(scales);
            (rows.flat_map(|(row, &scale)| row.iter().map(move |value| value / scale)).collect(), scales.to_vec())
        }
    };
    let past = if terms.past { 1.0 } else { 0.0 };
    let last: Vec<f32> = state.iter().zip(&unit_write).map(|(value, write)| past * value + gain * write).collect();
    let mut pull = multiply(&last, &transposed(&table, width), width, P);
    let share = 1.0 / cells.len() as f32;
    for (logits, cell) in pull.chunks_exact_mut(P).zip(cells) {
        match residual {
            Residual::Loss => {
                let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                logits.iter_mut().for_each(|value| *value = (*value - top).exp());
                let total: f32 = logits.iter().sum();
                logits.iter_mut().for_each(|value| *value *= share / total);
            }
            Residual::Table => logits.fill(share / P as f32),
            Residual::Held(_) => continue,
        }
        logits[cell[2] as usize] -= share;
    }
    if let Residual::Held(known) = residual {
        pull.copy_from_slice(known);
    }
    let upstream = multiply(&pull, &table, P, width);
    let mut on_table = multiply(&transposed(&pull, P), &last, cells.len(), width);
    let on_write = if terms.scales.is_none() {
        normalized_back(&write, &write_scales, &upstream, width, gain)
    } else {
        let rows = upstream.chunks_exact(width).zip(&write_scales);
        rows.flat_map(|(row, &scale)| row.iter().map(move |slope| gain * slope / scale)).collect()
    };
    let on_down = multiply(&transposed(&activations, hidden), &on_write, cells.len(), width);
    let mut on_units = multiply(&on_write, &transposed(down, width), width, hidden);
    on_units.iter_mut().zip(&bends).for_each(|(value, bend)| *value *= bend);
    let on_up = multiply(&transposed(&state, width), &on_units, cells.len(), hidden);
    let through = multiply(&on_units, &transposed(up, hidden), hidden, width);
    let total = upstream.iter().zip(&through).map(|(first, second)| past * first + second).collect::<Vec<f32>>();
    for (&[numerator, divisor, _], slope) in cells.iter().zip(total.chunks_exact(width)) {
        let first = &mut on_table[numerator as usize * width..][..width];
        first.iter_mut().zip(slope).for_each(|(value, slope)| *value += slope);
        let second = &mut on_table[divisor as usize * width..][..width];
        for (value, slope) in second.chunks_exact_mut(2).zip(slope.chunks_exact(2)) {
            value[0] += slope[1];
            value[1] -= slope[0];
        }
    }
    let mut out = normalized_back(raw, &scales, &on_table, width, 1.0);
    out.extend(on_up);
    out.extend(on_down);
    Slopes { weights: out, residuals: pull, scales: write_scales }
}

/// The weights and moments of a run on the processor.
pub struct Trainer {
    pub weights: Vec<f32>,
    moments: Vec<f32>,
    variances: Vec<f32>,
    step: i32,
}

impl Trainer {
    pub fn new(weights: Vec<f32>) -> Self {
        let count = weights.len();
        Self { weights, moments: vec![0.0; count], variances: vec![0.0; count], step: 0 }
    }

    pub fn update(&mut self, shape: Shape, batch: &[Row], adamw: AdamW) {
        let slopes = gradient(&self.weights, shape, batch, Residual::Loss);
        self.step += 1;
        let speed = (adamw.rate / (1.0 - adamw.beta1.powi(self.step))) as f32;
        let shrink = (1.0 - adamw.rate * adamw.decay) as f32;
        let root = (1.0 - adamw.beta2.powi(self.step)).sqrt() as f32;
        let (first, second, epsilon) = ((1.0 - adamw.beta1) as f32, (1.0 - adamw.beta2) as f32, adamw.epsilon as f32);
        let moving = self.moments.iter_mut().zip(&mut self.variances);
        for ((weight, slope), (moment, variance)) in self.weights.iter_mut().zip(&slopes).zip(moving) {
            *moment += first * (slope - *moment);
            *variance = adamw.beta2 as f32 * *variance + second * slope * slope;
            *weight = *weight * shrink - speed * *moment / (variance.sqrt() / root + epsilon);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, model};

    /// The gradient is that of the binary64 reference's loss, by central differences, in the table and
    /// in both matrices.
    #[test]
    fn the_gradient_is_the_slope_of_the_loss() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let weights = data::initial(11, 12, 1, 16);
        let cells = [[7, 7, 1], [0, 9, 0], [6, 3, 2], [96, 95, 50], [5, 1, 5]];
        let wide: Vec<f64> = weights.iter().map(|&value| f64::from(value)).collect();
        let table_loss = |weights: &[f64]| -> f64 {
            let of = |&[a, b, q]: &Row| {
                let logits = model::logits(weights, shape, a, b);
                logits.iter().sum::<f64>() / P as f64 - logits[q as usize]
            };
            cells.iter().map(of).sum::<f64>() / cells.len() as f64
        };
        for residual in [Residual::Loss, Residual::Table] {
            let slopes = gradient(&weights, shape, &cells, residual);
            let loss = |weights: &[f64]| match residual {
                Residual::Loss => model::loss(weights, shape, &cells),
                Residual::Table => table_loss(weights),
                Residual::Held(_) => unreachable!("not tried here"),
            };
            for group in [0..shape.up(0), shape.up(0)..shape.down(0), shape.down(0)..weights.len()] {
                let (mut plus, mut minus, mut expected) = (wide.clone(), wide.clone(), 0.0);
                for place in group {
                    let direction = (((place * 17 + 5) % 23) as f64 - 11.0) / 11.0;
                    plus[place] += 1e-6 * direction;
                    minus[place] -= 1e-6 * direction;
                    expected += f64::from(slopes[place]) * direction;
                }
                let found = (loss(&plus) - loss(&minus)) / 2e-6;
                assert!(
                    (found - expected).abs() < 1e-3 * found.abs().max(1.0),
                    "{residual:?}: {expected} against {found}"
                );
            }
        }
    }

    /// With the scales held the slopes of the path past the block and of the odd and the even part of the
    /// activation add up to the whole; the residuals of a state, held, give its slope again.
    #[test]
    fn the_parts_of_the_slope_add_up() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let weights = data::initial(11, 12, 1, 16);
        let cells = [[7, 7, 1], [0, 9, 0], [6, 3, 2], [96, 95, 50], [5, 1, 5]];
        let whole = slopes(&weights, shape, &cells, Residual::Table, WHOLE);
        let slope = |past: bool, part: Part| {
            let terms = Terms { past, part, scales: Some(&whole.scales) };
            slopes(&weights, shape, &cells, Residual::Table, terms).weights
        };
        let together = slope(true, Part::Whole);
        let parts = [slope(true, Part::Absent), slope(false, Part::Odd), slope(false, Part::Even)];
        for (place, value) in together.iter().enumerate() {
            let sum: f32 = parts.iter().map(|part| part[place]).sum();
            assert!((sum - value).abs() < 1e-5, "{sum} against {value}");
            // The table's rows have two of the parts, `Up` and `Down` no slope from the path past the block.
            assert!(place < shape.up(0) || parts[0][place] == 0.0);
        }
        let loss = slopes(&weights, shape, &cells, Residual::Loss, WHOLE);
        let held = slopes(&weights, shape, &cells, Residual::Held(&loss.residuals), WHOLE);
        assert!(loss.weights.iter().zip(&held.weights).all(|(x, y)| (x - y).abs() < 1e-6));
    }
}
