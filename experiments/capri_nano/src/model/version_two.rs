//! Nano v2 adds one normalized write to the residual stream per block.
//! The classifier sees the final state directly.
use super::{BATCH, Model, P, Row, Scratch, gemm, norm, norm_back, tied_input};
use std::f64::consts::FRAC_1_SQRT_2;

#[cfg(test)]
mod tests;

pub struct VersionTwo {
    effective: Vec<f64>,
    inverse_lengths: Vec<f64>,
    derivatives: Vec<f64>,
    residual_scale: f64,
    projection_end: usize,
    classifier_start: usize,
}

fn bounded_silu(value: f64) -> (f64, f64) {
    let sigmoid = 1.0 / (1.0 + (-value).exp());
    let bounded = (value / 6.0).tanh();
    let output = 6.0 * bounded * sigmoid;
    (output, (1.0 - bounded * bounded) * sigmoid + output * (1.0 - sigmoid))
}

impl VersionTwo {
    pub fn new(model: &Model, parameters: usize) -> Self {
        let projection_end = model.size();
        let separate = parameters != projection_end;
        assert!(!separate || parameters == projection_end + P * model.d);
        Self {
            effective: vec![0.0; parameters],
            inverse_lengths: vec![0.0; parameters / model.d],
            derivatives: vec![0.0; BATCH * model.d * model.depth],
            residual_scale: 1.0 / (model.depth as f64).sqrt(),
            projection_end,
            classifier_start: if separate { projection_end } else { 0 },
        }
    }

    // Nano stores input-major matrices. Each input's outgoing vector is
    // contiguous, corresponding to one mathematical column of W in W x.
    pub fn prepare(&mut self, weights: &[f64], width: usize) {
        let start = P * width;
        norm(&weights[..start], &mut self.effective, &mut self.inverse_lengths, width);
        let end = self.projection_end;
        norm(&weights[end..], &mut self.effective[end..], &mut self.inverse_lengths[end / width..], width);
        let columns = weights[start..end].chunks_exact(width);
        let directions = self.effective[start..end].chunks_exact_mut(width);
        for ((column, direction), inverse) in columns.zip(directions).zip(&mut self.inverse_lengths[P..]) {
            let squared_length = column.iter().map(|value| value * value).sum::<f64>();
            *inverse = (squared_length + super::EPS).sqrt().recip();
            for (output, value) in direction.iter_mut().zip(column) {
                *output = value * *inverse;
            }
        }
    }

    fn differentiate_weights(&self, gradient: &mut [f64], width: usize) {
        let start = P * width;
        norm_back(&self.effective[..start], &mut gradient[..start], &self.inverse_lengths, width);
        let end = self.projection_end;
        norm_back(&self.effective[end..], &mut gradient[end..], &self.inverse_lengths[end / width..], width);
        let directions = self.effective[start..end].chunks_exact(width);
        let changes = gradient[start..end].chunks_exact_mut(width);
        // For u = w / sqrt(||w||² + ε), the Jacobian is inverse * (I - u uᵀ).
        // This includes w = 0, where it becomes I / sqrt(ε).
        for ((direction, change), inverse) in directions.zip(changes).zip(&self.inverse_lengths[P..]) {
            let radial: f64 = direction.iter().zip(change.iter()).map(|(value, incoming)| value * incoming).sum();
            for (incoming, value) in change.iter_mut().zip(direction) {
                *incoming = inverse * (*incoming - radial * value);
            }
        }
    }

    /// Inspect a completed tied reverse pass without changing its output.
    /// The scratch buffers retain both the state cotangent at the input
    /// and the effective classifier gradient before table normalization.
    pub(crate) fn table_gradients<'trace>(
        &self,
        model: &Model,
        rows: &[Row],
        scratch: &'trace Scratch,
        input: &mut [f64],
        classifier: &mut [f64],
    ) -> &'trace [f64] {
        let count = P * model.d;
        assert_eq!(self.classifier_start, 0);
        assert_eq!(input.len(), count);
        assert_eq!(classifier.len(), count);
        input.fill(0.0);
        model.input_backward(rows, &scratch.u, input);
        classifier.copy_from_slice(&scratch.ge[..count]);
        for partial in [input, classifier] {
            norm_back(&self.effective[..count], partial, &self.inverse_lengths, model.d);
        }
        &scratch.ge[..count]
    }

    /// Reuse the prepared weights for all evaluation batches of one state.
    pub fn forward(&mut self, model: &Model, rows: &[Row], scratch: &mut Scratch) {
        let width = model.d;
        let count = rows.len() * width;
        let state = &mut scratch.h[..count];
        tied_input(&self.effective, rows, state, width);
        for value in &mut *state {
            *value *= FRAC_1_SQRT_2;
        }
        for layer in 0..model.depth {
            let offset = layer * BATCH * width;
            let input = &mut scratch.n[offset..][..count];
            input.copy_from_slice(state);
            let matrix = &self.effective[P * width + layer * width * width..];
            let branch = &mut scratch.t[..count];
            branch.fill(0.0);
            gemm(branch, input, matrix, rows.len(), width, width, width, width, width, 1);
            for (value, derivative) in branch.iter_mut().zip(&mut self.derivatives[offset..]) {
                (*value, *derivative) = bounded_silu(*value);
            }
            let write = &mut scratch.y[offset..][..count];
            norm(branch, write, &mut scratch.inv_br[layer * BATCH..], width);
            for (value, contribution) in state.iter_mut().zip(write) {
                *value += self.residual_scale * *contribution;
            }
        }
        model.readout(&self.effective[self.classifier_start..], rows.len(), scratch);
    }

    /// The shared optimizer divides both the loss and gradient by the actual batch size.
    pub fn gradient(
        &mut self,
        model: &Model,
        weights: &[f64],
        rows: &[Row],
        scratch: &mut Scratch,
        gradient: &mut [f64],
    ) -> f64 {
        self.prepare(weights, model.d);
        self.forward(model, rows, scratch);
        let loss = model.cross_entropy_cotangent(rows, scratch);
        self.pullback(model, rows, scratch, gradient);
        loss
    }

    /// Apply the transpose of the logit Jacobian to the entries of
    /// scratch.r using the current forward traces, with no row averaging.
    pub(crate) fn pullback(&self, model: &Model, rows: &[Row], scratch: &mut Scratch, gradient: &mut [f64]) {
        let width = model.d;
        let count = rows.len() * width;
        let classifier = self.classifier_start;
        model.readout_backward(&self.effective[classifier..], rows.len(), scratch, &mut gradient[classifier..]);
        for layer in (0..model.depth).rev() {
            let offset = layer * BATCH * width;
            let branch = &mut scratch.t[..count];
            for (change, incoming) in branch.iter_mut().zip(&scratch.u) {
                *change = self.residual_scale * incoming;
            }
            norm_back(&scratch.y[offset..][..count], branch, &scratch.inv_br[layer * BATCH..], width);
            for (change, derivative) in branch.iter_mut().zip(&self.derivatives[offset..]) {
                *change *= derivative;
            }
            // The projection adds its gradient to the identity path already in scratch.u.
            model.projection_backward(&self.effective, layer, rows.len(), scratch, gradient);
        }
        for change in &mut scratch.u[..count] {
            *change *= FRAC_1_SQRT_2;
        }
        // With a tied table the classifier has already filled the input gradient.
        if classifier != 0 {
            gradient[..P * width].fill(0.0);
        }
        model.input_backward(rows, &scratch.u, gradient);
        self.differentiate_weights(gradient, width);
    }
}
