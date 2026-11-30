//! Forward directional derivative of the tied CAPRI Nano logits.
//! Follows Paired.logitTangent in Transformer/Rotate90/CapriMini/Gradient.lean.

use super::{BATCH, Model, P, Q, Row, Scratch, gemm, norm_back, tied_input};

/// Which part of the cross-entropy gradient uses an anchored approximation.
#[derive(Clone, Copy)]
pub enum Approximation {
    Both,
    Logits,
    Pullback,
    Masks,
    SmoothPullback,
}

impl Model {
    /// Evaluate the logit affine approximation at `anchor + displacement`.
    /// Keep the anchor trace so the corresponding Jacobian can be transposed.
    pub fn affine_forward(&self, anchor: &[f64], displacement: &[f64], rows: &[Row], s: &mut Scratch) {
        self.forward(anchor, rows, s);
        let (d, b) = (self.d, rows.len());
        tied_input(displacement, rows, &mut s.u, d);
        for layer in 0..self.depth {
            let base = layer * BATCH;
            let n = &s.n[base * d..][..b * d];
            let y = &s.y[base * d..][..b * d];
            // The RMSNorm derivative is symmetric, so it uses the same
            // operation as the pullback in the nonlinear training step.
            norm_back(n, &mut s.u, &s.inv_in[base..], d);
            let offset = P * d + layer * d * d;
            s.t[..b * d].fill(0.0);
            gemm(&mut s.t, &s.u, &anchor[offset..], b, d, d, d, d, d, 1);
            gemm(&mut s.t, n, &displacement[offset..], b, d, d, d, d, d, 1);
            norm_back(y, &mut s.t, &s.inv_br[base..], d);
            for ((du, dt), &pre) in s.u[..b * d].iter_mut().zip(&s.t).zip(y) {
                if pre > 0.0 {
                    *du += self.gain * dt;
                }
            }
        }
        norm_back(&s.h[..b * d], &mut s.u, &s.inv_h, d);
        // The tied readout has one contribution from the last feature
        // tangent and another from the embedding displacement.
        gemm(&mut s.z, &s.u, &s.et, b, Q, d, Q, Q, d, 1);
        for q in 0..P {
            for i in 0..d {
                s.et[i * Q + q] = displacement[q * d + i];
            }
        }
        gemm(&mut s.z, &s.h, &s.et, b, Q, d, Q, Q, d, 1);
    }

    fn affine_forward_at(&self, anchor: &[f64], w: &[f64], rows: &[Row], s: &mut Scratch) {
        let displacement: Vec<_> = w.iter().zip(anchor).map(|(w, c)| w - c).collect();
        self.affine_forward(anchor, &displacement, rows, s);
    }

    /// Form the loss cotangent at the selected logits and pull it back at
    /// the selected weights. Forward passes leave the cotangent buffer free.
    pub fn affine_gradient(
        &self,
        anchor: &[f64],
        w: &[f64],
        rows: &[Row],
        s: &mut Scratch,
        g: &mut [f64],
        approximation: Approximation,
    ) -> f64 {
        let pullback_at = match approximation {
            Approximation::Both => {
                self.affine_forward_at(anchor, w, rows, s);
                anchor
            }
            Approximation::Logits => {
                self.affine_forward_at(anchor, w, rows, s);
                std::mem::swap(&mut s.r, &mut s.z);
                self.forward(w, rows, s);
                std::mem::swap(&mut s.r, &mut s.z);
                w
            }
            Approximation::Pullback => {
                self.forward(w, rows, s);
                std::mem::swap(&mut s.r, &mut s.z);
                self.forward(anchor, rows, s);
                std::mem::swap(&mut s.r, &mut s.z);
                anchor
            }
            Approximation::Masks | Approximation::SmoothPullback => {
                return self.split_pullback(anchor, w, rows, s, g, matches!(approximation, Approximation::Masks));
            }
        };
        self.cross_entropy_gradient(pullback_at, rows, s, g)
    }

    // Use the exact current logits in both split comparisons. The gate
    // trace provides only signs, while the other trace provides weights
    // and normalization derivatives along the smooth paths.
    fn split_pullback(
        &self,
        anchor: &[f64],
        current: &[f64],
        rows: &[Row],
        s: &mut Scratch,
        g: &mut [f64],
        stale_masks: bool,
    ) -> f64 {
        if stale_masks {
            self.forward(anchor, rows, s);
            let gates = s.y.clone();
            self.forward(current, rows, s);
            let loss = self.cross_entropy_cotangent(rows, s);
            self.backward(current, rows, s, g, Some(&gates));
            loss
        } else {
            self.forward(current, rows, s);
            let gates = s.y.clone();
            let loss = self.cross_entropy_cotangent(rows, s);
            self.forward(anchor, rows, s);
            self.backward(anchor, rows, s, g, Some(&gates));
            loss
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{initial, table};

    #[test]
    fn affine_logits_and_gradient_match_directional_differences() {
        let model = Model::new(8, 2);
        let anchor = initial(421, 8, 2);
        let direction = initial(420, 8, 2);
        let data = table();
        let rows = [data[122], data[1777], data[2966], data[4012]];
        let h = 1e-6;
        let trial = |sign: f64| anchor.iter().zip(&direction).map(|(w, d)| w + sign * h * d).collect::<Vec<_>>();
        let mut scratch = model.scratch();
        model.forward(&trial(1.0), &rows, &mut scratch);
        let plus = scratch.z[..rows.len() * Q].to_vec();
        model.forward(&trial(-1.0), &rows, &mut scratch);
        let minus = scratch.z[..rows.len() * Q].to_vec();
        model.forward(&anchor, &rows, &mut scratch);
        let center = scratch.z[..rows.len() * Q].to_vec();
        model.affine_forward(&anchor, &direction, &rows, &mut scratch);
        for row in 0..rows.len() {
            for q in 0..P {
                let i = row * Q + q;
                let expected = (plus[i] - minus[i]) / (2.0 * h);
                assert!((scratch.z[i] - center[i] - expected).abs() < 1e-7);
            }
        }

        // Test the affine cross-entropy gradient away from the anchor.
        let w: Vec<_> = anchor.iter().zip(&direction).map(|(w, d)| w + 0.03 * d).collect();
        let perturb = |sign: f64| w.iter().zip(&direction).map(|(w, d)| w + sign * h * d).collect::<Vec<_>>();
        let mut gradient = vec![0.0; w.len()];
        let mut gradient_at = |weights: &[f64]| {
            model.affine_gradient(&anchor, weights, &rows, &mut scratch, &mut gradient, Approximation::Both)
        };
        let plus = gradient_at(&perturb(1.0));
        let minus = gradient_at(&perturb(-1.0));
        gradient_at(&w);
        let derivative: f64 = gradient.iter().zip(&direction).map(|(g, d)| g * d).sum();
        assert!((derivative - (plus - minus) / (2.0 * h)).abs() < 1e-7);
    }

    #[test]
    fn gradient_controls_use_the_selected_loss_and_trace() {
        let model = Model::new(8, 2);
        let anchor = initial(421, 8, 2);
        let current = initial(17, 8, 2);
        let rows = &table()[981..985];
        let mut scratch = model.scratch();
        let mut expected = vec![0.0; anchor.len()];
        let mut actual = expected.clone();
        let loss = model.gradient(&anchor, rows, &mut scratch, &mut expected);
        for mode in [
            Approximation::Both,
            Approximation::Logits,
            Approximation::Pullback,
            Approximation::Masks,
            Approximation::SmoothPullback,
        ] {
            let control_loss = model.affine_gradient(&anchor, &anchor, rows, &mut scratch, &mut actual, mode);
            assert_eq!(loss, control_loss);
            assert_eq!(expected, actual);
        }
        let loss = model.gradient(&current, rows, &mut scratch, &mut expected);
        for mode in [Approximation::Pullback, Approximation::Masks, Approximation::SmoothPullback] {
            let control_loss = model.affine_gradient(&anchor, &current, rows, &mut scratch, &mut actual, mode);
            assert_eq!(loss, control_loss);
            assert_ne!(expected, actual);
        }
    }
}
