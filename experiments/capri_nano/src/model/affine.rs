//! Forward directional derivative of the tied CAPRI Nano logits.
//! Follows Paired.logitTangent in Transformer/Rotate90/CapriMini/Gradient.lean.

use super::{BATCH, Model, P, Q, Row, Scratch, gemm, norm_back, tied_input};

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

    /// Train the affine approximation with its own softmax cotangent.
    pub fn affine_gradient(&self, anchor: &[f64], w: &[f64], rows: &[Row], s: &mut Scratch, g: &mut [f64]) -> f64 {
        let displacement: Vec<_> = w.iter().zip(anchor).map(|(w, c)| w - c).collect();
        self.affine_forward(anchor, &displacement, rows, s);
        self.cross_entropy_gradient(anchor, rows, s, g)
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
        let plus = model.affine_gradient(&anchor, &perturb(1.0), &rows, &mut scratch, &mut gradient);
        let minus = model.affine_gradient(&anchor, &perturb(-1.0), &rows, &mut scratch, &mut gradient);
        model.affine_gradient(&anchor, &w, &rows, &mut scratch, &mut gradient);
        let derivative: f64 = gradient.iter().zip(&direction).map(|(g, d)| g * d).sum();
        assert!((derivative - (plus - minus) / (2.0 * h)).abs() < 1e-7);
    }
}
