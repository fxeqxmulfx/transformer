//! One stack in plain Rust FP64: forward, analytic gradient and what the training kernels leave
//! row by row. It shares no code with the kernels, and `gradient` is itself checked against
//! central differences.
use crate::data::{P, Row};

pub const W: usize = 32;
const E: usize = P * W;

/// What one equation contributes to the gradient of a mean over `n` equations.
pub struct Pass {
    pub loss: f64,
    /// For each layer: the normalized input, its reciprocal RMS, the signs of the preactivation
    /// and the gradient of the preactivation.
    pub normals: Vec<Vec<f64>>,
    pub inverses: Vec<f64>,
    pub active: Vec<Vec<bool>>,
    pub dpres: Vec<Vec<f64>>,
    pub hidden: Vec<f64>,
    pub dlogits: Vec<f64>,
    pub draw: Vec<f64>,
}

pub struct Plain {
    depth: usize,
    scale: f64,
    p: Vec<f64>,
}

/// `1 / sqrt(mean(x^2) + 1e-5)` of one row.
fn inverse(x: &[f64]) -> f64 {
    let square = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    (square + 1e-5).sqrt().recip()
}

/// The gradient at a raw row from the gradient `g` at its normalized row `y`.
fn adjoint(g: &[f64], y: &[f64], inv: f64) -> Vec<f64> {
    let dot: f64 = y.iter().zip(g).map(|(y, g)| y * g).sum();
    let mean = dot / y.len() as f64;
    y.iter().zip(g).map(|(y, g)| inv * (g - y * mean)).collect()
}

impl Plain {
    /// A stack whose weights are `E, A_0, ..., A_{depth - 1}`.
    pub fn new(p: Vec<f64>) -> Self {
        let depth = (p.len() - E) / (W * W);
        assert_eq!(p.len(), E + depth * W * W);
        Self {
            scale: (2.0 * depth as f64).sqrt().recip(),
            depth,
            p,
        }
    }

    fn matrix(&self, layer: usize) -> &[f64] {
        &self.p[E + layer * W * W..][..W * W]
    }

    pub fn pass(&self, row: &Row, n: usize) -> Pass {
        let word = |c: usize| &self.p[c * W..(c + 1) * W];
        let (a, b) = (word(row[0] as usize), word(row[1] as usize));
        let mut x: Vec<f64> = (0..W)
            .map(|j| a[j] + if j % 2 == 0 { -b[j ^ 1] } else { b[j ^ 1] })
            .collect();
        let (mut normals, mut inverses, mut active) = (Vec::new(), Vec::new(), Vec::new());
        for layer in 0..self.depth {
            let inv = inverse(&x);
            let r: Vec<f64> = x.iter().map(|v| v * inv).collect();
            let matrix = self.matrix(layer);
            let pre: Vec<f64> = (0..W)
                .map(|j| (0..W).map(|k| r[k] * matrix[k * W + j]).sum())
                .collect();
            for (value, pre) in x.iter_mut().zip(&pre) {
                *value += self.scale * pre.max(0.0);
            }
            active.push(pre.iter().map(|&v| v > 0.0).collect::<Vec<_>>());
            normals.push(r);
            inverses.push(inv);
        }
        let inv = inverse(&x);
        let hidden: Vec<f64> = x.iter().map(|v| v * inv).collect();
        let logits: Vec<f64> = (0..P)
            .map(|c| (0..W).map(|j| hidden[j] * word(c)[j]).sum())
            .collect();
        let target = row[2] as usize;
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|z| (z - max).exp()).collect();
        let total: f64 = exps.iter().sum();
        let loss = max - logits[target] + total.ln();
        let mut dlogits: Vec<f64> = exps.iter().map(|e| e / total / n as f64).collect();
        // The share of the target less one, without its cancellation.
        dlogits[target] = -(0..P)
            .filter(|&c| c != target)
            .map(|c| dlogits[c])
            .sum::<f64>();
        let dhidden: Vec<f64> = (0..W)
            .map(|j| (0..P).map(|c| dlogits[c] * word(c)[j]).sum())
            .collect();
        let mut u = adjoint(&dhidden, &hidden, inv);
        let mut dpres = vec![Vec::new(); self.depth];
        for layer in (0..self.depth).rev() {
            let dpre: Vec<f64> = (0..W)
                .map(|j| {
                    if active[layer][j] {
                        u[j] * self.scale
                    } else {
                        0.0
                    }
                })
                .collect();
            let matrix = self.matrix(layer);
            let dinput: Vec<f64> = (0..W)
                .map(|k| (0..W).map(|j| dpre[j] * matrix[k * W + j]).sum())
                .collect();
            let back = adjoint(&dinput, &normals[layer], inverses[layer]);
            for (value, back) in u.iter_mut().zip(back) {
                *value += back;
            }
            dpres[layer] = dpre;
        }
        Pass {
            loss,
            normals,
            inverses,
            active,
            dpres,
            hidden,
            dlogits,
            draw: u,
        }
    }

    pub fn loss(&self, rows: &[Row]) -> f64 {
        rows.iter().map(|row| self.pass(row, 1).loss).sum::<f64>() / rows.len() as f64
    }

    /// The gradient of the mean cross-entropy at every weight.
    pub fn gradient(&self, rows: &[Row]) -> Vec<f64> {
        let mut gradient = vec![0.0; self.p.len()];
        for row in rows {
            let pass = self.pass(row, rows.len());
            let (a, b) = (row[0] as usize, row[1] as usize);
            for j in 0..W {
                gradient[a * W + j] += pass.draw[j];
                let mate = pass.draw[j ^ 1];
                gradient[b * W + j] += if j % 2 == 0 { mate } else { -mate };
                for c in 0..P {
                    gradient[c * W + j] += pass.dlogits[c] * pass.hidden[j];
                }
                for layer in 0..self.depth {
                    for k in 0..W {
                        gradient[E + layer * W * W + k * W + j] +=
                            pass.normals[layer][k] * pass.dpres[layer][j];
                    }
                }
            }
        }
        gradient
    }
}
