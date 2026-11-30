//! One sweep mask in plain Rust FP64: forward, analytic gradient and AdamW. It shares no code
//! with the kernels, and `gradient` is itself checked against central differences.
use crate::Placement;
use crate::data::{P, Row};

pub const W: usize = 32;
const E: usize = P * W;

/// A row after its RMSNorm, or after none.
struct Normed {
    on: bool,
    inv: f64,
    y: Vec<f64>,
}

impl Normed {
    fn new(on: bool, x: &[f64]) -> Self {
        let square = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let inv = if on {
            (square + 1e-5).sqrt().recip()
        } else {
            1.0
        };
        let y = x.iter().map(|v| v * inv).collect();
        Self { on, inv, y }
    }

    /// The gradient at `x` from the gradient at `y`.
    fn adjoint(&self, g: &[f64]) -> Vec<f64> {
        if !self.on {
            return g.to_vec();
        }
        let dot: f64 = self.y.iter().zip(g).map(|(y, g)| y * g).sum();
        let mean = dot / g.len() as f64;
        let pairs = self.y.iter().zip(g);
        pairs.map(|(y, g)| self.inv * (g - y * mean)).collect()
    }
}

/// What one equation contributes to the gradient of a mean over `n` equations.
pub struct Pass {
    pub loss: f64,
    pub input: Vec<f64>,
    pub hidden: Vec<f64>,
    pub dlogits: Vec<f64>,
    pub dpre: Vec<f64>,
    pub draw: Vec<f64>,
}

pub struct Plain {
    mask: Placement,
    p: Vec<f64>,
    /// The rows of E, normalized where the site is on.
    numerator: Vec<Normed>,
    denominator: Vec<Normed>,
    class: Vec<Normed>,
}

fn add(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y).map(|(x, y)| x + y).collect()
}

impl Plain {
    pub fn new(mask: Placement, p: Vec<f64>) -> Self {
        let table = |site| -> Vec<Normed> {
            p[..E]
                .as_chunks::<W>()
                .0
                .iter()
                .map(|row| Normed::new(mask.has(site), row))
                .collect()
        };
        Self {
            numerator: table(Placement::NUMERATOR),
            denominator: table(Placement::DENOMINATOR),
            class: table(Placement::CLASS),
            mask,
            p,
        }
    }

    pub fn pass(&self, row: &Row, n: usize) -> Pass {
        let (a, b) = (row[0] as usize, row[1] as usize);
        let (ta, tb) = (&self.numerator[a].y, &self.denominator[b].y);
        let raw: Vec<_> = (0..W)
            .map(|j| ta[j] + if j % 2 == 0 { -tb[j ^ 1] } else { tb[j ^ 1] })
            .collect();
        let site = |s, x: &[f64]| Normed::new(self.mask.has(s), x);
        let matrix = |i: usize, j: usize| self.p[E + i * W + j];
        let ffn = site(Placement::FFN_INPUT, &raw);
        let skip = site(Placement::SKIP, &raw);
        let pre: Vec<_> = (0..W)
            .map(|j| (0..W).map(|i| ffn.y[i] * matrix(i, j)).sum())
            .collect();
        let np = site(Placement::PRE_RELU, &pre);
        let act: Vec<_> = np.y.iter().map(|v| v.max(0.0)).collect();
        let branch = site(Placement::BRANCH, &act);
        let residual = add(&skip.y, &branch.y);
        let hidden = site(Placement::HIDDEN, &residual);
        let raw_scores: Vec<_> = (0..P)
            .map(|c| (0..W).map(|j| hidden.y[j] * self.class[c].y[j]).sum())
            .collect();
        let logits = site(Placement::LOGITS, &raw_scores);

        let target = row[2] as usize;
        let max = logits.y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.y.iter().map(|z| (z - max).exp()).collect();
        let total: f64 = exps.iter().sum();
        let loss = max - logits.y[target] + total.ln();
        let scale = (n as f64).recip();
        let mut at_scores: Vec<_> = exps.iter().map(|e| scale * e / total).collect();
        // The share of the target less one, without its cancellation.
        at_scores[target] = -(0..P)
            .filter(|&c| c != target)
            .map(|c| at_scores[c])
            .sum::<f64>();

        let dlogits = logits.adjoint(&at_scores);
        let dhidden: Vec<_> = (0..W)
            .map(|j| (0..P).map(|c| dlogits[c] * self.class[c].y[j]).sum())
            .collect();
        let dresidual = hidden.adjoint(&dhidden);
        let dact = branch.adjoint(&dresidual);
        let gated: Vec<_> =
            np.y.iter()
                .zip(&dact)
                .map(|(v, g)| if *v > 0.0 { *g } else { 0.0 })
                .collect();
        let dpre = np.adjoint(&gated);
        let dinput: Vec<_> = (0..W)
            .map(|i| (0..W).map(|j| dpre[j] * matrix(i, j)).sum())
            .collect();
        let draw = add(&ffn.adjoint(&dinput), &skip.adjoint(&dresidual));
        Pass {
            loss,
            input: ffn.y,
            hidden: hidden.y,
            dlogits,
            dpre,
            draw,
        }
    }

    pub fn loss(&self, rows: &[Row]) -> f64 {
        rows.iter().map(|row| self.pass(row, 1).loss).sum::<f64>() / rows.len() as f64
    }

    /// The gradient of the mean cross-entropy at every parameter.
    pub fn gradient(&self, rows: &[Row]) -> Vec<f64> {
        let mut gradient = vec![0.0; self.p.len()];
        let mut tables = [(); 3].map(|()| vec![0.0; E]);
        for row in rows {
            let pass = self.pass(row, rows.len());
            let (a, b) = (row[0] as usize, row[1] as usize);
            for j in 0..W {
                tables[0][a * W + j] += pass.draw[j];
                let mate = pass.draw[j ^ 1];
                tables[1][b * W + j] += if j % 2 == 0 { mate } else { -mate };
                for c in 0..P {
                    tables[2][c * W + j] += pass.dlogits[c] * pass.hidden[j];
                }
                for i in 0..W {
                    gradient[E + i * W + j] += pass.input[i] * pass.dpre[j];
                }
            }
        }
        for (table, rows) in tables
            .iter()
            .zip([&self.numerator, &self.denominator, &self.class])
        {
            for (word, g) in table.as_chunks::<W>().0.iter().enumerate() {
                for (at, v) in rows[word].adjoint(g).into_iter().enumerate() {
                    gradient[word * W + at] += v;
                }
            }
        }
        gradient
    }
}

/// AdamW with the sweep's betas, epsilon and warmup.
pub struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
}

impl Adam {
    pub fn new(count: usize) -> Self {
        Self {
            m: vec![0.0; count],
            v: vec![0.0; count],
        }
    }

    pub fn update(&mut self, p: &mut [f64], g: &[f64], step: u32, rate: f64, decay: f64) {
        let rate = rate * (f64::from(step) / 10.0).min(1.0);
        let first = 1.0 - 0.9_f64.powi(step as i32);
        let second = (1.0 - 0.98_f64.powi(step as i32)).sqrt();
        for (i, (p, g)) in p.iter_mut().zip(g).enumerate() {
            self.m[i] += 0.1 * (g - self.m[i]);
            self.v[i] = 0.98 * self.v[i] + 0.02 * g * g;
            *p *= 1.0 - rate * decay;
            *p -= rate / first * self.m[i] / (self.v[i].sqrt() / second + 1e-8);
        }
    }
}
