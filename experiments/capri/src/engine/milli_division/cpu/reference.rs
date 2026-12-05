//! The CPU engine's model written plainly in FP64, an example and a token at a time, for the tests: its loss at
//! any parameters, whose finite differences check the engine's gradients.
use super::{BANDS, BLOCK, Example, Model, SQUARE, VOCAB, WIDTH};

type Vector = Vec<f64>;

/// `x / sqrt(mean(x^2) + eps)`.
fn rms(x: &[f64], eps: f64) -> Vector {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

/// `w x` for the `rows` output rows of 32 inputs of `w` from `at`.
fn apply(values: &[f64], at: usize, rows: usize, x: &[f64]) -> Vector {
    (0..rows)
        .map(|j| (0..WIDTH).map(|i| values[at + j * WIDTH + i] * x[i]).sum())
        .collect()
}

/// The second position's rotation of `x` at the angles `theta`.
fn rotate(x: &[f64], theta: &[f64]) -> Vector {
    let mut out = x.to_vec();
    for b in 0..BANDS {
        let (c, s) = (theta[b].cos(), theta[b].sin());
        out[b] = x[b] * c - x[b + BANDS] * s;
        out[b + BANDS] = x[b + BANDS] * c + x[b] * s;
    }
    out
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

/// The mean loss of `batch` for `model`'s mask and depth at the parameters `values`, in its layout.
pub(super) fn loss(model: &Model, values: &[f64], batch: &[Example]) -> f64 {
    let f = &model.flags;
    let attention_gain = f64::from(model.gains.attention);
    let ffn_gain = (2.0 * model.depth as f64).sqrt().recip();
    let ssmax = std::f64::consts::LN_2 / WIDTH as f64;
    let root = (WIDTH as f64).sqrt();
    let table: Vec<Vector> = (0..VOCAB)
        .map(|v| rms(&values[v * WIDTH..(v + 1) * WIDTH], 1e-5))
        .collect();
    let theta: Vector = (0..BANDS)
        .map(|b| f64::from(model.base[b]) * values[model.alpha + b].exp())
        .collect();
    let mut total = 0.0;
    for &[a, b, label] in batch {
        let mut x = [table[a as usize].clone(), table[b as usize].clone()];
        for l in 0..model.depth {
            let at = model.blocks + l * BLOCK;
            let scale = values[model.scales + l];
            let n = x.clone().map(|x| rms(&x, 1e-5));
            // Q, K and V of each token, each from the raw or the normalized input.
            let parts = |t: usize| -> [Vector; 3] {
                std::array::from_fn(|p| {
                    let src = if f.parts >> p & 1 != 0 { &n[t] } else { &x[t] };
                    apply(values, at + p * SQUARE, WIDTH, src)
                })
            };
            let [[q0, k0, v0], [q1, k1, v1]] = [parts(0), parts(1)];
            let head = |x: &[f64], on: bool| {
                if on {
                    rms(x, 2f64.powi(-23))
                } else {
                    x.to_vec()
                }
            };
            let ([_, k0], [q1, k1]) = if f.joint {
                let joint = |q: &[f64], k: &[f64]| {
                    let both = rms(&[q, k].concat(), 2f64.powi(-23));
                    [both[..WIDTH].to_vec(), both[WIDTH..].to_vec()]
                };
                (joint(&q0, &k0), joint(&q1, &k1))
            } else {
                (
                    [head(&q0, f.q), head(&k0, f.k)],
                    [head(&q1, f.q), head(&k1, f.k)],
                )
            };
            let (v0, v1) = (head(&v0, f.v), head(&v1, f.v));
            // The second token attends to both; the first, whose SSMax gain is zero, to its own value alone.
            let q1 = rotate(&q1, &theta);
            let k1 = rotate(&k1, &theta);
            let logits: [f64; 2] = match f.score {
                None => [&k0, &k1].map(|k| dot(&q1, k) * scale * root * ssmax),
                Some(order) => {
                    let before = order.before_scale();
                    let query: Vector = if before {
                        q1.clone()
                    } else {
                        q1.iter().map(|q| q * scale * root).collect()
                    };
                    let r = [&k0, &k1]
                        .map(|k| dot(&query, k) * if before { 1.0 / root } else { ssmax });
                    let normalized = rms(&r, 1e-5);
                    let scaled = [0, 1].map(|j| {
                        normalized[j]
                            * if before {
                                scale * ssmax * WIDTH as f64
                            } else {
                                1.0
                            }
                    });
                    if order == super::ScoreNormOrder::Both {
                        let normalized = rms(&scaled, 1e-5);
                        [normalized[0], normalized[1]]
                    } else {
                        scaled
                    }
                }
            };
            let m = logits[0].max(logits[1]);
            let e = logits.map(|l| (l - m).exp());
            let p1 = e[1] / (e[0] + e[1]);
            let out = [
                v0.clone(),
                v0.iter()
                    .zip(&v1)
                    .map(|(a, b)| a + p1 * (b - a))
                    .collect::<Vector>(),
            ];
            for t in 0..2 {
                let context = if f.context {
                    rms(&out[t], 1e-5)
                } else {
                    out[t].clone()
                };
                let write = apply(values, at + 3 * SQUARE, WIDTH, &context);
                let branch = if f.write { rms(&write, 1e-5) } else { write };
                let (branch, residual) = if f.scaled {
                    (
                        rms(
                            &branch
                                .iter()
                                .map(|v| v * attention_gain)
                                .collect::<Vector>(),
                            1e-5,
                        ),
                        1.0,
                    )
                } else {
                    (branch, attention_gain)
                };
                let base = if f.skip { &n[t] } else { &x[t] };
                let sum: Vector = base
                    .iter()
                    .zip(&branch)
                    .map(|(x, b)| x + residual * b)
                    .collect();
                let mid = if f.sum { rms(&sum, 1e-5) } else { sum };
                let pre = apply(values, at + 4 * SQUARE, WIDTH, &mid);
                let act = rms(&pre.iter().map(|v| v.max(0.0)).collect::<Vector>(), 1e-5);
                let down = rms(&apply(values, at + 5 * SQUARE, WIDTH, &act), 1e-5);
                x[t] = mid
                    .iter()
                    .zip(&down)
                    .map(|(m, d)| m + ffn_gain * d)
                    .collect();
            }
        }
        let logits: Vector = table.iter().map(|row| dot(row, &x[1])).collect();
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = logits.iter().map(|l| (l - m).exp()).sum();
        total += sum.ln() + m - logits[label as usize];
    }
    total / batch.len() as f64
}
