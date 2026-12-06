//! The mask-675 capri-norm model of `src/Transformer/Rotate90/CapriMicro/CapriNorm.lean`, in f64.
//!
//! Rows `r_q = RMSNorm(E_q)` feed the input `x = r_a + J r_b` with `J(u, v) = (-v, u)` on each
//! channel pair. Each block adds `g · RMSNorm(Down · RMSNorm(ReLU(Up · x)))` with
//! `g = 1/√(2D)`, and the logit of `q` is `⟨x, r_q⟩`. Every RMSNorm has epsilon `1e-5`.

pub const VOCAB: usize = 97;
pub const EPS: f64 = 1e-5;

/// Shape and flat weight layout: the embedding by token and channel, then for each layer
/// `Up[channel][inner]` and `Down[inner][channel]`.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub vocab: usize,
    pub width: usize,
    pub hidden: usize,
    pub depth: usize,
}

impl Shape {
    pub fn len(&self) -> usize {
        self.vocab * self.width + 2 * self.depth * self.width * self.hidden
    }
    pub fn up(&self, layer: usize) -> usize {
        self.vocab * self.width + 2 * layer * self.width * self.hidden
    }
    pub fn down(&self, layer: usize) -> usize {
        self.up(layer) + self.width * self.hidden
    }
    pub fn gain(&self) -> f64 {
        1.0 / (2.0 * self.depth as f64).sqrt()
    }
}

/// The modular quotient `a / b` modulo 97 for `b ≠ 0`.
pub fn label(a: usize, b: usize) -> usize {
    let mut inv = 1usize;
    let (mut base, mut exp) = (b % VOCAB, VOCAB - 2);
    while exp > 0 {
        if exp & 1 == 1 {
            inv = inv * base % VOCAB;
        }
        base = base * base % VOCAB;
        exp >>= 1;
    }
    a * inv % VOCAB
}

fn rms(v: &[f64]) -> f64 {
    (EPS + v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

/// `dv` for `y = v / σ(v)` given `dy`.
fn rms_back(v: &[f64], sigma: f64, dy: &[f64], dv: &mut [f64]) {
    let n = v.len() as f64;
    let dot: f64 = v.iter().zip(dy).map(|(a, b)| a * b).sum();
    let c = dot / (n * sigma * sigma * sigma);
    for k in 0..v.len() {
        dv[k] += dy[k] / sigma - v[k] * c;
    }
}

/// The normalized rows of all tokens.
pub fn rows(shape: Shape, w: &[f64]) -> Vec<f64> {
    let width = shape.width;
    let mut r = vec![0.0; shape.vocab * width];
    for q in 0..shape.vocab {
        let e = &w[q * width..(q + 1) * width];
        let s = rms(e);
        for i in 0..width {
            r[q * width + i] = e[i] / s;
        }
    }
    r
}

struct Tape {
    xs: Vec<Vec<f64>>,
    us: Vec<Vec<f64>>,
    hs: Vec<Vec<f64>>,
    ts: Vec<f64>,
    ns: Vec<Vec<f64>>,
    ds: Vec<Vec<f64>>,
    taus: Vec<f64>,
}

fn forward_tape(shape: Shape, w: &[f64], r: &[f64], a: usize, b: usize) -> (Vec<f64>, Tape) {
    let (width, hidden, g) = (shape.width, shape.hidden, shape.gain());
    let mut x = vec![0.0; width];
    for k in 0..width / 2 {
        let (b0, b1) = (r[b * width + 2 * k], r[b * width + 2 * k + 1]);
        x[2 * k] = r[a * width + 2 * k] - b1;
        x[2 * k + 1] = r[a * width + 2 * k + 1] + b0;
    }
    let mut tape = Tape { xs: vec![], us: vec![], hs: vec![], ts: vec![], ns: vec![], ds: vec![], taus: vec![] };
    for l in 0..shape.depth {
        let (up, down) = (&w[shape.up(l)..shape.down(l)], &w[shape.down(l)..shape.down(l) + width * hidden]);
        let mut u = vec![0.0; hidden];
        for i in 0..width {
            for j in 0..hidden {
                u[j] += x[i] * up[i * hidden + j];
            }
        }
        let h: Vec<f64> = u.iter().map(|&v| v.max(0.0)).collect();
        let t = rms(&h);
        let n: Vec<f64> = h.iter().map(|v| v / t).collect();
        let mut d = vec![0.0; width];
        for j in 0..hidden {
            for i in 0..width {
                d[i] += n[j] * down[j * width + i];
            }
        }
        let tau = rms(&d);
        tape.xs.push(x.clone());
        for i in 0..width {
            x[i] += g * d[i] / tau;
        }
        tape.us.push(u);
        tape.hs.push(h);
        tape.ts.push(t);
        tape.ns.push(n);
        tape.ds.push(d);
        tape.taus.push(tau);
    }
    (x, tape)
}

/// The logits of the pair `(a, b)`.
pub fn logits(shape: Shape, w: &[f64], r: &[f64], a: usize, b: usize) -> Vec<f64> {
    let (x, _) = forward_tape(shape, w, r, a, b);
    (0..shape.vocab).map(|q| (0..shape.width).map(|i| x[i] * r[q * shape.width + i]).sum()).collect()
}

/// Cross-entropy of `(a, b)`; adds its gradient in `w` to `gw` and in the rows to `gr`.
pub fn backward(
    shape: Shape,
    w: &[f64],
    r: &[f64],
    (a, b, y): (usize, usize, usize),
    gw: &mut [f64],
    gr: &mut [f64],
) -> f64 {
    let (width, hidden, g) = (shape.width, shape.hidden, shape.gain());
    let (x, tape) = forward_tape(shape, w, r, a, b);
    let z: Vec<f64> = (0..shape.vocab).map(|q| (0..width).map(|i| x[i] * r[q * width + i]).sum()).collect();
    let zmax = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = z.iter().map(|v| (v - zmax).exp()).sum();
    let loss = sum.ln() + zmax - z[y];
    let mut dx = vec![0.0; width];
    for q in 0..shape.vocab {
        let dz = (z[q] - zmax).exp() / sum - if q == y { 1.0 } else { 0.0 };
        for i in 0..width {
            dx[i] += dz * r[q * width + i];
            gr[q * width + i] += dz * x[i];
        }
    }
    for l in (0..shape.depth).rev() {
        let (up_at, down_at) = (shape.up(l), shape.down(l));
        let dm: Vec<f64> = dx.iter().map(|v| g * v).collect();
        let mut dd = vec![0.0; width];
        rms_back(&tape.ds[l], tape.taus[l], &dm, &mut dd);
        let mut dn = vec![0.0; hidden];
        for j in 0..hidden {
            for i in 0..width {
                gw[down_at + j * width + i] += tape.ns[l][j] * dd[i];
                dn[j] += dd[i] * w[down_at + j * width + i];
            }
        }
        let mut dh = vec![0.0; hidden];
        rms_back(&tape.hs[l], tape.ts[l], &dn, &mut dh);
        for j in 0..hidden {
            if tape.us[l][j] <= 0.0 {
                dh[j] = 0.0;
            }
        }
        for i in 0..width {
            for j in 0..hidden {
                gw[up_at + i * hidden + j] += tape.xs[l][i] * dh[j];
                dx[i] += dh[j] * w[up_at + i * hidden + j];
            }
        }
    }
    for k in 0..width / 2 {
        gr[a * width + 2 * k] += dx[2 * k];
        gr[a * width + 2 * k + 1] += dx[2 * k + 1];
        gr[b * width + 2 * k] += dx[2 * k + 1];
        gr[b * width + 2 * k + 1] -= dx[2 * k];
    }
    loss
}

/// Adds the gradient through the row normalization: from `gr` to the embedding part of `gw`.
pub fn rows_back(shape: Shape, w: &[f64], gr: &[f64], gw: &mut [f64]) {
    let width = shape.width;
    for q in 0..shape.vocab {
        let e = &w[q * width..(q + 1) * width];
        rms_back(e, rms(e), &gr[q * width..(q + 1) * width], &mut gw[q * width..(q + 1) * width]);
    }
}

/// The smallest margin `z_y − max_{q ≠ y} z_q` over all 9,312 equations, and how many are positive.
pub fn margin(shape: Shape, w: &[f64]) -> (f64, usize) {
    let r = rows(shape, w);
    let (mut least, mut correct) = (f64::INFINITY, 0);
    for a in 0..VOCAB {
        for b in 1..VOCAB {
            let z = logits(shape, w, &r, a, b);
            let y = label(a, b);
            let other = (0..VOCAB).filter(|&q| q != y).map(|q| z[q]).fold(f64::NEG_INFINITY, f64::max);
            let m = z[y] - other;
            least = least.min(m);
            if m > 0.0 {
                correct += 1;
            }
        }
    }
    (least, correct)
}

/// Margins with given normalized rows `r` in place of `rows(shape, w)`.
pub fn margin_with_rows(shape: Shape, w: &[f64], r: &[f64]) -> (f64, usize) {
    let (mut least, mut correct) = (f64::INFINITY, 0);
    for a in 0..VOCAB {
        for b in 1..VOCAB {
            let z = logits(shape, w, r, a, b);
            let y = label(a, b);
            let other = (0..VOCAB).filter(|&q| q != y).map(|q| z[q]).fold(f64::NEG_INFINITY, f64::max);
            let m = z[y] - other;
            least = least.min(m);
            if m > 0.0 {
                correct += 1;
            }
        }
    }
    (least, correct)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loss(shape: Shape, w: &[f64], a: usize, b: usize) -> f64 {
        let r = rows(shape, w);
        let (mut gw, mut gr) = (vec![0.0; w.len()], vec![0.0; r.len()]);
        backward(shape, w, &r, (a, b, label(a, b)), &mut gw, &mut gr)
    }

    #[test]
    fn labels_divide() {
        for a in 0..VOCAB {
            for b in 1..VOCAB {
                assert_eq!(label(a, b) * b % VOCAB, a);
            }
        }
    }

    #[test]
    fn gradient_matches_central_differences() {
        let shape = Shape { vocab: VOCAB, width: 4, hidden: 4, depth: 2 };
        let mut state = 7u64;
        let w: Vec<f64> = (0..shape.len()).map(|_| crate::random::normal(&mut state)).collect();
        let r = rows(shape, &w);
        let (mut gw, mut gr) = (vec![0.0; w.len()], vec![0.0; r.len()]);
        backward(shape, &w, &r, (5, 3, label(5, 3)), &mut gw, &mut gr);
        rows_back(shape, &w, &gr, &mut gw);
        let h = 1e-6;
        for k in (0..w.len()).step_by(7) {
            let (mut wp, mut wm) = (w.clone(), w.clone());
            wp[k] += h;
            wm[k] -= h;
            let fd = (loss(shape, &wp, 5, 3) - loss(shape, &wm, 5, 3)) / (2.0 * h);
            assert!((fd - gw[k]).abs() < 1e-6 * (1.0 + fd.abs()), "coordinate {k}: {fd} vs {}", gw[k]);
        }
    }
}
