//! Each kernel against a plain Rust function in binary64, the whole model against the binary64
//! reference of `model.rs` and central differences of its loss, and the first AdamW update. The
//! GPU tests are ignored by default: `cargo test --release -- --include-ignored`.

use crate::recipe::{NONE, Trainer};
use crate::{Result, Run, Then, warmed, wsd};
use crate::data::{self, Random, Row};
use crate::engine::{AdamW, Engine, line, matrix};
use crate::gpu::kernels::Kernels;
use crate::model::{self, P, Shape};
use kernite_cuda::{Buffer, Cuda};

fn sigma(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn rms(row: &[f64], eps: f64) -> f64 {
    (row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64 + eps).sqrt()
}

/// The plain functions, one for each kernel, element for element as the kernel's docstring says.
mod plain {
    use super::{rms, sigma};

    pub fn norm_rows(x: &[f64], cols: usize, eps: f64) -> Vec<f64> {
        x.chunks(cols).flat_map(|row| row.iter().map(move |v| v / rms(row, eps))).collect()
    }

    pub fn mm_nn(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
        (0..rows * cols).map(|e| (0..inner).map(|k| a[e / cols * inner + k] * b[k * cols + e % cols]).sum()).collect()
    }

    pub fn mm_nt(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
        (0..rows * cols).map(|e| (0..inner).map(|k| a[e / cols * inner + k] * b[e % cols * inner + k]).sum()).collect()
    }

    pub fn mm_tn(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
        (0..rows * cols).map(|e| (0..inner).map(|k| a[k * rows + e / cols] * b[k * cols + e % cols]).sum()).collect()
    }

    pub fn silu(x: &[f64]) -> Vec<f64> {
        x.iter().map(|&v| v * sigma(v)).collect()
    }

    pub fn silu_back(x: &[f64], dy: &[f64]) -> Vec<f64> {
        x.iter().zip(dy).map(|(&v, g)| g * sigma(v) * (1.0 + v * (1.0 - sigma(v)))).collect()
    }

    pub fn residual(x: &[f64], w: &[f64], cols: usize, gain: f64, eps: f64) -> Vec<f64> {
        let normed = norm_rows(w, cols, eps);
        x.iter().zip(normed).map(|(a, b)| a + gain * b).collect()
    }

    pub fn norm_back(x: &[f64], dy: &[f64], cols: usize, scale: f64, eps: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len());
        for (row, g) in x.chunks(cols).zip(dy.chunks(cols)) {
            let s = rms(row, eps);
            let cross = row.iter().zip(g).map(|(a, b)| a * b).sum::<f64>() / cols as f64 / (s * s);
            out.extend(row.iter().zip(g).map(|(v, g)| scale * (g - v * cross) / s));
        }
        out
    }

    pub fn add(x: &[f64], y: &[f64]) -> Vec<f64> {
        x.iter().zip(y).map(|(a, b)| a + b).collect()
    }

    fn softmax(z: &[f64]) -> Vec<f64> {
        let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = z.iter().map(|v| (v - top).exp()).sum();
        z.iter().map(|v| (v - top).exp() / total).collect()
    }

    pub fn xent(logits: &[f64], labels: &[u32], classes: usize, scale: f64) -> Vec<f64> {
        let mut out = Vec::new();
        for (z, &t) in logits.chunks(classes).zip(labels) {
            out.extend(softmax(z).iter().enumerate().map(|(q, p)| scale * (p - f64::from(q == t as usize))));
        }
        out
    }

    pub fn score(logits: &[f64], labels: &[u32], classes: usize) -> (Vec<f64>, Vec<u32>) {
        logits
            .chunks(classes)
            .zip(labels)
            .map(|(z, &t)| {
                let best = (0..classes).fold(0, |b, q| if z[q] > z[b] { q } else { b });
                (-softmax(z)[t as usize].ln(), u32::from(best == t as usize))
            })
            .unzip()
    }

    pub struct Adam {
        pub speed: f64,
        pub shrink: f64,
        pub root: f64,
        pub first: f64,
        pub beta2: f64,
        pub second: f64,
        pub epsilon: f64,
    }

    pub fn adamw(p: &[f64], m: &[f64], v: &[f64], g: &[f64], a: &Adam) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let m: Vec<f64> = m.iter().zip(g).map(|(m, g)| m + a.first * (g - m)).collect();
        let v: Vec<f64> = v.iter().zip(g).map(|(v, g)| v * a.beta2 + a.second * g * g).collect();
        let p = (0..p.len()).map(|i| p[i] * a.shrink - a.speed * m[i] / (v[i].sqrt() / a.root + a.epsilon)).collect();
        (p, m, v)
    }

    pub fn embed(tokens: &[u32], table: &[f64], cols: usize) -> Vec<f64> {
        tokens.iter().flat_map(|&q| table[q as usize * cols..(q as usize + 1) * cols].to_vec()).collect()
    }

    pub fn embed_grad(tokens: &[u32], dx: &[f64], classes: &[f64], cols: usize) -> Vec<f64> {
        let mut out = classes.to_vec();
        for (r, &q) in tokens.iter().enumerate() {
            for c in 0..cols {
                out[q as usize * cols + c] += dx[r * cols + c];
            }
        }
        out
    }

    pub fn angles(offsets: &[f64], base: &[f64], positions: usize) -> Vec<f64> {
        (0..positions).flat_map(|t| base.iter().zip(offsets).map(move |(b, o)| t as f64 * b * o.exp())).collect()
    }

    /// The partner of channel `i` of a head, and whether `i` is in the first half.
    fn partner(i: usize, bands: usize) -> (usize, bool) {
        ((i + bands) % (2 * bands), i < bands)
    }

    /// `turn` (`back = false`) and `turn_back` (`back = true`) by the angles `theta[t][j]`.
    pub fn turn(x: &[f64], theta: &[f64], positions: usize, heads: usize, bands: usize, back: bool) -> Vec<f64> {
        let width = 2 * bands;
        (0..x.len())
            .map(|e| {
                let (rh, i) = (e / width, e % width);
                let t = rh / heads % positions;
                let (other, low) = partner(i, bands);
                let angle = theta[t * bands + i % bands];
                let sign = if low != back { -1.0 } else { 1.0 };
                x[e] * angle.cos() + sign * x[rh * width + other] * angle.sin()
            })
            .collect()
    }

    pub fn scale_heads(
        x: &[f64],
        gains: &[f64],
        ssmax: &[f64],
        positions: usize,
        heads: usize,
        width: usize,
    ) -> Vec<f64> {
        (0..x.len()).map(|e| x[e] * gains[e / width % heads] * ssmax[e / width / heads % positions]).collect()
    }

    pub fn gain_terms(dy: &[f64], x: &[f64], ssmax: &[f64], positions: usize, heads: usize, width: usize) -> Vec<f64> {
        let mut out = vec![0.0; x.len() / width];
        for e in 0..x.len() {
            out[e / width] += dy[e] * x[e];
        }
        out.iter().enumerate().map(|(rh, v)| v * ssmax[rh / heads % positions]).collect()
    }

    pub fn offset_terms(
        dy: &[f64],
        y: &[f64],
        theta: &[f64],
        positions: usize,
        heads: usize,
        bands: usize,
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(y.len() / 2);
        for rh in 0..y.len() / (2 * bands) {
            let t = rh / heads % positions;
            for j in 0..bands {
                let (a, b) = (rh * 2 * bands + j, rh * 2 * bands + j + bands);
                out.push(theta[t * bands + j] * (dy[b] * y[a] - dy[a] * y[b]));
            }
        }
        out
    }

    pub fn column_sums(x: &[f64], rows: usize, cols: usize, chunk: usize) -> Vec<f64> {
        let mut out = vec![0.0; rows.div_ceil(chunk) * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[r / chunk * cols + c] += x[r * cols + c];
            }
        }
        out
    }

    /// The index of `p[s][h][t][u]` and of channel `i` of head `h` at row `s · positions + t`.
    fn at(s: usize, h: usize, t: usize, u: usize, positions: usize, heads: usize) -> usize {
        ((s * heads + h) * positions + t) * positions + u
    }

    fn row(s: usize, t: usize, h: usize, positions: usize, heads: usize, width: usize) -> usize {
        ((s * positions + t) * heads + h) * width
    }

    pub fn weights(q: &[f64], k: &[f64], seqs: usize, positions: usize, heads: usize, width: usize) -> Vec<f64> {
        let mut p = vec![0.0; seqs * heads * positions * positions];
        for s in 0..seqs {
            for h in 0..heads {
                for t in 0..positions {
                    let qr = row(s, t, h, positions, heads, width);
                    let scores: Vec<f64> = (0..=t)
                        .map(|u| {
                            let kr = row(s, u, h, positions, heads, width);
                            (0..width).map(|i| q[qr + i] * k[kr + i]).sum()
                        })
                        .collect();
                    for (u, w) in softmax(&scores).into_iter().enumerate() {
                        p[at(s, h, t, u, positions, heads)] = w;
                    }
                }
            }
        }
        p
    }

    /// `mix` (`transposed = false`) and `mix_t` (`transposed = true`).
    pub fn mix(
        p: &[f64],
        v: &[f64],
        seqs: usize,
        positions: usize,
        heads: usize,
        width: usize,
        transposed: bool,
    ) -> Vec<f64> {
        let mut out = vec![0.0; seqs * positions * heads * width];
        for s in 0..seqs {
            for h in 0..heads {
                for t in 0..positions {
                    for u in 0..positions {
                        let w = p[at(s, h, t, u, positions, heads)];
                        let (to, from) = if transposed { (u, t) } else { (t, u) };
                        let (o, f) = (row(s, to, h, positions, heads, width), row(s, from, h, positions, heads, width));
                        (0..width).for_each(|i| out[o + i] += w * v[f + i]);
                    }
                }
            }
        }
        out
    }

    pub fn weights_back(
        p: &[f64],
        dout: &[f64],
        v: &[f64],
        seqs: usize,
        positions: usize,
        heads: usize,
        width: usize,
    ) -> Vec<f64> {
        let mut ds = vec![0.0; p.len()];
        for s in 0..seqs {
            for h in 0..heads {
                for t in 0..positions {
                    let o = row(s, t, h, positions, heads, width);
                    let dp: Vec<f64> = (0..positions)
                        .map(|u| (0..width).map(|i| dout[o + i] * v[row(s, u, h, positions, heads, width) + i]).sum())
                        .collect();
                    let inner: f64 = (0..positions).map(|u| p[at(s, h, t, u, positions, heads)] * dp[u]).sum();
                    for (u, &d) in dp.iter().enumerate() {
                        let e = at(s, h, t, u, positions, heads);
                        ds[e] = p[e] * (d - inner);
                    }
                }
            }
        }
        ds
    }

    pub fn last_rows(x: &[f64], seqs: usize, positions: usize, cols: usize) -> Vec<f64> {
        (0..seqs).flat_map(|s| x[((s + 1) * positions - 1) * cols..(s + 1) * positions * cols].to_vec()).collect()
    }

    pub fn place_last(dy: &[f64], seqs: usize, positions: usize, cols: usize) -> Vec<f64> {
        let mut dx = vec![0.0; seqs * positions * cols];
        for s in 0..seqs {
            dx[((s + 1) * positions - 1) * cols..(s + 1) * positions * cols]
                .copy_from_slice(&dy[s * cols..(s + 1) * cols]);
        }
        dx
    }

    pub fn cap(g: &[f64]) -> Vec<f64> {
        let norm = g.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.0);
        g.iter().map(|x| x / norm).collect()
    }
}

/// A GPU, its kernels and a source of random inputs.
struct Bench {
    cuda: Cuda,
    k: Kernels,
    random: Random,
}

impl Bench {
    fn new() -> Result<Self> {
        let cuda = Cuda::new()?;
        let k = Kernels::load(&cuda)?;
        Ok(Self { cuda, k, random: Random(17) })
    }

    /// `n` values uniform in `(−scale, scale)`, rounded to FP32, as the GPU will see them.
    fn values(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| f64::from(((2.0 * self.random.unit() - 1.0) * scale) as f32)).collect()
    }

    fn up(&self, x: &[f64]) -> Result<Buffer<f32>> {
        Ok(self.cuda.upload(&x.iter().map(|&v| v as f32).collect::<Vec<_>>())?)
    }

    fn zeros(&self, n: usize) -> Result<Buffer<f32>> {
        Ok(self.cuda.alloc(n)?)
    }
}

/// Every element of `gpu` within `tolerance · max(1, |want|)` of `want`.
fn close(name: &str, gpu: &Buffer<f32>, want: &[f64], tolerance: f64) -> Result<()> {
    let got = gpu.read()?;
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let error = (f64::from(g) - w).abs();
        assert!(error <= tolerance * w.abs().max(1.0), "{name}[{i}]: GPU {g}, plain {w}");
    }
    Ok(())
}

/// The kernels shared with Capri-Micro v2, on shapes that leave partial blocks of threads.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn dense_kernels_match_plain_functions() -> Result<()> {
    let mut b = Bench::new()?;
    let (rows, inner, cols) = (37, 19, 23);
    let (x, y) = (b.values(rows * cols, 2.0), b.values(rows * cols, 2.0));
    let (gx, gy) = (b.up(&x)?, b.up(&y)?);
    let mut out = b.zeros(rows * cols)?;
    b.k.norm_rows(matrix(rows, cols), &gx, &mut out, rows, cols, 1e-5)?;
    close("norm_rows", &out, &plain::norm_rows(&x, cols, 1e-5), 1e-5)?;
    b.k.residual(matrix(rows, cols), &gx, &gy, &mut out, rows, cols, 0.3, 1e-5)?;
    close("residual", &out, &plain::residual(&x, &y, cols, 0.3, 1e-5), 1e-5)?;
    b.k.norm_back(matrix(rows, cols), &gx, &gy, &mut out, rows, cols, 0.7, 1e-5)?;
    close("norm_back", &out, &plain::norm_back(&x, &y, cols, 0.7, 1e-5), 1e-5)?;
    b.k.add(line(rows * cols), &gx, &gy, &mut out, rows * cols)?;
    close("add", &out, &plain::add(&x, &y), 1e-6)?;
    b.k.silu(line(rows * cols), &gx, &mut out, rows * cols)?;
    close("silu", &out, &plain::silu(&x), 1e-6)?;
    b.k.silu_back(line(rows * cols), &gx, &gy, &mut out, rows * cols)?;
    close("silu_back", &out, &plain::silu_back(&x, &y), 1e-6)?;
    let (a, m) = (b.values(rows * inner, 1.0), b.values(inner * cols, 1.0));
    let (ga, gm) = (b.up(&a)?, b.up(&m)?);
    b.k.mm_nn(matrix(rows, cols), &ga, &gm, &mut out, rows, inner, cols)?;
    close("mm_nn", &out, &plain::mm_nn(&a, &m, rows, inner, cols), 1e-5)?;
    b.k.mm_nt(matrix(rows, cols), &ga, &gm, &mut out, rows, inner, cols)?;
    close("mm_nt", &out, &plain::mm_nt(&a, &m, rows, inner, cols), 1e-5)?;
    let (at, bt) = (b.values(inner * rows, 1.0), b.values(inner * cols, 1.0));
    b.k.mm_tn(matrix(rows, cols), &b.up(&at)?, &b.up(&bt)?, &mut out, rows, inner, cols)?;
    close("mm_tn", &out, &plain::mm_tn(&at, &bt, rows, inner, cols), 1e-5)?;
    let classes = 13;
    let z = b.values(rows * classes, 6.0);
    let labels: Vec<u32> = (0..rows).map(|r| (r * 7 % classes) as u32).collect();
    let (gz, gl) = (b.up(&z)?, b.cuda.upload(&labels)?);
    let mut d = b.zeros(rows * classes)?;
    b.k.xent(matrix(rows, classes), &gz, &gl, &mut d, rows, classes, 0.25)?;
    close("xent", &d, &plain::xent(&z, &labels, classes, 0.25), 1e-5)?;
    let (mut losses, mut hits) = (b.zeros(rows)?, b.cuda.alloc::<u32>(rows)?);
    b.k.score(line(rows), &gz, &gl, &mut losses, &mut hits, rows, classes)?;
    let (want_loss, want_hits) = plain::score(&z, &labels, classes);
    close("score losses", &losses, &want_loss, 1e-5)?;
    assert_eq!(hits.read()?, want_hits, "score hits");
    let n = 300;
    let (p, mo, g) = (b.values(n, 1.0), b.values(n, 0.1), b.values(n, 0.1));
    let va: Vec<f64> = b.values(n, 0.01).iter().map(|v| v.abs()).collect();
    let adam =
        plain::Adam { speed: 0.003, shrink: 0.9997, root: 0.14, first: 0.1, beta2: 0.98, second: 0.02, epsilon: 1e-8 };
    let (mut gp, mut gmo, mut gva) = (b.up(&p)?, b.up(&mo)?, b.up(&va)?);
    b.k.adamw(line(n), &mut gp, &mut gmo, &mut gva, &b.up(&g)?, n, 0.003, 0.9997, 0.14, 0.1, 0.98, 0.02, 1e-8)?;
    let (wp, wm, wv) = plain::adamw(&p, &mo, &va, &g, &adam);
    close("adamw params", &gp, &wp, 1e-6)?;
    close("adamw moments", &gmo, &wm, 1e-6)?;
    close("adamw variances", &gva, &wv, 1e-6)?;
    Ok(())
}

/// The kernels of the table, LeRoPE, SSMax and the cap.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn table_and_position_kernels_match_plain_functions() -> Result<()> {
    let mut b = Bench::new()?;
    let (seqs, positions, heads, bands, vocab) = (7, 3, 3, 5, 11);
    let (width, rows) = (2 * bands, seqs * positions);
    let (cols, pairs) = (heads * width, rows * heads);
    let table = b.values(vocab * cols, 1.0);
    let tokens: Vec<u32> = (0..rows).map(|r| (r * 5 % vocab) as u32).collect();
    let (gtable, gtokens) = (b.up(&table)?, b.cuda.upload(&tokens)?);
    let mut x = b.zeros(rows * cols)?;
    b.k.embed(matrix(rows, cols), &gtokens, &gtable, &mut x, rows, vocab, cols)?;
    close("embed", &x, &plain::embed(&tokens, &table, cols), 0.0)?;
    let (dx, classes) = (b.values(rows * cols, 1.0), b.values(vocab * cols, 1.0));
    let mut d = b.zeros(vocab * cols)?;
    b.k.embed_grad(matrix(vocab, cols), &gtokens, &b.up(&dx)?, &b.up(&classes)?, &mut d, rows, vocab, cols)?;
    close("embed_grad", &d, &plain::embed_grad(&tokens, &dx, &classes, cols), 1e-6)?;
    let (offsets, base) = (b.values(bands, 0.5), b.values(bands, 1.0));
    let (mut theta, mut cos, mut sin) =
        (b.zeros(positions * bands)?, b.zeros(positions * bands)?, b.zeros(positions * bands)?);
    b.k.angles(
        matrix(positions, bands),
        &b.up(&offsets)?,
        &b.up(&base)?,
        &mut theta,
        &mut cos,
        &mut sin,
        positions,
        bands,
    )?;
    let angles = plain::angles(&offsets, &base, positions);
    close("angles θ", &theta, &angles, 1e-6)?;
    close("angles cos", &cos, &angles.iter().map(|a| a.cos()).collect::<Vec<_>>(), 1e-6)?;
    close("angles sin", &sin, &angles.iter().map(|a| a.sin()).collect::<Vec<_>>(), 1e-6)?;
    let angles: Vec<f64> = theta.read()?.iter().map(|&a| f64::from(a)).collect();
    let (xs, dy) = (b.values(rows * cols, 1.0), b.values(rows * cols, 1.0));
    let (gxs, gdy) = (b.up(&xs)?, b.up(&dy)?);
    let mut y = b.zeros(rows * cols)?;
    b.k.turn(matrix(pairs, width), &gxs, &cos, &sin, &mut y, pairs, positions, heads, bands)?;
    close("turn", &y, &plain::turn(&xs, &angles, positions, heads, bands, false), 1e-5)?;
    b.k.turn_back(matrix(pairs, width), &gdy, &cos, &sin, &mut y, pairs, positions, heads, bands)?;
    close("turn_back", &y, &plain::turn(&dy, &angles, positions, heads, bands, true), 1e-5)?;
    let (gains, ssmax) = (b.values(heads, 2.0), b.values(positions, 1.0));
    let (ggains, gssmax) = (b.up(&gains)?, b.up(&ssmax)?);
    b.k.scale_heads(matrix(pairs, width), &gxs, &ggains, &gssmax, &mut y, pairs, positions, heads, width)?;
    close("scale_heads", &y, &plain::scale_heads(&xs, &gains, &ssmax, positions, heads, width), 1e-6)?;
    let mut dg = b.zeros(pairs)?;
    b.k.gain_terms(line(pairs), &gdy, &gxs, &gssmax, &mut dg, pairs, positions, heads, width)?;
    close("gain_terms", &dg, &plain::gain_terms(&dy, &xs, &ssmax, positions, heads, width), 1e-5)?;
    let mut terms = b.zeros(pairs * bands)?;
    b.k.offset_terms(matrix(pairs, bands), &gdy, &gxs, &theta, &mut terms, pairs, positions, heads, bands)?;
    close("offset_terms", &terms, &plain::offset_terms(&dy, &xs, &angles, positions, heads, bands), 1e-5)?;
    for (rows, cols, chunk) in [(61, 5, 8), (61, 5, 61), (7, 3, 64)] {
        let xs = b.values(rows * cols, 1.0);
        let chunks = rows.div_ceil(chunk);
        let mut out = b.zeros(chunks * cols)?;
        b.k.column_sums(matrix(chunks, cols), &b.up(&xs)?, &mut out, rows, cols, chunk, chunks)?;
        close("column_sums", &out, &plain::column_sums(&xs, rows, cols, chunk), 1e-5)?;
    }
    for scale in [0.1, 3.0] {
        let g = b.values(bands, scale);
        let mut out = b.zeros(bands)?;
        b.k.cap(line(bands), &b.up(&g)?, &mut out, bands)?;
        close("cap", &out, &plain::cap(&g), 1e-6)?;
    }
    let mut last = b.zeros(seqs * cols)?;
    b.k.last_rows(matrix(seqs, cols), &gxs, &mut last, seqs, positions, cols)?;
    close("last_rows", &last, &plain::last_rows(&xs, seqs, positions, cols), 0.0)?;
    let dlast = b.values(seqs * cols, 1.0);
    b.k.place_last(matrix(rows, cols), &b.up(&dlast)?, &mut y, seqs, positions, cols)?;
    close("place_last", &y, &plain::place_last(&dlast, seqs, positions, cols), 0.0)?;
    Ok(())
}

/// The attention's kernels, forward and backward.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn attention_kernels_match_plain_functions() -> Result<()> {
    let mut b = Bench::new()?;
    let (seqs, positions, heads, width) = (5, 3, 3, 6);
    let (n, cells) = (seqs * positions * heads * width, seqs * heads * positions * positions);
    let (pairs, (q, k, v)) = (seqs * positions * heads, (b.values(n, 2.0), b.values(n, 2.0), b.values(n, 1.0)));
    let (gq, gk, gv) = (b.up(&q)?, b.up(&k)?, b.up(&v)?);
    let mut p = b.zeros(cells)?;
    b.k.weights(line(cells), &gq, &gk, &mut p, seqs, positions, heads, width)?;
    let want = plain::weights(&q, &k, seqs, positions, heads, width);
    close("weights", &p, &want, 1e-5)?;
    let pw: Vec<f64> = p.read()?.iter().map(|&x| f64::from(x)).collect();
    let mut out = b.zeros(n)?;
    b.k.mix(matrix(pairs, width), &p, &gv, &mut out, seqs, positions, heads, width)?;
    close("mix", &out, &plain::mix(&pw, &v, seqs, positions, heads, width, false), 1e-5)?;
    b.k.mix_t(matrix(pairs, width), &p, &gv, &mut out, seqs, positions, heads, width)?;
    close("mix_t", &out, &plain::mix(&pw, &v, seqs, positions, heads, width, true), 1e-5)?;
    let dout = b.values(n, 1.0);
    let mut ds = b.zeros(cells)?;
    b.k.weights_back(line(cells), &p, &b.up(&dout)?, &gv, &mut ds, seqs, positions, heads, width)?;
    close("weights_back", &ds, &plain::weights_back(&pw, &dout, &v, seqs, positions, heads, width), 1e-5)?;
    Ok(())
}

/// A small shape with nonzero LeRoPE offsets and gains away from 1.
fn small() -> (Shape, Vec<f32>) {
    let shape = Shape::new(16, 2, 16, 2);
    let mut weights = data::initial(11, shape);
    let mut random = Random(5);
    for (i, w) in weights[shape.gains()..].iter_mut().enumerate() {
        *w = if i < shape.layers * shape.heads { 0.5 + 1.5 * random.unit() as f32 } else { random.unit() as f32 - 0.5 };
    }
    (shape, weights)
}

const ROWS: [Row; 5] = [[7, 7, 1, 2], [0, 9, 3, 3], [6, 3, 2, 4], [96, 95, 50, 0], [5, 1, 5, 10]];

/// The GPU's logits match the binary64 reference, and its gradient matches central differences of
/// the binary64 loss along a direction in the table, in each matrix of each block, in the SSMax
/// gains and in the LeRoPE offsets.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_matches_the_binary64_reference() -> Result<()> {
    let (shape, weights) = small();
    let mut engine = Engine::new(&Cuda::new()?, shape, &weights, ROWS.len())?;
    engine.forward(&ROWS)?;
    let w: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
    let expected = ROWS.iter().flat_map(|&[a, b, c, _]| model::logits(&w, shape, &[a, b, c]));
    for (actual, expected) in engine.read_logits(ROWS.len())?.into_iter().zip(expected) {
        let error = (f64::from(actual) - expected).abs();
        assert!(error < 1e-4 * expected.abs().max(1.0), "logit {actual} versus {expected}");
    }
    engine.backward(ROWS.len())?;
    let grad = engine.gradient()?;
    let table = 0..P * shape.width;
    let mut groups = vec![table];
    for l in 0..shape.layers {
        for (at, end) in [(shape.q(l), shape.k(l)), (shape.k(l), shape.v(l)), (shape.v(l), shape.out(l))] {
            groups.push(at..end);
        }
        groups.extend([
            shape.out(l)..shape.up(l),
            shape.up(l)..shape.down(l),
            shape.down(l)..shape.down(l) + shape.width * shape.ffn,
        ]);
    }
    groups.extend([shape.gains()..shape.offsets(), shape.offsets()..shape.parameters()]);
    for group in groups {
        let (mut plus, mut minus, mut analytic) = (w.clone(), w.clone(), 0.0);
        let h = 1e-6;
        for i in group.clone() {
            let direction = (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0;
            plus[i] += h * direction;
            minus[i] -= h * direction;
            analytic += f64::from(grad[i]) * direction;
        }
        let numerical = (model::loss(&plus, shape, &ROWS) - model::loss(&minus, shape, &ROWS)) / (2.0 * h);
        eprintln!("weights {group:?}: GPU {analytic:.6e}, binary64 {numerical:.6e}");
        assert!(
            (analytic - numerical).abs() < 1e-3 * numerical.abs().max(1.0),
            "weights {group:?}: GPU {analytic}, binary64 {numerical}"
        );
    }
    Ok(())
}

/// The first update moves each weight by the rate against its gradient's sign, after the decay of
/// the table and the matrices; the offsets' gradient is capped first, which keeps its sign.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn first_update_is_a_sign_step() -> Result<()> {
    let (shape, weights) = small();
    let mut engine = Engine::new(&Cuda::new()?, shape, &weights, ROWS.len())?;
    engine.forward(&ROWS)?;
    engine.backward(ROWS.len())?;
    let grad = engine.gradient()?;
    let (rate, decay) = (1e-3, 0.1);
    engine.update(AdamW { decay, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 }, rate)?;
    let after = engine.weights()?;
    for i in 0..weights.len() {
        let shrink = if i < shape.gains() { 1.0 - rate * decay } else { 1.0 };
        let g = f64::from(grad[i]);
        let step = if g.abs() > 1e-4 { rate * g.signum() } else { continue };
        let want = f64::from(weights[i]) * shrink - step;
        assert!((f64::from(after[i]) - want).abs() < 1e-6, "weight {i}: {} versus {want}", after[i]);
    }
    Ok(())
}

/// A longer run has the schedule's rates, and the peak rate in the updates put in its middle.
#[test]
fn a_longer_run_waits_at_the_peak() {
    let run = |longer| Run {
        seed: 0,
        batch: 1,
        updates: 1000 + longer,
        longer,
        warmup: None,
        rate: 1.0,
        decay: 0.0,
        decay_until: 0,
        then: Then::Nothing,
        fewer: None,
        order: 4,
        from: 0,
        trainer: Trainer::Recipe,
    };
    let (plain, longer) = (run(0), run(300));
    for step in 1..=1000 {
        assert_eq!(plain.peak(step), wsd(step, 1000));
        assert_eq!(longer.peak(if step <= 500 { step } else { step + 300 }), wsd(step, 1000));
    }
    assert!((500..=800).all(|step| longer.peak(step) == 1.0));
}

/// After the update named, a batch asks its first windows alone, the same that it drew without that.
#[test]
fn fewer_windows_are_the_first_of_the_batch() {
    let run = |fewer| Run {
        seed: 4,
        batch: 8,
        updates: 1000,
        longer: 0,
        warmup: None,
        rate: 1.0,
        decay: 0.0,
        decay_until: 0,
        then: Then::Nothing,
        fewer,
        order: 4,
        from: 0,
        trainer: Trainer::Recipe,
    };
    let example = |i: usize| ([i as u32; 3], [NONE, NONE, i as u32]);
    let (tokens, targets, _) = run(None).windows(1000, example, 248, 4);
    let (same, asked, _) = run(Some((250, 3))).windows(1000, example, 248, 4);
    assert_eq!(tokens, same);
    for (at, (&all, &fewer)) in targets.iter().zip(&asked).enumerate() {
        let (update, window) = (at / 24, at % 8);
        assert_eq!(fewer, if update < 2 || window < 3 { all } else { NONE }, "{at}");
    }
}

/// A warmup of its own moves the ramp alone: from its end the rate is that of the schedule.
#[test]
fn a_warmup_of_its_own_changes_the_ramp_alone() {
    assert!((1..=2000).all(|step| warmed(step, 2000, 20) == wsd(step, 2000)));
    assert_eq!(warmed(50, 2000, 200), 0.25);
    assert!((200..=2000).all(|step| warmed(step, 2000, 200) == wsd(step, 2000)));
}
