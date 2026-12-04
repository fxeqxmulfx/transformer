//! A per-row radius bound from exact block Jacobians, in place of the products of norms of
//! `radius.rs`.
//!
//! In a row, every first-order error is a linear image of a few source vectors, each with a
//! norm bound: the errors `δr_a`, `δr_b` of the operand rows; for each layer the weight errors
//! as the forward pass sees them, `δUpᵀx` and `δDownᵀn`, and as the backward pass sees them,
//! `δUp·du` and `δDown·dd`; and the readout's error at the last cotangent. The images are
//! products of the row's exact matrices: `Up`, `Down`, the ReLU mask, the Jacobian
//! `(I − yyᵀ/n)/σ` of each normalization, the exact curvature of each normalization against
//! its cotangent, and `RᵀSR` of the softmax. The bound of a gradient block is the sum over the
//! sources of the norm of its image times the source's bound. Only the triangle inequality over
//! sources and over the two factors of each outer-product gradient is lost.

use crate::certify::{self, Cert};
use crate::model::{EPS, SHAPE, VOCAB, rows as normalized};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

thread_local! {
    /// Dense multiply-adds of this thread: in products, and in norm bounds.
    static OPS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Multiply-adds over all calls of `gradient_radii`: rows, products, norm bounds.
pub static COUNT: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

fn count(n: usize) {
    OPS.with(|c| c.set((c.get().0 + n as u64, c.get().1)));
}

#[derive(Clone)]
struct Mat {
    r: usize,
    c: usize,
    a: Vec<f64>,
}

impl Mat {
    fn zeros(r: usize, c: usize) -> Mat {
        Mat { r, c, a: vec![0.0; r * c] }
    }
    fn eye(n: usize) -> Mat {
        let mut m = Mat::zeros(n, n);
        (0..n).for_each(|i| m.a[i * n + i] = 1.0);
        m
    }
    /// The matrix of `v ↦ Σ_j a[i][j] v_j` from a row-major slice.
    fn from(r: usize, c: usize, a: &[f64]) -> Mat {
        Mat { r, c, a: a.to_vec() }
    }
    fn t(&self) -> Mat {
        let mut m = Mat::zeros(self.c, self.r);
        for i in 0..self.r {
            for j in 0..self.c {
                m.a[j * self.r + i] = self.a[i * self.c + j];
            }
        }
        m
    }
    fn mul(&self, o: &Mat) -> Mat {
        assert_eq!(self.c, o.r);
        count(self.r * self.c * o.c);
        let mut m = Mat::zeros(self.r, o.c);
        for i in 0..self.r {
            for k in 0..self.c {
                let x = self.a[i * self.c + k];
                if x != 0.0 {
                    let (row, src) = (&mut m.a[i * o.c..(i + 1) * o.c], &o.a[k * o.c..(k + 1) * o.c]);
                    row.iter_mut().zip(src).for_each(|(y, s)| *y += x * s);
                }
            }
        }
        m
    }
    fn add(&self, o: &Mat) -> Mat {
        Mat { r: self.r, c: self.c, a: self.a.iter().zip(&o.a).map(|(x, y)| x + y).collect() }
    }
    fn scale(&self, k: f64) -> Mat {
        Mat { r: self.r, c: self.c, a: self.a.iter().map(|x| x * k).collect() }
    }
    /// Rows `i` with `keep[i]` false set to zero: the ReLU mask applied on the left.
    fn mask(&self, keep: &[bool]) -> Mat {
        let mut m = self.clone();
        (0..self.r).filter(|&i| !keep[i]).for_each(|i| m.a[i * self.c..(i + 1) * self.c].fill(0.0));
        m
    }
    fn apply(&self, v: &[f64]) -> Vec<f64> {
        count(self.r * self.c);
        (0..self.r).map(|i| self.a[i * self.c..(i + 1) * self.c].iter().zip(v).map(|(x, y)| x * y).sum()).collect()
    }
    /// An upper bound on the largest singular value: with `M = AᵀA` scaled by `f₀ = ‖M‖_F` and
    /// squared five times, each square rescaled by its Frobenius norm `f_j`,
    /// `λ_max(M) ≤ f₀ Π f_j^{1/2^j}`. It exceeds the norm by at most the factor `c^{1/64}`.
    fn norm(&self) -> f64 {
        let before = OPS.with(|c| c.get().0);
        let s = self.bound();
        OPS.with(|c| c.set((before, c.get().1 + c.get().0 - before)));
        s
    }
    fn bound(&self) -> f64 {
        let mut m = self.t().mul(self);
        let frob = |m: &Mat| m.a.iter().map(|v| v * v).sum::<f64>().sqrt();
        let f0 = frob(&m);
        if f0 == 0.0 {
            return 0.0;
        }
        m = m.scale(1.0 / f0);
        let mut log = f0.ln();
        for j in 1..=5 {
            m = m.mul(&m);
            let f = frob(&m);
            if f == 0.0 {
                return 0.0;
            }
            m = m.scale(1.0 / f);
            log += f.ln() / f64::powi(2.0, j);
        }
        (0.5 * log).exp()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn rms(v: &[f64]) -> f64 {
    (EPS + dot(v, v) / v.len() as f64).sqrt()
}

/// The Jacobian `(I − yyᵀ/n)/σ` of `s ↦ s/σ(s)` at `s = σy`.
fn jacobian(y: &[f64], sigma: f64) -> Mat {
    let n = y.len();
    let mut m = Mat::eye(n);
    for i in 0..n {
        for j in 0..n {
            m.a[i * n + j] = (m.a[i * n + j] - y[i] * y[j] / n as f64) / sigma;
        }
    }
    m
}

/// The derivative in `s` of `J(s)v`, at `s = σy`:
/// `(−vyᵀ − yvᵀ − (y·v)I + 3(y·v)yyᵀ/n)/(nσ²)`.
fn curvature(y: &[f64], sigma: f64, v: &[f64]) -> Mat {
    let n = y.len();
    let nf = n as f64;
    let yv = dot(y, v);
    let mut m = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let e = -v[i] * y[j] - y[i] * v[j] + 3.0 * yv * y[i] * y[j] / nf - if i == j { yv } else { 0.0 };
            m.a[i * n + j] = e / (nf * sigma * sigma);
        }
    }
    m
}

/// The pair rotation `v ↦ (−v₁, v₀)` on each channel pair that feeds the second operand.
fn rotation(n: usize) -> Mat {
    let mut m = Mat::zeros(n, n);
    for k in 0..n / 2 {
        m.a[(2 * k) * n + 2 * k + 1] = -1.0;
        m.a[(2 * k + 1) * n + 2 * k] = 1.0;
    }
    m
}

struct Context {
    r: Vec<f64>,
    rho: Vec<f64>,
    up: Vec<Mat>,
    down: Vec<Mat>,
    r_up: Vec<f64>,
    r_down: Vec<f64>,
    /// Certified norms (`certify.rs`) in place of the repeated squarings of `Mat::norm`.
    certify: bool,
    /// With `certify`, also the certificates for the kernel (`export_certified`); otherwise only
    /// the certified norms, which need no rounded `W`.
    keep_certs: bool,
}

/// For checking the kernel benchmark in parts (`BOUND_DEBUG`): the readout source's bound, `ζ_q`,
/// the row norms of `SR`, the sources' bounds and their row coefficients `coef_row[q][source]`.
type Debug = (f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec<f64>>);

/// A layer's ReLU mask, `J_t`, `gJ_τ`, the curvatures of `t` and `τ`, the norms of `x`, `n`, `dd`
/// and `du`, and what the four matrices are made of.
type LayerInputs = (Vec<bool>, [Mat; 4], [f64; 4], LayerVectors);

/// What a layer's four matrices are made of: `n`, `y`, the cotangents `dn` and `dy`, and `1/t`,
/// `1/τ`.
type LayerVectors = ([Vec<f64>; 4], [f64; 2]);

/// What one row of the bound starts from, for the kernel benchmark (`export`): the softmax, the
/// residuals, the last stream norm, and for each layer the ReLU mask, `J_t`, `gJ_τ`, the two
/// curvatures and the norms of `x`, `n`, `dd` and `du`.
struct Inputs {
    p: Vec<f64>,
    res: Vec<f64>,
    nx: f64,
    layers: Vec<LayerInputs>,
    debug: Debug,
    certs: Certs,
}

/// With certified norms, what the kernel checks them against: for each source its norm
/// certificates in the order the kernel needs them, and the bounds on the rows of `R̄ fx`,
/// where `R̄ = R − 1pᵀR` and `SR = diag(p) R̄`; and the bounds on the rows of `R̄`.
#[derive(Default)]
struct Certs {
    norms: Vec<Vec<Cert>>,
    rows: Vec<Vec<u64>>,
    rbar: Vec<u64>,
    /// The largest residual of a certificate for the digits of these matrices, as a share of its
    /// tolerance; the rest is room for the kernel's own rounding.
    worst: f64,
}

/// One row's contributions: the radii of the gradients of the matrices, and of the cotangents
/// of the normalized table rows; also the row's cotangents of the normalized rows and its inputs.
fn row_bound(cx: &Context, (a, b, y): (usize, usize, usize)) -> (Vec<f64>, Vec<f64>, Vec<f64>, Inputs) {
    let (width, hidden, depth, g) = (SHAPE.width, SHAPE.hidden, SHAPE.depth, SHAPE.gain());
    let row = |q: usize| &cx.r[q * width..(q + 1) * width];
    let rot = rotation(width);
    // Sources: 0 = δr_a, 1 = δr_b, then per layer eU, eD, fU, fD, and last the readout.
    let sources = 2 + 4 * depth + 1;
    let (e_up, e_down, f_up, f_down, readout) =
        (|l: usize| 2 + 4 * l, |l: usize| 3 + 4 * l, |l: usize| 4 + 4 * l, |l: usize| 5 + 4 * l, sources - 1);
    // Norms, each certified and recorded at its place in the kernel's order if `cx.certify`: for
    // each layer `fx` and `fn`, then the last `fx`, then from the last layer `bd` and `bu`, then
    // the last `bx`.
    let mut slotted: Vec<Vec<(usize, Cert)>> = (0..sources).map(|_| vec![]).collect();
    let mut worst = 0f64;
    let mut norm = |m: &Mat, src: usize, slot: usize| -> f64 {
        if !cx.certify {
            return m.norm();
        }
        assert_eq!(m.r, m.c);
        if !cx.keep_certs {
            return certify::certified_norm(&m.a, m.r);
        }
        let c = certify::certify(&m.a, m.r);
        let v = c.value();
        worst = worst.max(certify::residual_share(&m.a, &c));
        slotted[src].push((slot, c));
        v
    };
    let (fwd_slot, ro_slot) = (|l: usize, k: usize| 2 * l + k, 2 * depth);
    let (bwd_slot, end_slot) = (|l: usize, k: usize| 2 * depth + 1 + 2 * (depth - 1 - l) + k, 4 * depth + 1);
    let mut x: Vec<f64> = (0..width).map(|i| row(a)[i]).collect();
    let rb = rot.apply(row(b));
    x.iter_mut().zip(&rb).for_each(|(x, v)| *x += v);
    let mut fx: Vec<Option<Mat>> = vec![None; sources];
    fx[0] = Some(Mat::eye(width));
    fx[1] = Some(rot.clone());
    struct Layer {
        x: Vec<f64>,
        keep: Vec<bool>,
        n: Vec<f64>,
        t: f64,
        yv: Vec<f64>,
        tau: f64,
        jt: Mat,
        jtau: Mat,
        fx: Vec<Option<Mat>>,
        fh: Vec<Option<Mat>>,
        fn_: Vec<Option<Mat>>,
        fd: Vec<Option<Mat>>,
    }
    let mut layers = vec![];
    for l in 0..depth {
        let u = cx.up[l].t().apply(&x);
        let keep: Vec<bool> = u.iter().map(|&v| v > 0.0).collect();
        let h: Vec<f64> = u.iter().map(|&v| v.max(0.0)).collect();
        let t = rms(&h);
        let n: Vec<f64> = h.iter().map(|v| v / t).collect();
        let d = cx.down[l].t().apply(&n);
        let tau = rms(&d);
        let yv: Vec<f64> = d.iter().map(|v| v / tau).collect();
        let (jt, jtau) = (jacobian(&n, t), jacobian(&yv, tau));
        let mut fh: Vec<Option<Mat>> = fx.iter().map(|m| m.as_ref().map(|m| cx.up[l].t().mul(m).mask(&keep))).collect();
        fh[e_up(l)] = Some(Mat::eye(hidden).mask(&keep));
        let fn_: Vec<Option<Mat>> = fh.iter().map(|m| m.as_ref().map(|m| jt.mul(m))).collect();
        let mut fd: Vec<Option<Mat>> = fn_.iter().map(|m| m.as_ref().map(|m| cx.down[l].t().mul(m))).collect();
        fd[e_down(l)] = Some(Mat::eye(width));
        let next: Vec<Option<Mat>> = (0..sources)
            .map(|s| match (&fx[s], &fd[s]) {
                (Some(p), Some(q)) => Some(p.add(&jtau.mul(q).scale(g))),
                (None, Some(q)) => Some(jtau.mul(q).scale(g)),
                (p, None) => p.clone(),
            })
            .collect();
        layers.push(Layer { x: x.clone(), keep, n, t, yv, tau, jt, jtau, fx: fx.clone(), fh, fn_, fd });
        x.iter_mut().zip(&d).for_each(|(x, d)| *x += g * d / tau);
        fx = next;
    }
    // The readout: z = Rx, p = softmax z, res = p − e_y, S = diag p − ppᵀ.
    let z: Vec<f64> = (0..VOCAB).map(|q| dot(&x, row(q))).collect();
    let peak = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - peak).exp()).collect();
    let sum: f64 = e.iter().sum();
    let p: Vec<f64> = e.iter().map(|v| v / sum).collect();
    let res: Vec<f64> = (0..VOCAB).map(|q| p[q] - if q == y { 1.0 } else { 0.0 }).collect();
    let rm = Mat::from(VOCAB, width, &cx.r);
    let mut s = Mat::zeros(VOCAB, VOCAB);
    for q in 0..VOCAB {
        for k in 0..VOCAB {
            s.a[q * VOCAB + k] = if q == k { p[q] } else { 0.0 } - p[q] * p[k];
        }
    }
    let rts = rm.t().mul(&s);
    let k_mat = rts.mul(&rm);
    let nx = l2(&x);
    // Coefficient norms by target: the matrices, then the normalized table rows.
    let mut coef_up = vec![vec![0.0; sources]; depth];
    let mut coef_down = vec![vec![0.0; sources]; depth];
    let mut coef_row = vec![vec![0.0; sources]; VOCAB];
    let mut zeta_row = vec![0.0; VOCAB];
    let sr_mat = s.mul(&rm);
    let mut certs = Certs::default();
    let fx_norm: Vec<f64> = (0..sources).map(|src| fx[src].as_ref().map_or(0.0, |m| norm(m, src, ro_slot))).collect();
    if cx.certify {
        // `SR = diag(p) R̄` with `R̄ = R − 1vᵀ` and `v = pᵀR`: the kernel bounds the rows of `R̄ fx`.
        let v: Vec<f64> = (0..width).map(|j| (0..VOCAB).map(|q| p[q] * rm.a[q * width + j]).sum()).collect();
        let rbar = Mat { r: VOCAB, c: width, a: rm.a.iter().enumerate().map(|(i, x)| x - v[i % width]).collect() };
        let rbar_row = |q: usize| &rbar.a[q * width..(q + 1) * width];
        certs.rows = vec![vec![]; sources];
        for src in 0..sources {
            if let Some(m) = &fx[src] {
                let z = rbar.mul(m);
                for q in 0..VOCAB {
                    let bound = certify::row_bound(&z.a[q * width..(q + 1) * width], l2(rbar_row(q)) * fx_norm[src]);
                    certs.rows[src].push(bound);
                    let rowq = p[q] * bound as f64 / 2f64.powi(certify::F);
                    coef_row[q][src] += nx * rowq + res[q].abs() * fx_norm[src];
                }
            }
        }
        certs.rbar = (0..VOCAB).map(|q| certify::row_bound(rbar_row(q), 1.0)).collect();
    } else {
        let srx: Vec<Option<Mat>> = fx.iter().map(|m| m.as_ref().map(|m| sr_mat.mul(m))).collect();
        for q in 0..VOCAB {
            for src in 0..sources {
                if let Some(sr) = &srx[src] {
                    let rowq = l2(&sr.a[q * sr.c..(q + 1) * sr.c]);
                    coef_row[q][src] += nx * rowq + res[q].abs() * fx_norm[src];
                }
            }
        }
    }
    for q in 0..VOCAB {
        zeta_row[q] = nx * nx * (0..VOCAB).map(|k| s.a[q * VOCAB + k].abs() * cx.rho[k]).sum::<f64>();
    }
    let ro_bound: f64 = if cx.certify {
        (0..VOCAB).map(|q| (p[q] * certs.rbar[q] as f64 / 2f64.powi(certify::F) * nx + res[q].abs()) * cx.rho[q]).sum()
    } else {
        (0..VOCAB).map(|q| (l2(&rts.t().a[q * width..(q + 1) * width]) * nx + res[q].abs()) * cx.rho[q]).sum()
    };
    // Backward.
    let mut dx = rm.t().apply(&res);
    let mut bx: Vec<Option<Mat>> = fx.iter().map(|m| m.as_ref().map(|m| k_mat.mul(m))).collect();
    bx[readout] = Some(Mat::eye(width));
    let mut bounds = vec![0.0; sources];
    let mut inputs: Vec<Option<LayerInputs>> = (0..depth).map(|_| None).collect();
    for l in (0..depth).rev() {
        let ly = &layers[l];
        let dy: Vec<f64> = dx.iter().map(|v| g * v).collect();
        let dd = ly.jtau.apply(&dy);
        let dn = cx.down[l].apply(&dd);
        let dh = ly.jt.apply(&dn);
        let du: Vec<f64> = dh.iter().zip(&ly.keep).map(|(v, &k)| if k { *v } else { 0.0 }).collect();
        let (qtau, qt) = (curvature(&ly.yv, ly.tau, &dy), curvature(&ly.n, ly.t, &dn));
        let bd: Vec<Option<Mat>> = (0..sources)
            .map(|src| match (&bx[src], &ly.fd[src]) {
                (Some(p), Some(q)) => Some(ly.jtau.mul(&p.scale(g)).add(&qtau.mul(q))),
                (Some(p), None) => Some(ly.jtau.mul(&p.scale(g))),
                (None, Some(q)) => Some(qtau.mul(q)),
                (None, None) => None,
            })
            .collect();
        let mut bn: Vec<Option<Mat>> = bd.iter().map(|m| m.as_ref().map(|m| cx.down[l].mul(m))).collect();
        bn[f_down(l)] = Some(Mat::eye(hidden));
        let bu: Vec<Option<Mat>> = (0..sources)
            .map(|src| match (&bn[src], &ly.fh[src]) {
                (Some(p), Some(q)) => Some(ly.jt.mul(p).add(&qt.mul(q)).mask(&ly.keep)),
                (Some(p), None) => Some(ly.jt.mul(p).mask(&ly.keep)),
                (None, Some(q)) => Some(qt.mul(q).mask(&ly.keep)),
                (None, None) => None,
            })
            .collect();
        let (nn, ndd, nxl, ndu) = (l2(&ly.n), l2(&dd), l2(&ly.x), l2(&du));
        let vectors = ([ly.n.clone(), ly.yv.clone(), dn.clone(), dy.clone()], [1.0 / ly.t, 1.0 / ly.tau]);
        inputs[l] = Some((
            ly.keep.clone(),
            [ly.jt.clone(), ly.jtau.scale(g), qt.clone(), qtau.clone()],
            [nxl, nn, ndd, ndu],
            vectors,
        ));
        for src in 0..sources {
            let fwd_n = ly.fn_[src].as_ref().map_or(0.0, |m| norm(m, src, fwd_slot(l, 1)));
            let bwd_d = bd[src].as_ref().map_or(0.0, |m| norm(m, src, bwd_slot(l, 0)));
            coef_down[l][src] += fwd_n * ndd + nn * bwd_d;
            let fwd_x = ly.fx[src].as_ref().map_or(0.0, |m| norm(m, src, fwd_slot(l, 0)));
            let bwd_u = bu[src].as_ref().map_or(0.0, |m| norm(m, src, bwd_slot(l, 1)));
            coef_up[l][src] += fwd_x * ndu + nxl * bwd_u;
        }
        bounds[e_up(l)] = cx.r_up[l] * nxl;
        bounds[e_down(l)] = cx.r_down[l] * nn;
        bounds[f_up(l)] = cx.r_up[l] * ndu;
        bounds[f_down(l)] = cx.r_down[l] * ndd;
        bx = (0..sources)
            .map(|src| match (&bx[src], &bu[src]) {
                (Some(p), Some(q)) => Some(p.add(&cx.up[l].mul(q))),
                (Some(p), None) => Some(p.clone()),
                (None, Some(q)) => Some(cx.up[l].mul(q)),
                (None, None) => None,
            })
            .collect();
        bx[f_up(l)] = Some(bx[f_up(l)].as_ref().map_or(Mat::eye(width), |m| m.add(&Mat::eye(width))));
        let up_du = cx.up[l].apply(&du);
        dx.iter_mut().zip(&up_du).for_each(|(x, v)| *x += v);
    }
    bounds[0] = cx.rho[a];
    bounds[1] = cx.rho[b];
    bounds[readout] = ro_bound;
    // The operands' cotangents: dx₀ to r_a, Rotᵀdx₀ to r_b.
    for src in 0..sources {
        let back = bx[src].as_ref().map_or(0.0, |m| norm(m, src, end_slot));
        coef_row[a][src] += back;
        coef_row[b][src] += back;
    }
    certs.norms = slotted
        .into_iter()
        .map(|mut v| {
            v.sort_by_key(|(slot, _)| *slot);
            v.into_iter().map(|(_, c)| c).collect()
        })
        .collect();
    certs.worst = worst;
    let matrices: Vec<f64> = (0..2 * depth)
        .map(|k| {
            let coef = if k % 2 == 0 { &coef_up[k / 2] } else { &coef_down[k / 2] };
            coef.iter().zip(&bounds).map(|(c, b)| c * b).sum()
        })
        .collect();
    let rows: Vec<f64> =
        (0..VOCAB).map(|q| coef_row[q].iter().zip(&bounds).map(|(c, b)| c * b).sum::<f64>() + zeta_row[q]).collect();
    // The row's exact cotangents of the normalized rows, for the table normalization's curvature.
    let mut gr = vec![0.0; VOCAB * width];
    for q in 0..VOCAB {
        (0..width).for_each(|i| gr[q * width + i] += res[q] * x[i]);
    }
    let rdx = rot.t().apply(&dx);
    for i in 0..width {
        gr[a * width + i] += dx[i];
        gr[b * width + i] += rdx[i];
    }
    let res = res.iter().map(|v| v.abs()).collect();
    let rn = (0..VOCAB).map(|q| l2(&sr_mat.a[q * width..(q + 1) * width])).collect();
    let debug = (ro_bound, zeta_row, rn, bounds, coef_row);
    let layers = inputs.into_iter().map(Option::unwrap).collect();
    (matrices, rows, gr, Inputs { p, res, nx, layers, debug, certs })
}

/// The context of the bound: normalized rows, their radii, the matrices and their radii; and the
/// scales of the table rows.
fn context(w: &[f64], radius: &[f64], certify: bool, keep_certs: bool) -> (Context, Vec<f64>) {
    let (width, hidden, depth) = (SHAPE.width, SHAPE.hidden, SHAPE.depth);
    let sigma: Vec<f64> = (0..VOCAB).map(|q| rms(&w[q * width..(q + 1) * width])).collect();
    let cx = Context {
        rho: (0..VOCAB).map(|q| radius[q] / sigma[q]).collect(),
        up: (0..depth).map(|l| Mat::from(width, hidden, &w[SHAPE.up(l)..SHAPE.down(l)])).collect(),
        down: (0..depth).map(|l| Mat::from(hidden, width, &w[SHAPE.down(l)..SHAPE.down(l) + width * hidden])).collect(),
        r_up: (0..depth).map(|l| radius[VOCAB + 2 * l]).collect(),
        r_down: (0..depth).map(|l| radius[VOCAB + 2 * l + 1]).collect(),
        r: normalized(SHAPE, w),
        certify,
        keep_certs,
    };
    (cx, sigma)
}

/// Writes the first `count` rows of `batch` for the kernel benchmark `scripts/CapriMicroBound`,
/// as little-endian 64-bit words. A signed value `x` is the digit `round(x 2^f) + 2^e`, an
/// unsigned one `round(x 2^f)`. Header `e, f, slot, count`; per layer `Up`, `Upᵀ`, `Down`,
/// `Downᵀ` and the two radii; the readout rows `R`, `Rᵀ`, the identity, the rotation and the
/// radii `ρ`; then per row `a`, `b`, `‖x‖`, the softmax, `|p − e_y|`, per layer the mask,
/// `J_t`, `gJ_τ`, the two curvatures and four norms; and the row's 8 + 97 contributions. With
/// `BOUND_DEBUG` set to a path, it also writes row 0's intermediates there (`Debug`).
pub fn export(
    w: &[f64],
    radius: &[f64],
    batch: &[(usize, usize, usize)],
    count: usize,
    path: &str,
) -> std::io::Result<()> {
    let (e, f, slot) = (56u32, 32u32, 128u64);
    let (cx, _) = context(w, radius, false, false);
    let mut out: Vec<u64> = vec![e as u64, f as u64, slot, count as u64];
    let signed = |out: &mut Vec<u64>, x: f64| {
        let d = (x * 2f64.powi(f as i32)).round() as i128 + (1i128 << e);
        assert!(d >= 0 && d < 1i128 << (e + 1), "{x} does not fit");
        out.push(d as u64);
    };
    let unsigned = |out: &mut Vec<u64>, x: f64| {
        assert!((0.0..2f64.powi(63 - f as i32)).contains(&x), "{x} does not fit");
        out.push((x * 2f64.powi(f as i32)).round() as u64);
    };
    let matrix = |out: &mut Vec<u64>, m: &Mat| m.a.iter().for_each(|&x| signed(out, x));
    for l in 0..SHAPE.depth {
        for m in [&cx.up[l], &cx.up[l].t(), &cx.down[l], &cx.down[l].t()] {
            matrix(&mut out, m);
        }
        unsigned(&mut out, cx.r_up[l]);
        unsigned(&mut out, cx.r_down[l]);
    }
    let rm = Mat::from(VOCAB, SHAPE.width, &cx.r);
    for m in [&rm, &rm.t(), &Mat::eye(SHAPE.width), &rotation(SHAPE.width)] {
        matrix(&mut out, m);
    }
    cx.rho.iter().for_each(|&x| unsigned(&mut out, x));
    for &row in &batch[..count] {
        let (matrices, rows, _, inputs) = row_bound(&cx, row);
        out.extend([row.0 as u64, row.1 as u64]);
        unsigned(&mut out, inputs.nx);
        inputs.p.iter().for_each(|&x| signed(&mut out, x));
        inputs.res.iter().for_each(|&x| unsigned(&mut out, x));
        for (keep, mats, norms, _) in &inputs.layers {
            out.extend(keep.iter().map(|&k| k as u64));
            mats.iter().for_each(|m| matrix(&mut out, m));
            norms.iter().for_each(|&x| unsigned(&mut out, x));
        }
        matrices.iter().chain(&rows).for_each(|&x| unsigned(&mut out, x));
    }
    if let Ok(debug) = std::env::var("BOUND_DEBUG") {
        let (_, _, _, inputs) = row_bound(&cx, batch[0]);
        let (ro, zeta, rn, bounds, coef) = inputs.debug;
        let mut d = vec![];
        unsigned(&mut d, ro);
        zeta.iter().chain(&rn).chain(&bounds).for_each(|&x| unsigned(&mut d, x));
        (0..bounds.len()).for_each(|s| (0..VOCAB).for_each(|q| unsigned(&mut d, coef[q][s])));
        std::fs::write(debug, d.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    std::fs::write(path, out.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
}

/// Writes the first `count` rows of `batch` for the second version of the kernel benchmark
/// (`scripts/CapriMicroBound/Kron.lean`), with certified norms. The words as in `export`, except:
/// per layer only `Up`, `Down` and the radii; after `R` only `ρ` and the gain `g`. Each row has
/// its inputs as in `export`, except that each layer gives `n`, `y`, `dn`, `dy`, `1/t` and `1/τ`
/// in place of its four matrices, which the kernel computes; then the row bounds of `R̄`, then for each source its norm
/// certificates (count, then the words of each, `Cert::words`) and its row bounds of
/// `R̄ fx` (count, then the bounds), then the 8 + 97 contributions computed with all of these.
pub fn export_certified(
    w: &[f64],
    radius: &[f64],
    batch: &[(usize, usize, usize)],
    count: usize,
    path: &str,
) -> std::io::Result<()> {
    let (e, f, slot) = (56u32, certify::F as u32, 128u64);
    let (cx, _) = context(w, radius, true, true);
    let mut out: Vec<u64> = vec![e as u64, f as u64, slot, count as u64];
    let signed = |out: &mut Vec<u64>, x: f64| {
        let d = (x * 2f64.powi(f as i32)).round() as i128 + (1i128 << e);
        assert!(d >= 0 && d < 1i128 << (e + 1), "{x} does not fit");
        out.push(d as u64);
    };
    let unsigned = |out: &mut Vec<u64>, x: f64| {
        assert!((0.0..2f64.powi(63 - f as i32)).contains(&x), "{x} does not fit");
        out.push((x * 2f64.powi(f as i32)).round() as u64);
    };
    let matrix = |out: &mut Vec<u64>, m: &Mat| m.a.iter().for_each(|&x| signed(out, x));
    for l in 0..SHAPE.depth {
        matrix(&mut out, &cx.up[l]);
        matrix(&mut out, &cx.down[l]);
        unsigned(&mut out, cx.r_up[l]);
        unsigned(&mut out, cx.r_down[l]);
    }
    matrix(&mut out, &Mat::from(VOCAB, SHAPE.width, &cx.r));
    cx.rho.iter().for_each(|&x| unsigned(&mut out, x));
    unsigned(&mut out, SHAPE.gain());
    let (mut cert_count, mut cert_words, mut worst) = (0, 0, 0f64);
    for &row in &batch[..count] {
        let (matrices, rows, _, inputs) = row_bound(&cx, row);
        worst = worst.max(inputs.certs.worst);
        out.extend([row.0 as u64, row.1 as u64]);
        unsigned(&mut out, inputs.nx);
        inputs.p.iter().for_each(|&x| signed(&mut out, x));
        inputs.res.iter().for_each(|&x| unsigned(&mut out, x));
        for (keep, _, norms, (vectors, scales)) in &inputs.layers {
            out.extend(keep.iter().map(|&k| k as u64));
            vectors.iter().flatten().for_each(|&x| signed(&mut out, x));
            scales.iter().for_each(|&x| unsigned(&mut out, x));
            norms.iter().for_each(|&x| unsigned(&mut out, x));
        }
        out.extend(&inputs.certs.rbar);
        for (norms, bounds) in inputs.certs.norms.iter().zip(&inputs.certs.rows) {
            out.push(norms.len() as u64);
            for c in norms {
                let words = c.words();
                cert_words += words.len();
                out.extend(words);
            }
            cert_count += norms.len();
            out.push(bounds.len() as u64);
            out.extend(bounds);
        }
        matrices.iter().chain(&rows).for_each(|&x| unsigned(&mut out, x));
    }
    eprintln!(
        "{} words, {cert_count} norm certificates in {cert_words} words, largest residual {worst:.4} of its tolerance",
        out.len()
    );
    std::fs::write(path, out.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
}

/// The radii of each group's summed gradient over `batch` when each group may be off by
/// `radius[group]`, to first order, from exact block Jacobians.
pub fn gradient_radii(w: &[f64], radius: &[f64], batch: &[(usize, usize, usize)]) -> Vec<f64> {
    let (width, depth) = (SHAPE.width, SHAPE.depth);
    let (cx, sigma) = context(w, radius, std::env::var("CERTIFIED").is_ok(), false);
    let next = AtomicUsize::new(0);
    let total = Mutex::new((vec![0.0; 2 * depth], vec![0.0; VOCAB], vec![0.0; VOCAB * width]));
    let threads = std::thread::available_parallelism().map_or(8, |t| t.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut mine = (vec![0.0; 2 * depth], vec![0.0; VOCAB], vec![0.0; VOCAB * width]);
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= batch.len() {
                        break;
                    }
                    let (m, q, gr, _) = row_bound(&cx, batch[k]);
                    mine.0.iter_mut().zip(&m).for_each(|(a, b)| *a += b);
                    mine.1.iter_mut().zip(&q).for_each(|(a, b)| *a += b);
                    mine.2.iter_mut().zip(&gr).for_each(|(a, b)| *a += b);
                }
                let (products, norms) = OPS.with(|c| c.replace((0, 0)));
                COUNT[1].fetch_add(products, Ordering::Relaxed);
                COUNT[2].fetch_add(norms, Ordering::Relaxed);
                let mut all = total.lock().unwrap();
                all.0.iter_mut().zip(&mine.0).for_each(|(a, b)| *a += b);
                all.1.iter_mut().zip(&mine.1).for_each(|(a, b)| *a += b);
                all.2.iter_mut().zip(&mine.2).for_each(|(a, b)| *a += b);
            });
        }
    });
    COUNT[0].fetch_add(batch.len() as u64, Ordering::Relaxed);
    let (matrices, rows, gr) = total.into_inner().unwrap();
    let mut out = vec![0.0; VOCAB + 2 * depth];
    // The raw table gradient is J_q gr_q: its error is J_q δgr_q + (curvature at gr_q) δE_q.
    for q in 0..VOCAB {
        let rq = &cx.r[q * width..(q + 1) * width];
        let j = jacobian(rq, sigma[q]);
        let c = curvature(rq, sigma[q], &gr[q * width..(q + 1) * width]);
        out[q] = j.norm() * rows[q] + c.norm() * radius[q];
    }
    out[VOCAB..].copy_from_slice(&matrices);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{gradient, label};
    use crate::radius::{group, groups};

    /// The norm lies between the singular value power iteration finds and `16^{1/64}` above it.
    #[test]
    fn norm_brackets_the_largest_singular_value() {
        for seed in 0..20u64 {
            let a = Mat {
                r: 16,
                c: 16,
                a: (0..256).map(|i| (((i as u64 + 3) * (seed + 11) * 2654435761) % 1000) as f64 - 499.5).collect(),
            };
            let mut x = vec![1.0; 16];
            let mut s = 0.0;
            for _ in 0..2000 {
                let z = a.t().apply(&a.apply(&x));
                s = (l2(&z) / l2(&x)).sqrt();
                let n = l2(&z);
                x = z.iter().map(|v| v / n).collect();
            }
            let bound = a.norm();
            assert!(bound >= s * (1.0 - 1e-12) && bound <= s * 16f64.powf(1.0 / 64.0), "{seed}: {bound} vs {s}");
        }
    }
    #[test]
    fn curvature_is_the_derivative_of_the_jacobian() {
        let s: Vec<f64> = (0..16).map(|i| (i as f64 * 0.7).sin() + 0.1).collect();
        let v: Vec<f64> = (0..16).map(|i| (i as f64 * 1.3).cos()).collect();
        let dir: Vec<f64> = (0..16).map(|i| ((i * 5) % 7) as f64 - 3.0).collect();
        let at = |s: &[f64]| {
            let sigma = rms(s);
            let y: Vec<f64> = s.iter().map(|x| x / sigma).collect();
            jacobian(&y, sigma).apply(&v)
        };
        let h = 1e-6;
        let up: Vec<f64> = s.iter().zip(&dir).map(|(a, b)| a + h * b).collect();
        let down: Vec<f64> = s.iter().zip(&dir).map(|(a, b)| a - h * b).collect();
        let sigma = rms(&s);
        let y: Vec<f64> = s.iter().map(|x| x / sigma).collect();
        let exact = curvature(&y, sigma, &v).apply(&dir);
        let (fu, fd) = (at(&up), at(&down));
        for i in 0..16 {
            assert!(((fu[i] - fd[i]) / (2.0 * h) - exact[i]).abs() < 1e-6, "{i}");
        }
    }

    /// To first order no perturbation within the radii moves a group's gradient further than
    /// its radius; and the bound stays below the products of norms of `radius.rs`.
    #[test]
    fn radii_bound_the_gradient_change() {
        let w = crate::data::initial(11);
        let batch: Vec<_> =
            (0..64).map(|k| (k % VOCAB, 1 + (k * 7) % (VOCAB - 1))).map(|(a, b)| (a, b, label(a, b))).collect();
        let radius: Vec<f64> = (0..groups()).map(|b| 1.0 + (b % 5) as f64).collect();
        let bound = gradient_radii(&w, &radius, &batch);
        let (coarse, _) = crate::radius::gradient_radii(&w, &radius, &batch);
        assert!(bound.iter().zip(&coarse).all(|(a, b)| a <= b), "{bound:?} {coarse:?}");
        let (_, g0) = gradient(&w, &batch, 1, false);
        let eps = 1e-8;
        let mut worst = 0f64;
        for trial in 0..20u64 {
            let mut dir: Vec<f64> =
                (0..w.len()).map(|i| (((i as u64 + 1) * (trial + 7) * 2654435761) % 1000) as f64 - 499.5).collect();
            let mut norms = vec![0.0; groups()];
            dir.iter().enumerate().for_each(|(i, v)| norms[group(i)] += v * v);
            dir.iter_mut().enumerate().for_each(|(i, v)| *v *= eps * radius[group(i)] / norms[group(i)].sqrt());
            let x: Vec<f64> = w.iter().zip(&dir).map(|(a, b)| a + b).collect();
            let (_, g1) = gradient(&x, &batch, 1, false);
            let mut moved = vec![0.0; groups()];
            (0..w.len()).for_each(|i| moved[group(i)] += (g1[i] - g0[i]).powi(2));
            for b in 0..groups() {
                let actual = moved[b].sqrt() * batch.len() as f64;
                worst = worst.max(actual / (eps * bound[b]));
                assert!(actual <= 1.05 * eps * bound[b], "group {b}: {actual} > {}", eps * bound[b]);
            }
        }
        eprintln!("largest share of a bound reached: {worst:.3e}");
    }
}
