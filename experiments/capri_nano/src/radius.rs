//! First-order growth of a provable error radius along a run: Euclidean radii of
//! channel vectors, Frobenius radii of weights, `m` and `sqrt v`, one per token
//! row of the table and one per FFN matrix.

use crate::data::*;
use crate::model::*;
use crate::train::*;

fn l2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Largest singular value of a row-major square matrix, by power iteration.
fn opnorm(a: &[f64], d: usize) -> f64 {
    let mut x = vec![1.0; d];
    let mut s = 0.0;
    for _ in 0..60 {
        let mut y = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                y[j] += x[i] * a[i * d + j];
            }
        }
        let mut z = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                z[i] += a[i * d + j] * y[j];
            }
        }
        s = l2(&z).sqrt() / l2(&x).sqrt();
        let k = 1.0 / l2(&z);
        x = z.iter().map(|v| v * k).collect();
    }
    s
}

#[derive(Clone)]
pub struct Radii {
    pub w: Vec<f64>,
    pub m: Vec<f64>,
    pub s: Vec<f64>,
    /// Per-coordinate radii of `m` and `√v`, when the update pairs each coordinate with its own
    /// denominator; empty for the radii of `cert`.
    pub pm: Vec<f64>,
    pub ps: Vec<f64>,
}

pub struct Report {
    pub log2: f64,
    pub dmin: f64,
    pub forward: f64,
    /// The Euclidean norm of the mean-gradient radii over that of the weight radii.
    pub lipschitz: f64,
}

impl Radii {
    pub fn new(blocks: usize) -> Self {
        Radii { w: vec![1.0; blocks], m: vec![0.0; blocks], s: vec![0.0; blocks], pm: vec![], ps: vec![] }
    }
    /// Advance the radii over the update `r` is about to make, then make it.
    pub fn step(&mut self, r: &mut Run) -> Report {
        let (d, depth, gain) = (r.model.d, r.model.depth, r.model.gain);
        let w = r.w.clone();
        let rows = r.step_rows();
        let dn = d as f64;
        let sq = dn.sqrt();
        let row = |q: usize| &w[q * d..(q + 1) * d];
        let op: Vec<f64> = (0..depth).map(|l| opnorm(&w[P * d + l * d * d..P * d + (l + 1) * d * d], d)).collect();
        let emax = self.w[..P].iter().fold(0f64, |a, &b| a.max(b));
        let mut dmax = 0f64;
        for q in 0..P {
            for t in 0..q {
                dmax = dmax.max(row(q).iter().zip(row(t)).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt());
            }
        }
        let mut g = vec![0.0; P + depth];
        let coordinate = !self.pm.is_empty();
        // The layers' per-coordinate gradient radii: rn |tv_j| + |n_i| rt [y_j > 0] for each row.
        let mut rho = vec![0.0; if coordinate { w.len() } else { 0 }];
        let mut worst_forward = 0f64;
        let s = r.trace();
        for (k, rw) in rows.iter().enumerate() {
            let (a, b, t) = (rw[0] as usize, rw[1] as usize, rw[2] as usize);
            let mut rx = self.w[a] + self.w[b];
            let start = rx;
            let (mut rxs, mut rns, mut rps, mut rys) = (vec![], vec![], vec![], vec![]);
            for l in 0..depth {
                let n = &s.n[(l * BATCH + k) * d..][..d];
                let (ii, ib) = (s.inv_in[l * BATCH + k], s.inv_br[l * BATCH + k]);
                let rn = rx * ii;
                let rp = op[l] * rn + self.w[P + l] * l2(n);
                let ry = rp * ib;
                rxs.push(rx);
                rns.push(rn);
                rps.push(rp);
                rys.push(ry);
                rx = rn + gain * ry;
            }
            worst_forward = worst_forward.max(rx / start);
            let h = &s.h[k * d..][..d];
            let rh = rx * s.inv_h[k];
            let res = &s.r[k * Q..][..P];
            let zeta = 2.0 * emax * l2(h) + dmax * rh;
            let pi = -res[t];
            let mut u = vec![0.0; d];
            for q in 0..P {
                let e = res[q].abs();
                g[q] += if q == t { pi * zeta * l2(h) + e * rh } else { e * 2.0 * zeta * l2(h) + e * rh };
                for i in 0..d {
                    u[i] += res[q] * w[q * d + i];
                }
            }
            let mut ru = 2.0 * pi * zeta * dmax + 2.0 * pi * emax;
            let back = |y: &[f64], v: &mut [f64], inv: f64, ry: f64, rx: f64, rv: f64| -> f64 {
                let nv = l2(v);
                let m: f64 = y.iter().zip(v.iter()).map(|(a, b)| a * b).sum::<f64>() / dn;
                for (v, y) in v.iter_mut().zip(y) {
                    *v = inv * (*v - y * m);
                }
                (rv + 2.0 * ry * nv * l2(y) / dn) * inv + l2(v) * rx * inv / sq
            };
            ru = back(h, &mut u, s.inv_h[k], rh, rx, ru);
            for l in (0..depth).rev() {
                let n = &s.n[(l * BATCH + k) * d..][..d];
                let y = &s.y[(l * BATCH + k) * d..][..d];
                let (ii, ib) = (s.inv_in[l * BATCH + k], s.inv_br[l * BATCH + k]);
                let mut tv: Vec<f64> = (0..d).map(|j| if y[j] > 0.0 { gain * u[j] } else { 0.0 }).collect();
                let rt = back(y, &mut tv, ib, rys[l], rps[l], gain * ru);
                g[P + l] += rns[l] * l2(&tv) + l2(n) * rt;
                if coordinate {
                    let base = P * d + l * d * d;
                    for i in 0..d {
                        for j in 0..d {
                            rho[base + i * d + j] +=
                                rns[l] * tv[j].abs() + if y[j] > 0.0 { n[i].abs() * rt } else { 0.0 };
                        }
                    }
                }
                let m = &w[P * d + l * d * d..];
                for i in 0..d {
                    u[i] += (0..d).map(|j| m[i * d + j] * tv[j]).sum::<f64>();
                }
                let rdn = ru + op[l] * rt + self.w[P + l] * l2(&tv);
                ru = back(n, &mut u, ii, rns[l], rxs[l], rdn);
            }
            g[a] += ru;
            g[b] += ru;
        }
        let k = 1.0 / rows.len() as f64;
        let lipschitz =
            (g.iter().map(|x| (x * k).powi(2)).sum::<f64>() / self.w.iter().map(|x| x * x).sum::<f64>()).sqrt();
        let (lr, c1, c2, cfg) = r.last();
        let mut dmin_all = f64::MAX;
        let before = self.w.iter().fold(0f64, |a, &b| a.max(b));
        if coordinate {
            for b in 0..P + depth {
                let (range, wd) = if b < P {
                    (b * d..(b + 1) * d, cfg.wde)
                } else {
                    (P * d + (b - P) * d * d..P * d + (b - P + 1) * d * d, cfg.wdf)
                };
                let mut sum = 0.0;
                for i in range {
                    let rg = if b < P { g[b] } else { rho[i] } * k;
                    self.pm[i] = cfg.b1 * self.pm[i] + (1.0 - cfg.b1) * rg;
                    self.ps[i] = (cfg.b2 * self.ps[i] * self.ps[i] + (1.0 - cfg.b2) * rg * rg).sqrt();
                    let den = (r.v[i] / c2).sqrt() + cfg.eps;
                    dmin_all = dmin_all.min(den);
                    let dir = (r.m[i] / c1).abs() / den;
                    sum += (lr * (self.pm[i] / c1 + dir * self.ps[i] / c2.sqrt()) / den).powi(2);
                }
                self.w[b] = (1.0 - lr * wd) * self.w[b] + sum.sqrt();
            }
            if std::env::var("BINDING").is_ok() {
                let (arg, _) =
                    self.w.iter().enumerate().fold((0, 0f64), |(i, m), (j, &v)| if v > m { (j, v) } else { (i, m) });
                let table = self.w[..P].iter().fold(0f64, |a, &b| a.max(b));
                let layers: Vec<String> = self.w[P..].iter().map(|v| format!("{:.1}", (v / table).log2())).collect();
                eprintln!(
                    "t={} binding={} layers/table log2 {:?}",
                    r.t,
                    if arg < P { "table".to_string() } else { format!("layer{}", arg - P) },
                    layers
                );
            }
            let after = self.w.iter().fold(0f64, |a, &b| a.max(b));
            for v in self.w.iter_mut().chain(&mut self.pm).chain(&mut self.ps) {
                *v /= after;
            }
            return Report { log2: (after / before).log2(), dmin: dmin_all, forward: worst_forward, lipschitz };
        }
        for b in 0..P + depth {
            let (range, wd) = if b < P {
                (b * d..(b + 1) * d, cfg.wde)
            } else {
                (P * d + (b - P) * d * d..P * d + (b - P + 1) * d * d, cfg.wdf)
            };
            let gb = g[b] * k;
            self.m[b] = cfg.b1 * self.m[b] + (1.0 - cfg.b1) * gb;
            self.s[b] = (cfg.b2 * self.s[b] * self.s[b] + (1.0 - cfg.b2) * gb * gb).sqrt();
            let (mut dm, mut dir) = (f64::MAX, 0f64);
            for i in range {
                let den = (r.v[i] / c2).sqrt() + cfg.eps;
                dm = dm.min(den);
                dir = dir.max((r.m[i] / c1).abs() / den);
            }
            dmin_all = dmin_all.min(dm);
            self.w[b] = (1.0 - lr * wd) * self.w[b] + lr * (self.m[b] / c1 + dir * self.s[b] / c2.sqrt()) / dm;
        }
        let after = self.w.iter().fold(0f64, |a, &b| a.max(b));
        // Keep the radii near one; only their growth matters.
        for v in self.w.iter_mut().chain(&mut self.m).chain(&mut self.s) {
            *v /= after;
        }
        Report { log2: (after / before).log2(), dmin: dmin_all, forward: worst_forward, lipschitz }
    }
}

pub fn report(c: &Cfg, every: usize, coordinate: bool) {
    let mut r = Run::new(c);
    let mut radii = Radii::new(P + c.depth);
    if coordinate {
        let n = crate::model::Model::new(c.d, c.depth).size();
        (radii.pm, radii.ps) = (vec![0.0; n], vec![0.0; n]);
    }
    let mut total = 0.0;
    let mut loss = 9.0;
    for t in 1..=c.budget {
        let rep = radii.step(&mut r);
        total += rep.log2;
        loss = 0.8 * loss + 0.2 * r.loss;
        if t % every == 0 || t < 6 {
            println!(
                "t={t} log2 growth={:.2} total={total:.1} min denominator={:.2e} forward={:.1} log2 lipschitz={:.2} loss={loss:.3}",
                rep.log2,
                rep.dmin,
                rep.forward,
                rep.lipschitz.log2()
            );
        }
        if loss < 1.0 && r.perfect() {
            println!("first={t} total bits={total:.1} per update={:.2}", total / t as f64);
            break;
        }
    }
}
