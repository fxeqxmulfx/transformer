//! Minimum squared error among unbiased distributions over whole NVFP4 groups.
//! Revised simplex with an implicit nearest-codeword pricing oracle.
use super::mixture_grid::{FP4, e4m3};
use std::array;

const D: usize = 16;
const M: usize = D + 1;
type Row = [f64; M];
type Matrix = [Row; M];
pub type Group = [f64; D];

#[derive(Clone, Copy, Debug)]
pub struct Word {
    pub scale: usize,
    pub codes: [i8; D],
}

impl Word {
    fn values(self, unit: f64) -> Group {
        let s = e4m3(self.scale) / unit;
        self.codes
            .map(|c| f64::from(c.signum()) * FP4[c.unsigned_abs() as usize] * s)
    }
}

#[derive(Clone, Copy)]
struct Column<L = Word> {
    word: L,
    shifted: Row,
    cost: f64,
}

impl<L> Column<L> {
    fn new(word: L, values: Group, x: &Group) -> Self {
        let mut shifted = [1.; M];
        let mut cost = 0.;
        for j in 0..D {
            shifted[j] = values[j] - x[j];
            cost += shifted[j] * shifted[j];
        }
        Self {
            word,
            shifted,
            cost,
        }
    }
}

fn dot<const K: usize>(a: &[f64; K], b: &[f64; K]) -> f64 {
    a.iter().zip(b).map(|(v, w)| v * w).sum()
}

fn inverse<L>(columns: &[Column<L>; M]) -> Option<Matrix> {
    let mut a: Matrix = array::from_fn(|i| array::from_fn(|j| columns[j].shifted[i]));
    let mut inv: Matrix = array::from_fn(|i| array::from_fn(|j| f64::from(i == j)));
    for k in 0..M {
        let pivot = (k..M).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[pivot][k].abs() < 1e-13 {
            return None;
        }
        a.swap(pivot, k);
        inv.swap(pivot, k);
        let divisor = a[k][k];
        for j in k..M {
            a[k][j] /= divisor;
        }
        for v in &mut inv[k] {
            *v /= divisor;
        }
        for i in 0..M {
            if i == k {
                continue;
            }
            let f = a[i][k];
            for j in k + 1..M {
                a[i][j] -= f * a[k][j];
            }
            for j in 0..M {
                inv[i][j] -= f * inv[k][j];
            }
        }
    }
    Some(inv)
}

// The simplex obtained by rounding every entry using the same uniform.
// Distinct neighbors also at grid points keep all 17 columns independent.
fn initial(x: &Group, scale: usize, unit: f64) -> [Column; M] {
    let s = e4m3(scale) / unit;
    let mut codes = [0i8; D];
    let mut fractions = [0.; D];
    for j in 0..D {
        let hi = FP4.partition_point(|v| s * v < x[j]).clamp(1, 7);
        codes[j] = (hi - 1) as i8;
        fractions[j] = (x[j] - s * FP4[hi - 1]) / (s * (FP4[hi] - FP4[hi - 1]));
    }
    let mut order: [usize; D] = array::from_fn(|j| j);
    order.sort_by(|&i, &j| fractions[j].total_cmp(&fractions[i]));
    array::from_fn(|i| {
        if i != 0 {
            codes[order[i - 1]] += 1;
        }
        let word = Word { scale, codes };
        Column::new(word, word.values(unit), x)
    })
}

fn nearest_digit(z: f64) -> i8 {
    // Midpoints of the nonnegative E2M1 grid.
    let v = z.abs();
    let c = if v < 1.75 {
        if v < 0.75 {
            i8::from(v >= 0.25)
        } else {
            2 + i8::from(v >= 1.25)
        }
    } else if v < 3.5 {
        4 + i8::from(v >= 2.5)
    } else {
        6 + i8::from(v >= 5.)
    };
    if z < 0. { -c } else { c }
}

// For a fixed E4M3 scale the nearest group is obtained entry by entry.
// Search outward from a good feasible scale. Beyond the lower bound below,
// even the largest representable entry misses the center by too much.
fn nearest_word(center: &Group, start: usize, unit: f64, scales: &[f64; 127]) -> Word {
    let mut best = Word {
        scale: start,
        codes: [0; D],
    };
    let mut best_dist = f64::INFINITY;
    let peak = center.iter().map(|v| v.abs()).fold(0., f64::max);
    for scale in (start..=126).chain((1..start).rev()) {
        let s = scales[scale] / unit;
        if scale < start && (peak - 6. * s).max(0.).powi(2) > best_dist {
            break;
        }
        let reciprocal = 1. / s;
        let mut dist = 0.;
        let mut codes = [0i8; D];
        for j in 0..D {
            let c = nearest_digit(center[j] * reciprocal);
            codes[j] = c;
            let value = s * f64::from(c.signum()) * FP4[c.unsigned_abs() as usize];
            dist += (value - center[j]).powi(2);
            if dist >= best_dist {
                break;
            }
        }
        if dist < best_dist {
            best_dist = dist;
            best = Word { scale, codes };
        }
    }
    best
}

/// Closest point on any FP4 ray when the shared group scale can be any
/// nonnegative real number. As the scale decreases, each nearest code can
/// change only at one of seven scalar midpoints.
fn nearest_ray(center: &Group) -> Group {
    let mut events: [(f64, usize); 7 * D] = array::from_fn(|k| {
        let (j, i) = (k / 7, k % 7);
        (2. * center[j].abs() / (FP4[i] + FP4[i + 1]), j)
    });
    events.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut codes = [0usize; D];
    let (mut cq, mut qq) = (0., 0.);
    let (mut best, mut prefix) = (0., 0);
    for (n, &(boundary, j)) in events.iter().enumerate() {
        if boundary == 0. {
            break;
        }
        let a = FP4[codes[j]];
        codes[j] += 1;
        let b = FP4[codes[j]];
        cq += center[j].abs() * (b - a);
        qq += (b - a) * (b + a);
        let projection = cq * cq / qq;
        if projection > best {
            best = projection;
            prefix = n + 1;
        }
    }
    codes.fill(0);
    for &(_, j) in &events[..prefix] {
        codes[j] += 1;
    }
    let q = codes.map(|i| FP4[i]);
    let norm = dot(&q, &q);
    if norm == 0. {
        return [0.; D];
    }
    let scale = dot(&center.map(f64::abs), &q) / norm;
    array::from_fn(|j| center[j].signum() * scale * q[j])
}

fn prices<L>(columns: &[Column<L>; M], inv: &Matrix) -> Row {
    array::from_fn(|j| (0..M).map(|i| columns[i].cost * inv[i][j]).sum())
}

fn pricing_center(x: &Group, dual: &Row) -> Group {
    // Setting a zero target coordinate to zero in every word preserves its
    // mean and can only decrease squared error. Price on that face directly.
    array::from_fn(|j| if x[j] == 0. { 0. } else { x[j] + dual[j] / 2. })
}

fn pivot(inv: &mut Matrix, shifted: &Row) -> Option<usize> {
    let dir: Row = array::from_fn(|i| dot(&inv[i], shifted));
    let step = (0..M)
        .filter(|&i| dir[i] > 1e-11)
        .map(|i| inv[i][D].max(0.) / dir[i])
        .fold(f64::INFINITY, f64::min);
    let leave = (0..M)
        .filter(|&i| dir[i] > 1e-11 && inv[i][D].max(0.) / dir[i] <= step + 1e-13)
        .max_by(|&i, &j| dir[i].total_cmp(&dir[j]))?;
    let row = inv[leave].map(|v| v / dir[leave]);
    for i in 0..M {
        if i == leave {
            continue;
        }
        for j in 0..M {
            inv[i][j] -= dir[i] * row[j];
        }
    }
    inv[leave] = row;
    Some(leave)
}

fn ray_bound(center: &Group, x: &Group, ray: &Group) -> f64 {
    (0..D)
        .map(|j| (ray[j] - center[j]).powi(2) - (x[j] - center[j]).powi(2))
        .sum::<f64>()
        .max(0.)
}

// Tighten the unrestricted-scale lower bound using the finite optimum as a
// starting basis. Each priced center gives a valid bound on its own, including
// on early exit. These continuous-scale columns are never used for encoding.
fn relaxed_lower_bound(finite: &[Column; M], mut inv: Matrix, x: &Group) -> f64 {
    let mut columns = finite.map(|c| Column {
        word: (),
        shifted: c.shifted,
        cost: c.cost,
    });
    let mut best: f64 = 0.;
    for iter in 0..96 {
        if iter > 0 && iter % 24 == 0 {
            let Some(fresh) = inverse(&columns) else {
                break;
            };
            inv = fresh;
        }
        let dual = prices(&columns, &inv);
        let center = pricing_center(x, &dual);
        let v = nearest_ray(&center);
        best = best.max(ray_bound(&center, x, &v));
        let enter = Column::new((), v, x);
        if enter.cost - dot(&dual, &enter.shifted) >= -1e-8 {
            break;
        }
        let Some(leave) = pivot(&mut inv, &enter.shifted) else {
            break;
        };
        columns[leave] = enter;
    }
    best
}

pub struct Plan {
    pub atoms: Vec<(Word, f64)>,
    // Units are those of the input group (before the global tensor multiplier).
    pub coordinate_mse: f64,
    pub lower_bound: f64,
    pub free_scale_bound: f64,
    pub residual: f64,
}

impl Plan {
    pub fn sample(&self, u: f64) -> Group {
        let mut cumulative = 0.;
        for (word, mass) in &self.atoms {
            cumulative += mass;
            if u < cumulative {
                return word.values(1.);
            }
        }
        self.atoms.last().unwrap().0.values(1.)
    }
}

fn finish(
    columns: &[Column; M],
    inv: &Matrix,
    center: &Group,
    nearest: Word,
    x: &Group,
    unit: f64,
    signs: &Group,
    free_bound: f64,
) -> Option<Plan> {
    let mass: f64 = inv.iter().map(|r| r[D].max(0.)).sum();
    if (mass - 1.).abs() > 1e-9 {
        return None;
    }
    let mut atoms = Vec::with_capacity(M);
    let mut error = [0.; D];
    let mut cost = 0.;
    for (c, row) in columns.iter().zip(inv) {
        if row[D] <= 0. {
            continue;
        }
        let p = row[D] / mass;
        for (j, v) in error.iter_mut().enumerate() {
            *v += p * c.shifted[j];
        }
        cost += p * c.cost;
        let mut word = c.word;
        for (digit, sign) in word.codes.iter_mut().zip(signs) {
            if *sign < 0. {
                *digit = -*digit;
            }
        }
        atoms.push((word, p));
    }
    let residual = error.iter().map(|v| v.abs()).fold(0., f64::max);
    if residual > 1e-9 {
        return None;
    }
    let v = nearest.values(unit);
    let bound: f64 = (0..D)
        .map(|j| (v[j] - center[j]).powi(2) - (x[j] - center[j]).powi(2))
        .sum();
    let factor = unit * unit / D as f64;
    Some(Plan {
        atoms,
        coordinate_mse: cost * factor,
        lower_bound: bound * factor,
        free_scale_bound: free_bound * factor,
        residual: residual * unit,
    })
}

/// Solve for a group in units of a fixed positive tensor scale. A feasible
/// target satisfies max|x| <= 6*448. The benchmark handles failure explicitly.
pub fn solve(raw: &Group, scales: &[f64; 127], refine_bound: bool) -> Option<Plan> {
    if raw.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let peak = raw.iter().map(|v| v.abs()).fold(0., f64::max);
    if peak == 0. {
        return Some(Plan {
            atoms: vec![(
                Word {
                    scale: 1,
                    codes: [0; D],
                },
                1.,
            )],
            coordinate_mse: 0.,
            lower_bound: 0.,
            free_scale_bound: 0.,
            residual: 0.,
        });
    }
    let first = scales.partition_point(|s| 6. * s < peak).max(1);
    if first > 126 {
        return None;
    }
    let unit = 2f64.powi(scales[first].log2().floor() as i32);
    let x = raw.map(|v| v.abs() / unit);
    let mut columns = initial(&x, first, unit);
    let mut inv = inverse(&columns)?;
    for iter in 0..512 {
        // Re-factor periodically so the pricing tolerance does not accumulate.
        if iter > 0 && iter % 24 == 0 {
            inv = inverse(&columns)?;
        }
        let dual = prices(&columns, &inv);
        let center = pricing_center(&x, &dual);
        let word = nearest_word(&center, first, unit, scales);
        let enter = Column::new(word, word.values(unit), &x);
        let reduced = enter.cost - dot(&dual, &enter.shifted);
        if reduced >= -1e-10 {
            let free_bound = if refine_bound {
                relaxed_lower_bound(&columns, inv, &x)
            } else {
                ray_bound(&center, &x, &nearest_ray(&center))
            };
            return finish(&columns, &inv, &center, word, &x, unit, raw, free_bound);
        }
        let leave = pivot(&mut inv, &enter.shifted)?;
        columns[leave] = enter;
    }
    None
}

#[cfg(test)]
#[path = "codebook_tests.rs"]
mod tests;
