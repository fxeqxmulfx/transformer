//! Fixed NVFP4 scales and sequential, mean-preserving two-coordinate updates.
use super::coupling::{Row, inner};
use super::{G, Grids, N, Rng};
use std::array;

const WIDTH: usize = N / G;

#[derive(Clone, Copy, Default)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    fn draw(self, value: f64, u: f64) -> f64 {
        if u * (self.hi - self.lo) < value - self.lo {
            self.hi
        } else {
            self.lo
        }
    }
}

pub struct Brackets {
    lanes: [Interval; N],
}

impl Brackets {
    pub fn new(row: &Row, peak: f64, candidates: usize, grids: &Grids) -> Self {
        assert!(candidates > 0);
        let mut lanes = [Interval::default(); N];
        if peak == 0. {
            return Self { lanes };
        }
        // Leave room above each group's covering scale for the fixed-scale search.
        let tensor = peak / (6. * 128.);
        for (group, out) in row.chunks_exact(WIDTH).zip(lanes.chunks_exact_mut(WIDTH)) {
            let magnitude: [f64; WIDTH] = array::from_fn(|j| group[j].abs() / peak * (6. * 128.));
            let largest = magnitude.iter().copied().fold(0., f64::max);
            let first = grids.scales.partition_point(|s| 6. * s < largest).max(1);
            let scale = if candidates == 1 {
                first
            } else {
                (first..=(first + candidates - 1).min(126))
                    .map(|s| (s, grids.curve(s, s, 1).group_mse(&magnitude)))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap()
                    .0
            };
            let grid = super::FP4.map(|x| x * grids.scales[scale]);
            for j in 0..WIDTH {
                let (lo, hi) = super::neighbors(&grid, magnitude[j]);
                out[j] = if group[j] < 0. {
                    Interval {
                        lo: -hi * tensor,
                        hi: -lo * tensor,
                    }
                } else {
                    Interval {
                        lo: lo * tensor,
                        hi: hi * tensor,
                    }
                };
            }
        }
        Self { lanes }
    }

    pub fn independent(&self, row: &Row, rng: &mut Rng, shared_group: bool) -> Row {
        let mut out = [0.; N];
        for g in 0..G {
            let u = if shared_group { rng.uniform() } else { 0. };
            for j in g * WIDTH..(g + 1) * WIDTH {
                out[j] = self.lanes[j].draw(row[j], if shared_group { u } else { rng.uniform() });
            }
        }
        out
    }

    pub fn pool<const S: usize>(&self, row: &Row, coins: &[f64; G]) -> [Row; S] {
        array::from_fn(|s| {
            array::from_fn(|j| self.lanes[j].draw(row[j], (coins[j / WIDTH] + s as f64) / S as f64))
        })
    }
}

/// Geometry of the opposite operand, shared by every row in one stage.
pub struct Guide {
    columns: Vec<f64>,
    height: usize,
    norms: Row,
    cosines: Option<Vec<Row>>,
}

impl Guide {
    pub fn new(refs: &[Row], row_count: usize, lookahead: usize) -> Self {
        let norms: Row = array::from_fn(|j| refs.iter().map(|r| r[j] * r[j]).sum::<f64>().sqrt());
        let height = refs.len();
        let columns = (0..N)
            .flat_map(|j| {
                refs.iter()
                    .map(move |r| if norms[j] > 0. { r[j] / norms[j] } else { 0. })
            })
            .collect();
        let mut guide = Self {
            columns,
            height,
            norms,
            cosines: None,
        };
        if lookahead * row_count >= N / 2 && refs.len() > 1 {
            let mut gram = vec![[0.; N]; N];
            for i in 0..N {
                for j in 0..i {
                    gram[i][j] = guide.column_dot(i, j);
                    gram[j][i] = gram[i][j];
                }
            }
            guide.cosines = Some(gram);
        }
        guide
    }

    fn column_dot(&self, i: usize, j: usize) -> f64 {
        let h = self.height;
        inner(
            &self.columns[i * h..(i + 1) * h],
            &self.columns[j * h..(j + 1) * h],
        )
    }

    fn cosine(&self, i: usize, j: usize) -> f64 {
        self.cosines
            .as_ref()
            .map_or_else(|| self.column_dot(i, j), |m| m[i][j])
    }

    pub fn draw(
        &self,
        brackets: &Brackets,
        row: &Row,
        rng: &mut Rng,
        lookahead: usize,
        descending: bool,
    ) -> Row {
        assert!(lookahead > 0);
        let mut out = *row;
        let mut pending = [0; N];
        let mut n = 0;
        for (i, lane) in brackets.lanes.iter().enumerate() {
            if out[i] <= lane.lo || out[i] >= lane.hi || self.norms[i] == 0. {
                out[i] = lane.draw(out[i], rng.uniform());
            } else {
                pending[n] = i;
                n += 1;
            }
        }
        if n == 0 {
            return out;
        }
        if descending {
            let weight = |i: usize| self.norms[i] * (brackets.lanes[i].hi - brackets.lanes[i].lo);
            pending[..n].sort_unstable_by(|&i, &j| weight(j).total_cmp(&weight(i)));
        }
        let mut i = pending[0];
        for k in 1..n {
            let mut best = k;
            let mut cosine = self.cosine(i, pending[k]);
            for (offset, &candidate) in pending[k + 1..(k + lookahead).min(n)].iter().enumerate() {
                let other = self.cosine(i, candidate);
                if other.abs() > cosine.abs() {
                    best = k + 1 + offset;
                    cosine = other;
                }
            }
            pending.swap(k, best);
            let j = pending[k];
            let a = brackets.lanes[i];
            let b = brackets.lanes[j];
            // Move in decoded units. Equal projected step lengths make the
            // one-dimensional dot product invariant until the final coin.
            let scale = self.norms[i].max(self.norms[j]);
            let di = self.norms[j] / scale;
            let dj = self.norms[i] / scale;
            let (bplus, bminus) = if cosine >= 0. {
                (b.lo, b.hi)
            } else {
                (b.hi, b.lo)
            };
            let plus = [(a.hi - out[i]) / di, (bplus - out[j]).abs() / dj];
            let minus = [(out[i] - a.lo) / di, (bminus - out[j]).abs() / dj];
            let t = plus[0].min(plus[1]);
            let s = minus[0].min(minus[1]);
            if !((s + t).is_finite() && s + t > 0.) {
                out[i] = a.draw(out[i], rng.uniform());
                i = j;
                continue;
            }
            let (step, limits, ai, bj) = if rng.uniform() < s / (s + t) {
                (t, plus, a.hi, bplus)
            } else {
                (-s, minus, a.lo, bminus)
            };
            let signed_dj = if cosine >= 0. { -dj } else { dj };
            if limits[0] <= limits[1] {
                out[i] = ai;
                out[j] = (out[j] + step * signed_dj).clamp(b.lo, b.hi);
                i = j;
            } else {
                out[j] = bj;
                out[i] = (out[i] + step * di).clamp(a.lo, a.hi);
            }
        }
        out[i] = brackets.lanes[i].draw(out[i], rng.uniform());
        out
    }
}

#[cfg(test)]
#[path = "pivotal_tests.rs"]
mod tests;
