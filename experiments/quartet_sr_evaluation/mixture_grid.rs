//! Mean and second-moment interpolation on two scaled NVFP4 grids.

pub const WEIGHTS: [f64; 3] = [0.25, 0.5, 0.75];
pub const FP4: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];

pub fn e4m3(code: usize) -> f64 {
    assert!(code <= 126);
    let exponent = code / 8;
    if exponent == 0 {
        code as f64 / 512.
    } else {
        (8 + code % 8) as f64 * 2f64.powi(exponent as i32 - 10)
    }
}

#[derive(Clone, Copy, Default)]
struct Node {
    mean: f64,
    branch: [f64; 2],
    variance: f64,
}

#[derive(Clone, Copy)]
pub struct Cell {
    lower: Node,
    upper: Node,
    probability: f64,
    weight: f64,
    fixed: bool,
}

impl Cell {
    pub fn sample(self, coin: f64, negative: bool) -> f64 {
        let branch = usize::from(coin >= self.weight);
        let t = if self.fixed {
            coin
        } else if branch == 0 {
            coin / self.weight
        } else {
            (coin - self.weight) / (1. - self.weight)
        };
        let upper = if negative {
            t >= 1. - self.probability
        } else {
            t < self.probability
        };
        let magnitude = if upper { self.upper } else { self.lower }.branch[branch];
        if negative { -magnitude } else { magnitude }
    }

    pub(super) fn mse(self, x: f64) -> f64 {
        (x - self.lower.mean) * (self.upper.mean - x)
            + (1. - self.probability) * self.lower.variance
            + self.probability * self.upper.variance
    }

    #[cfg(test)]
    pub fn breakpoints(self, negative: bool) -> [f64; 3] {
        let p = if negative {
            1. - self.probability
        } else {
            self.probability
        };
        if self.fixed {
            [p, p, p]
        } else {
            [
                self.weight * p,
                self.weight,
                self.weight + (1. - self.weight) * p,
            ]
        }
    }
}

pub struct Curve {
    nodes: Vec<Node>,
    weight: f64,
    fixed: bool,
}

impl Curve {
    fn new(left: f64, right: f64, weight: f64) -> Self {
        let scales = [left, right];
        let mut indices = [0; 2];
        let mut nodes = Vec::with_capacity(15);
        nodes.push(Node::default());
        while indices != [7, 7] {
            // Cost per increment of mean from a to b is (b²-a²)/(b-a) = a+b.
            let slopes = std::array::from_fn::<_, 2, _>(|b| {
                let i = indices[b];
                if i == 7 {
                    f64::INFINITY
                } else {
                    scales[b] * (FP4[i] + FP4[i + 1])
                }
            });
            for b in 0..2 {
                if slopes[b] <= slopes[1 - b] {
                    indices[b] += 1;
                }
            }
            let branch = [left * FP4[indices[0]], right * FP4[indices[1]]];
            nodes.push(Node {
                mean: weight * branch[0] + (1. - weight) * branch[1],
                variance: weight * (1. - weight) * (branch[0] - branch[1]).powi(2),
                branch,
            });
        }
        Self {
            nodes,
            weight,
            fixed: left == right,
        }
    }

    pub fn cell(&self, x: f64) -> Cell {
        let i = self.nodes.partition_point(|n| n.mean < x);
        let upper = self.nodes[i];
        let lower = self.nodes[i.saturating_sub(1)];
        let probability = if i == 0 {
            0.
        } else {
            (x - lower.mean) / (upper.mean - lower.mean)
        };
        Cell {
            lower,
            upper,
            probability,
            weight: self.weight,
            fixed: self.fixed,
        }
    }

    pub fn group_mse(&self, magnitude: &[f64; 16]) -> f64 {
        magnitude.iter().map(|&x| self.cell(x).mse(x)).sum::<f64>() / 16.
    }
}

pub struct Grids {
    pub scales: [f64; 127],
    curves: Vec<[Curve; 3]>,
}

impl Grids {
    pub fn new() -> Self {
        let scales = std::array::from_fn(e4m3);
        let curves = (1..=126)
            .flat_map(|hi| {
                (1..=hi)
                    .map(move |lo| WEIGHTS.map(|weight| Curve::new(scales[lo], scales[hi], weight)))
            })
            .collect();
        Self { scales, curves }
    }

    pub fn curve(&self, lo: usize, hi: usize, weight: usize) -> &Curve {
        &self.curves[hi * (hi - 1) / 2 + lo - 1][weight]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emitted_codes_match_the_branch_and_cost_on_both_signs() {
        for (left, right) in [(1., 1.), (1., 1.5), (1. / 512., 448.)] {
            for w in WEIGHTS {
                let curve = Curve::new(left, right, w);
                let limit = 6. * (w * left + (1. - w) * right);
                for fraction in [0., 0.125, 0.421, 0.75, 1.] {
                    let x = fraction * limit;
                    let cell = curve.cell(x);
                    for negative in [false, true] {
                        let [a, b, c] = cell.breakpoints(negative);
                        let mut mean = 0.;
                        let mut loss = 0.;
                        let target = if negative { -x } else { x };
                        for window in [0., a, b, c, 1.].windows(2) {
                            let mass = window[1] - window[0];
                            if mass == 0. {
                                continue;
                            }
                            let u = (window[1] + window[0]) / 2.;
                            let draw = cell.sample(u, negative);
                            let scale = if u < w { left } else { right };
                            assert!(FP4.contains(&(draw.abs() / scale)));
                            mean += mass * draw;
                            loss += mass * (draw - target).powi(2);
                        }
                        assert!((mean - target).abs() < 1e-12 * (1. + x));
                        assert!((loss - cell.mse(x)).abs() < 1e-12 * (1. + loss));
                    }
                }
            }
        }
    }

    #[test]
    fn merged_slopes_match_the_exhaustive_lower_hull() {
        for w in WEIGHTS {
            let curve = Curve::new(1., 1.5, w);
            let vertices: Vec<_> = FP4
                .iter()
                .flat_map(|&a| {
                    FP4.map(|c| {
                        let b = 1.5 * c;
                        (w * a + (1. - w) * b, w * a * a + (1. - w) * b * b)
                    })
                })
                .collect();
            for x in [0.125, 0.75, 1.1, 2.25, 3.4, 5.9, 6.25] {
                let mut best = f64::INFINITY;
                for &(m, l) in &vertices {
                    for &(n, h) in &vertices {
                        if m <= x && x <= n && m < n {
                            best = best.min(l + (x - m) / (n - m) * (h - l) - x * x);
                        }
                    }
                }
                assert!((curve.cell(x).mse(x) - best).abs() < 1e-12);
            }
        }
    }
}
