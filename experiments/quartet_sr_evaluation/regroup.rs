//! Fit one contraction-index permutation for every row of both operands.
//! The fitting objective is the sum of conditional single-scale SR variances.
use super::{Estimate, G, Grids, N};
use std::array;

pub type Order = [usize; N];
const WIDTH: usize = N / G;
const SWEEPS: usize = 12;
const CAP: f64 = 128.;

pub struct RowCosts {
    raw: [f64; N],
    tensor_scale: f64,
    loss: Vec<[f64; N]>,
    first_scale: [usize; N],
}

impl RowCosts {
    pub fn new(y: &[f64; N], peak: f64, grids: &Grids) -> Self {
        // Express inputs in scale units before looking up cells. Use the same
        // tensor scale for all rows of a given operand, including zero rows.
        let (raw, tensor_scale) = if peak == 0. {
            ([0.; N], 1.)
        } else {
            (y.map(|v| v / peak * (6. * CAP)), peak / (6. * CAP))
        };
        let first_scale = raw.map(|v| grids.scales.partition_point(|s| 6. * s < v.abs()).max(1));
        let loss = (0..=126)
            .map(|s| {
                if s == 0 {
                    return [f64::INFINITY; N];
                }
                let curve = grids.curve(s, s, 1);
                raw.map(|v| {
                    let x = v.abs();
                    if x > 6. * grids.scales[s] {
                        f64::INFINITY
                    } else {
                        curve.cell(x).mse(x) * tensor_scale.powi(2)
                    }
                })
            })
            .collect();
        Self {
            raw,
            tensor_scale,
            loss,
            first_scale,
        }
    }

    fn fit(&self, order: &Order) -> [usize; G] {
        array::from_fn(|g| {
            let group = &order[g * WIDTH..(g + 1) * WIDTH];
            let first = group.iter().map(|&j| self.first_scale[j]).max().unwrap();
            (first..=126)
                .map(|s| (s, group.iter().map(|&j| self.loss[s][j]).sum::<f64>()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0
        })
    }

    pub fn encode(
        &self,
        order: &Order,
        scales: &[usize; G],
        coins: &[f64; G],
        grids: &Grids,
    ) -> Estimate {
        let mut estimate = Estimate::default();
        for (i, &j) in order.iter().enumerate() {
            let g = i / WIDTH;
            let s = scales[g];
            let x = self.raw[j];
            estimate.mse += self.loss[s][j] / N as f64;
            estimate.draw[i] =
                self.tensor_scale * grids.curve(s, s, 1).cell(x.abs()).sample(coins[g], x < 0.);
        }
        estimate
    }
}

pub struct Layout {
    pub order: Order,
    pub scales: Vec<[usize; G]>,
    loss: f64,
}

impl Layout {
    fn fit(rows: &[RowCosts], order: Order) -> Self {
        let scales: Vec<_> = rows.iter().map(|r| r.fit(&order)).collect();
        let loss = rows
            .iter()
            .zip(&scales)
            .map(|(row, s)| {
                order
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| row.loss[s[i / WIDTH]][j])
                    .sum::<f64>()
            })
            .sum();
        Self {
            order,
            scales,
            loss,
        }
    }
}

fn improve(rows: &[RowCosts], initial: Order) -> Layout {
    let mut layout = Layout::fit(rows, initial);
    for _ in 0..SWEEPS {
        // Cost to place the original coordinate j in group g at the current scales.
        let costs: [[f64; N]; G] = array::from_fn(|g| {
            array::from_fn(|j| {
                rows.iter()
                    .zip(&layout.scales)
                    .map(|(r, s)| r.loss[s[g]][j])
                    .sum()
            })
        });
        let mut swaps = Vec::new();
        for i in 0..N {
            let a = i / WIDTH;
            for k in (a + 1) * WIDTH..N {
                let b = k / WIDTH;
                let (u, v) = (layout.order[i], layout.order[k]);
                let gain = (costs[a][u] + costs[b][v]) - (costs[a][v] + costs[b][u]);
                if gain > 0. {
                    swaps.push((gain, i, k));
                }
            }
        }
        swaps.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut order = layout.order;
        let mut moved = [false; N];
        for (_, i, k) in swaps {
            if !moved[i] && !moved[k] {
                order.swap(i, k);
                moved[i] = true;
                moved[k] = true;
            }
        }
        if order == layout.order {
            break;
        }
        let next = Layout::fit(rows, order);
        if next.loss >= layout.loss {
            break;
        }
        layout = next;
    }
    layout
}

pub fn choose(rows: &[RowCosts]) -> Layout {
    let identity = array::from_fn(|i| i);
    let energy: [f64; N] = array::from_fn(|j| {
        rows.iter()
            .map(|r| (r.raw[j] * r.tensor_scale).powi(2))
            .sum()
    });
    let mut sorted = identity;
    sorted.sort_by(|&i, &j| energy[i].total_cmp(&energy[j]));
    let first = improve(rows, identity);
    let second = improve(rows, sorted);
    if first.loss <= second.loss {
        first
    } else {
        second
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Rng, dot};
    use super::*;

    #[test]
    fn mixed_groups_become_exact_at_one_tensor_scale() {
        let grids = Grids::new();
        let y = array::from_fn(|j| match j {
            0..32 if j % 2 == 0 => 1.,
            0..32 => 1.25,
            32..48 => 768.,
            _ => 0.,
        });
        let rows = [
            RowCosts::new(&y, 768., &grids),
            RowCosts::new(&y.map(|x| -x), 768., &grids),
        ];
        let original = Layout::fit(&rows, array::from_fn(|j| j));
        assert!(original.loss > 0.);
        let fitted = choose(&rows);
        assert_eq!(fitted.loss, 0.);
        for coin in [0., 0.5, 1. - f64::EPSILON] {
            let a = rows[0].encode(&fitted.order, &fitted.scales[0], &[coin; G], &grids);
            let b = rows[1].encode(&fitted.order, &fitted.scales[1], &[coin; G], &grids);
            assert_eq!(a.draw, fitted.order.map(|j| y[j]));
            assert_eq!(b.draw, a.draw.map(|x| -x));
            assert_eq!(dot(&a.draw, &b.draw), -dot(&y, &y));
        }
    }

    #[test]
    fn shared_order_is_a_permutation_and_the_fitted_loss_is_reproduced() {
        let grids = Grids::new();
        let mut rng = Rng(7);
        let inputs = [[0.; N], rng.gaussian(), rng.gaussian(), rng.gaussian()];
        let rows: Vec<_> = inputs
            .iter()
            .map(|y| {
                RowCosts::new(
                    y,
                    inputs.iter().flatten().map(|x| x.abs()).fold(0., f64::max),
                    &grids,
                )
            })
            .collect();
        let identity = array::from_fn(|j| j);
        let fitted = choose(&rows);
        let mut indices = fitted.order;
        indices.sort();
        assert_eq!(indices, identity);
        assert!(fitted.loss <= Layout::fit(&rows, identity).loss);
        let loss = rows
            .iter()
            .zip(&fitted.scales)
            .map(|(r, s)| r.encode(&fitted.order, s, &[0.25; G], &grids).mse * N as f64)
            .sum::<f64>();
        assert!((loss - fitted.loss).abs() < 1e-12);
        for a in &inputs[..2] {
            for b in &inputs[2..] {
                assert!(
                    (dot(a, b) - dot(&fitted.order.map(|j| a[j]), &fitted.order.map(|j| b[j])))
                        .abs()
                        < 1e-12
                );
            }
        }
        let zero = RowCosts::new(&[0.; N], 0., &grids);
        let fitted = choose(std::slice::from_ref(&zero));
        assert_eq!(fitted.loss, 0.);
        assert_eq!(
            zero.encode(&fitted.order, &fitted.scales[0], &[0.75; G], &grids)
                .draw,
            [0.; N]
        );
    }
}
