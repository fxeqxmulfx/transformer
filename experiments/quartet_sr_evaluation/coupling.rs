//! Couple eight NVFP4 groups by matching slots in stratified candidate pools.
//! A physical output contains one of the original words from each group.
use super::{G, Grids, N, codebook_evaluation};
use std::array;

pub const K: usize = 8;
const WIDTH: usize = N / G;
pub type Row = [f64; N];
pub type Panel = [Row; K];

pub fn pool<const K: usize>(
    grids: &Grids,
    row: &Row,
    peak: f64,
    cap: f64,
    coins: &[f64; G],
) -> [Row; K] {
    let mut panel = [[0.; N]; K];
    if peak == 0. {
        return panel;
    }
    let unit = peak / (6. * cap);
    for (g, group) in row.chunks_exact(WIDTH).enumerate() {
        let raw = array::from_fn(|j| group[j] / peak * (6. * cap));
        let quantiles = array::from_fn(|a| (coins[g] + a as f64) / K as f64);
        let words = codebook_evaluation::draws::<K>(grids, &raw, quantiles);
        for (slot, word) in panel.iter_mut().zip(words) {
            slot[g * WIDTH..(g + 1) * WIDTH].copy_from_slice(&word.map(|v| v * unit));
        }
    }
    panel
}

pub fn mean<const K: usize>(panel: &[Row; K]) -> Row {
    array::from_fn(|j| panel.iter().map(|a| a[j]).sum::<f64>() / K as f64)
}

// Minimum-cost bijection from the K output slots to the K available words.
// The bit mask records which words have been assigned to earlier slots.
pub(super) fn matching(cost: &[[f64; K]; K]) -> [usize; K] {
    const STATES: usize = 1 << K;
    let mut best = [f64::INFINITY; STATES];
    let mut last = [0; STATES];
    best[0] = 0.;
    for mask in 1..STATES {
        let slot = mask.count_ones() as usize - 1;
        let mut remaining = mask;
        while remaining != 0 {
            let j = remaining.trailing_zeros() as usize;
            let other = mask ^ (1 << j);
            let v = best[other] + cost[slot][j];
            if v < best[mask] {
                best[mask] = v;
                last[mask] = j;
            }
            remaining &= remaining - 1;
        }
    }
    let mut mask = STATES - 1;
    let mut assignment = [0; K];
    for slot in (0..K).rev() {
        let j = last[mask];
        assignment[slot] = j;
        mask ^= 1 << j;
    }
    assignment
}

pub(super) fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn align(panel: &Panel, refs: &[&Row], refine: bool) -> Panel {
    let center = mean(panel);
    // Entry (g,a,h) is this word's centered contribution against reference row h.
    let features: Vec<[Vec<f64>; K]> = (0..G)
        .map(|g| {
            let range = g * WIDTH..(g + 1) * WIDTH;
            array::from_fn(|a| {
                let diff: [f64; WIDTH] =
                    array::from_fn(|j| panel[a][range.start + j] - center[range.start + j]);
                refs.iter()
                    .map(|r| inner(&diff, &r[range.clone()]))
                    .collect()
            })
        })
        .collect();
    let mut sums: [Vec<f64>; K] = array::from_fn(|_| vec![0.; refs.len()]);
    if refine {
        for block in &features {
            for (sum, word) in sums.iter_mut().zip(block) {
                for (v, d) in sum.iter_mut().zip(word) {
                    *v += d;
                }
            }
        }
    }
    let mut out = *panel;
    for (g, block) in features.iter().enumerate() {
        if refine {
            for (sum, word) in sums.iter_mut().zip(block) {
                for (v, d) in sum.iter_mut().zip(word) {
                    *v -= d;
                }
            }
        }
        let cost = array::from_fn(|l| array::from_fn(|a| inner(&sums[l], &block[a])));
        let assign = matching(&cost);
        let range = g * WIDTH..(g + 1) * WIDTH;
        for (l, &a) in assign.iter().enumerate() {
            out[l][range.clone()].copy_from_slice(&panel[a][range.clone()]);
            for (v, d) in sums[l].iter_mut().zip(&block[a]) {
                *v += d;
            }
        }
    }
    out
}

/// First couple one side against the other side's means (its groups are
/// independent). Then couple the other side against every actual output row.
/// Alternating one further pass on each side retains the incumbent matching.
pub fn balance(left: &[Panel], right: &[Panel]) -> (Vec<Panel>, Vec<Panel>) {
    let means: Vec<_> = right.iter().map(mean).collect();
    let ref_means: Vec<_> = means.iter().collect();
    let mut a: Vec<_> = left.iter().map(|p| align(p, &ref_means, false)).collect();
    let fit = |panels: &[Panel], opposite: &[Panel], refine: bool| {
        let refs: Vec<_> = opposite.iter().flatten().collect();
        panels
            .iter()
            .map(|p| align(p, &refs, refine))
            .collect::<Vec<_>>()
    };
    let mut b = fit(right, &a, false);
    a = fit(&a, &b, true);
    b = fit(&b, &a, true);
    (a, b)
}

/// Conditional variance of a product when each group on each side picks an
/// independent uniform slot. Distinct group contributions are independent.
pub fn independent_variance(a: &Panel, b: &Panel, ma: &Row, mb: &Row) -> f64 {
    let mut total = 0.;
    for g in 0..G {
        let range = g * WIDTH..(g + 1) * WIDTH;
        let center = inner(&ma[range.clone()], &mb[range.clone()]);
        for x in a {
            for y in b {
                total += (inner(&x[range.clone()], &y[range.clone()]) - center).powi(2);
            }
        }
    }
    total / (K * K) as f64
}

pub fn coupled_variance(a: &Panel, b: &Panel, center: f64) -> f64 {
    a.iter()
        .flat_map(|x| b.iter().map(move |y| (inner(x, y) - center).powi(2)))
        .sum::<f64>()
        / (K * K) as f64
}

/// The pool jitter takes the upper 53 bits. A disjoint set of low bits
/// supplies a uniform slot with the same random-word budget as the baseline.
pub fn slot_bits(word: u64) -> usize {
    const {
        assert!(K.is_power_of_two() && K <= 1 << 11);
    }
    (word as usize) & (K - 1)
}

pub fn draw(panel: &Panel, slots: &[usize; G], independent: bool) -> Row {
    if !independent {
        return panel[slots[0]];
    }
    let mut row = [0.; N];
    for (g, group) in row.chunks_exact_mut(WIDTH).enumerate() {
        group.copy_from_slice(&panel[slots[g]][g * WIDTH..(g + 1) * WIDTH]);
    }
    row
}

pub struct ProductDraw {
    pub rows: Vec<Row>,
    pub means: Vec<Row>,
    pub independent_variance: f64,
    pub selected_variance: f64,
    pub independent: bool,
}

/// Produce both operands, using only their pools and reserved slot bits.
/// The sum of conditional entry variances can be compared directly because
/// both couplings have the same conditional mean matrix.
pub fn round_product(panels: &[Panel], split: usize, slots: &[[usize; G]]) -> ProductDraw {
    assert!(split > 0 && split < panels.len() && slots.len() == panels.len());
    let (left, right) = panels.split_at(split);
    let (a, b) = balance(left, right);
    finish_product(panels, &a, &b, slots)
}

pub(super) fn finish_product(
    panels: &[Panel],
    a: &[Panel],
    b: &[Panel],
    slots: &[[usize; G]],
) -> ProductDraw {
    let split = a.len();
    let (left, right) = panels.split_at(split);
    let means: Vec<_> = panels.iter().map(mean).collect();
    let mut old = 0.;
    let mut fitted = 0.;
    for (i, x) in left.iter().enumerate() {
        for (j, z) in right.iter().enumerate() {
            let m = inner(&means[i], &means[split + j]);
            old += independent_variance(x, z, &means[i], &means[split + j]);
            fitted += coupled_variance(&a[i], &b[j], m);
        }
    }
    let independent = !fitted.is_finite() || fitted > old;
    let rows = a
        .iter()
        .chain(b)
        .enumerate()
        .map(|(i, p)| {
            draw(
                if independent { &panels[i] } else { p },
                &slots[i],
                independent,
            )
        })
        .collect();
    ProductDraw {
        rows,
        means,
        independent_variance: old,
        selected_variance: if independent { old } else { fitted },
        independent,
    }
}

#[cfg(test)]
#[path = "coupling_tests.rs"]
mod tests;
