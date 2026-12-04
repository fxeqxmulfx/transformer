//! The tightest bound of the per-row kind that `radius.rs` belongs to, at chosen updates.
//!
//! With one radius `ρ_G` for each group, a bound that treats the rows of the batch one by one
//! can certify, for the summed gradient of a group `G`, no less than
//! `Σ_r Σ_G' ‖H_r[G, G']‖ ρ_G'`, where `H_r` is row `r`'s Hessian in the raw weights and
//! `H_r[G, G']` its block. Any bound made of exact per-row block Jacobians lies above it.
//! The Hessians come from central differences of each row's gradient; the block norms from
//! power iteration.

use crate::model::{SHAPE, VOCAB, backward, rows as normalized, rows_back};
use crate::radius::groups;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn range(g: usize) -> Range<usize> {
    let (width, block) = (SHAPE.width, SHAPE.width * SHAPE.hidden);
    if g < VOCAB {
        g * width..(g + 1) * width
    } else {
        VOCAB * width + (g - VOCAB) * block..VOCAB * width + (g - VOCAB + 1) * block
    }
}

/// One row's loss gradient in the raw weights.
fn row_gradient(w: &[f64], row: (usize, usize, usize)) -> Vec<f64> {
    let r = normalized(SHAPE, w);
    let (mut gw, mut gr) = (vec![0.0; w.len()], vec![0.0; r.len()]);
    backward(SHAPE, w, &r, &r, row, false, &mut gw, &mut gr);
    rows_back(SHAPE, w, &gr, &mut gw);
    gw
}

/// The largest singular value of the block `(H + Hᵀ)/2` on rows `rg` and columns `cg`, where
/// `h[j * n + i] = ∂g_i/∂w_j`.
fn block_norm(h: &[f64], n: usize, rg: Range<usize>, cg: Range<usize>) -> f64 {
    let at = |i: usize, j: usize| 0.5 * (h[j * n + i] + h[i * n + j]);
    let (rows, cols) = (rg.len(), cg.len());
    let block: Vec<f64> = rg.clone().flat_map(|i| cg.clone().map(move |j| at(i, j))).collect();
    let mut x: Vec<f64> = (0..cols).map(|k| 1.0 + (k % 7) as f64 / 7.0).collect();
    let mut s = 0.0;
    for _ in 0..30 {
        let y: Vec<f64> =
            (0..rows).map(|i| block[i * cols..(i + 1) * cols].iter().zip(&x).map(|(a, b)| a * b).sum()).collect();
        let mut z = vec![0.0; cols];
        for i in 0..rows {
            let yi = y[i];
            z.iter_mut().zip(&block[i * cols..(i + 1) * cols]).for_each(|(z, a)| *z += a * yi);
        }
        let (nx, nz) = (x.iter().map(|v| v * v).sum::<f64>().sqrt(), z.iter().map(|v| v * v).sum::<f64>().sqrt());
        if nz == 0.0 {
            return 0.0;
        }
        s = (nz / nx).sqrt();
        x = z.iter().map(|v| v / nz).collect();
    }
    s
}

/// `T[G][G'] = Σ_r ‖H_r[G, G']‖` over the rows of `batch`, and the largest relative asymmetry
/// `‖H_r − H_rᵀ‖/‖H_r‖` of a row's central differences.
pub fn blocks(w: &[f64], batch: &[(usize, usize, usize)], step: f64) -> (Vec<Vec<f64>>, f64) {
    let (n, k) = (w.len(), groups());
    let next = AtomicUsize::new(0);
    let total = Mutex::new((vec![vec![0.0; k]; k], 0f64));
    let threads = std::thread::available_parallelism().map_or(8, |t| t.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut h = vec![0.0; n * n];
                let mut mine = (vec![vec![0.0; k]; k], 0f64);
                loop {
                    let r = next.fetch_add(1, Ordering::Relaxed);
                    if r >= batch.len() {
                        break;
                    }
                    let mut x = w.to_vec();
                    for j in 0..n {
                        let d = step * w[j].abs().max(1.0);
                        x[j] = w[j] + d;
                        let up = row_gradient(&x, batch[r]);
                        x[j] = w[j] - d;
                        let down = row_gradient(&x, batch[r]);
                        x[j] = w[j];
                        h[j * n..(j + 1) * n]
                            .iter_mut()
                            .zip(up.iter().zip(&down))
                            .for_each(|(c, (a, b))| *c = (a - b) / (2.0 * d));
                    }
                    let (mut num, mut den) = (0.0, 0.0);
                    for i in 0..n {
                        for j in 0..i {
                            num += (h[j * n + i] - h[i * n + j]).powi(2);
                            den += h[j * n + i].powi(2);
                        }
                    }
                    if den > 0.0 {
                        mine.1 = mine.1.max((num / den).sqrt());
                    }
                    for (g, row) in mine.0.iter_mut().enumerate() {
                        for (g2, sum) in row.iter_mut().enumerate() {
                            *sum += block_norm(&h, n, range(g), range(g2));
                        }
                    }
                }
                let mut all = total.lock().unwrap();
                for (into, from) in all.0.iter_mut().zip(&mine.0) {
                    into.iter_mut().zip(from).for_each(|(a, b)| *a += b);
                }
                all.1 = all.1.max(mine.1);
            });
        }
    });
    total.into_inner().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_partition_the_weights() {
        let mut seen = vec![0; SHAPE.len()];
        (0..groups()).for_each(|g| range(g).for_each(|i| seen[i] += 1));
        assert!(seen.iter().all(|&c| c == 1));
        (0..SHAPE.len()).for_each(|i| assert!(range(crate::radius::group(i)).contains(&i)));
    }

    #[test]
    fn block_norm_of_a_diagonal_block() {
        // H = diag(1, ..., n): the block on {2, 3} × {2, 3} has norm 4.
        let n = 6;
        let mut h = vec![0.0; n * n];
        (0..n).for_each(|i| h[i * n + i] = (i + 1) as f64);
        assert!((block_norm(&h, n, 2..4, 2..4) - 4.0).abs() < 1e-9);
        assert_eq!(block_norm(&h, n, 0..2, 2..4), 0.0);
    }
}
