//! A dense interior-point method for `min cost · x` over `x ≥ 0` with `matrix · x ≥ floor`, by
//! Mehrotra's predictor and corrector. Its dual is `max floor · y` over `y ≥ 0` with
//! `matrixᵀ · y ≤ cost`. Nothing rests on it alone: the callers bound their answers from both sides.

/// `min cost · x`, `x ≥ 0`, `rows[i] · x ≥ floor[i]`; meant for fewer rows than columns.
pub struct Program {
    pub cost: Vec<f64>,
    pub rows: Vec<Vec<f64>>,
    pub floor: Vec<f64>,
}

pub struct Solution {
    pub primal: Vec<f64>,
    pub dual: Vec<f64>,
    /// The largest of the relative infeasibilities and the relative gap at the end.
    pub error: f64,
}

/// The threads of a large program and of a search.
pub const THREADS: usize = 10;

/// The sum of products, in eight lanes.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0; 8];
    let ((a_chunks, a_rest), (b_chunks, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for lane in 0..8 {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    lanes.iter().sum::<f64>() + a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum::<f64>()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |most, value| f64::max(most, value.abs()))
}

/// The lower factor of a symmetric positive definite matrix of `size` rows, in place.
fn factor(matrix: &mut [f64], size: usize) {
    for row in 0..size {
        let (above, below) = matrix.split_at_mut(row * size);
        let own = &mut below[..size];
        for earlier in 0..row {
            let other = &above[earlier * size..earlier * size + size];
            own[earlier] = (own[earlier] - dot(&own[..earlier], &other[..earlier])) / other[earlier];
        }
        let square = own[row] - dot(&own[..row], &own[..row]);
        // A pivot lost to rounding is a direction that the solution does not need.
        own[row] = if square > 1e-300 { square.sqrt() } else { 1e150 };
    }
}

fn solve(lower: &[f64], size: usize, right: &mut [f64]) {
    for row in 0..size {
        let value = right[row] - dot(&lower[row * size..row * size + row], &right[..row]);
        right[row] = value / lower[row * size + row];
    }
    for row in (0..size).rev() {
        let value = right[row] / lower[row * size + row];
        right[row] = value;
        for (earlier, other) in right[..row].iter_mut().enumerate() {
            *other -= lower[row * size + earlier] * value;
        }
    }
}

/// The longest step up to 1 that keeps `values + step · change` positive.
fn step(values: &[f64], change: &[f64]) -> f64 {
    values.iter().zip(change).fold(
        1.0,
        |most, (value, change)| {
            if *change < 0.0 { f64::min(most, -value / change) } else { most }
        },
    )
}

impl Program {
    fn times(&self, x: &[f64]) -> Vec<f64> {
        self.rows.iter().map(|row| dot(row, x)).collect()
    }

    fn transposed(&self, y: &[f64]) -> Vec<f64> {
        let mut sum = vec![0.0; self.cost.len()];
        for (row, &weight) in self.rows.iter().zip(y) {
            sum.iter_mut().zip(row).for_each(|(sum, value)| *sum += weight * value);
        }
        sum
    }

    pub fn solve(&self, tolerance: f64) -> Solution {
        let (columns, count) = (self.cost.len(), self.rows.len());
        let scale = 1.0 + largest(&self.cost).max(largest(&self.floor));
        let (mut x, mut y) = (vec![1.0; columns], vec![1.0; count]);
        // The slacks of the rows and of the columns.
        let (mut over, mut under) = (vec![scale; count], vec![scale; columns]);
        let mut best = Solution { primal: x.clone(), dual: y.clone(), error: f64::INFINITY };
        for _ in 0..200 {
            let (product, transposed) = (self.times(&x), self.transposed(&y));
            let missing: Vec<f64> = (0..count).map(|i| self.floor[i] - product[i] + over[i]).collect();
            let excess: Vec<f64> = (0..columns).map(|j| self.cost[j] - transposed[j] - under[j]).collect();
            let complementarity = dot(&x, &under) + dot(&y, &over);
            let value = dot(&self.cost, &x);
            let error = (largest(&missing) / scale)
                .max(largest(&excess) / scale)
                .max((value - dot(&self.floor, &y)).abs() / (1.0 + value.abs()))
                .max(complementarity / (1.0 + value.abs()));
            if error < best.error {
                best = Solution { primal: x.clone(), dual: y.clone(), error };
            }
            if error.is_nan() || error <= tolerance || error > 1e6 * best.error {
                break;
            }
            let mean = complementarity / (columns + count) as f64;
            // (A (X / Z) Aᵀ + S / Y) dy = right, one factor for both directions.
            let weights: Vec<f64> = x.iter().zip(&under).map(|(x, z)| x / z).collect();
            let mut normal = vec![0.0; count * count];
            let threads = if count > 200 { THREADS } else { 1 };
            let each = |thread: usize, rows: Vec<(usize, &mut [f64])>| {
                let mut scaled = vec![0.0; columns];
                for (i, row) in rows {
                    debug_assert_eq!(i % threads, thread);
                    scaled.iter_mut().zip(&self.rows[i]).zip(&weights).for_each(|((s, a), w)| *s = a * w);
                    row[..=i].iter_mut().zip(&self.rows).for_each(|(sum, other)| *sum = dot(&scaled, other));
                    row[i] += over[i] / y[i] + 1e-14 * row[i];
                }
            };
            let mut shares: Vec<Vec<(usize, &mut [f64])>> = (0..threads).map(|_| Vec::new()).collect();
            normal.chunks_mut(count).enumerate().for_each(|(i, row)| shares[i % threads].push((i, row)));
            std::thread::scope(|scope| {
                for (thread, rows) in shares.into_iter().enumerate() {
                    let each = &each;
                    if threads == 1 {
                        each(thread, rows);
                    } else {
                        scope.spawn(move || each(thread, rows));
                    }
                }
            });
            factor(&mut normal, count);
            let direction = |row_target: &[f64], column_target: &[f64]| {
                // `row_target` is the wanted change of y s, `column_target` that of x z.
                let inner: Vec<f64> =
                    (0..columns).map(|j| column_target[j] / under[j] - weights[j] * excess[j]).collect();
                let mut dy = self.times(&inner);
                for i in 0..count {
                    dy[i] = missing[i] + row_target[i] / y[i] - dy[i];
                }
                solve(&normal, count, &mut dy);
                let moved = self.transposed(&dy);
                let dz: Vec<f64> = (0..columns).map(|j| excess[j] - moved[j]).collect();
                let dx: Vec<f64> = (0..columns).map(|j| (column_target[j] - x[j] * dz[j]) / under[j]).collect();
                let ds: Vec<f64> = (0..count).map(|i| (row_target[i] - over[i] * dy[i]) / y[i]).collect();
                (dx, dy, ds, dz)
            };
            let row_target: Vec<f64> = (0..count).map(|i| -y[i] * over[i]).collect();
            let column_target: Vec<f64> = (0..columns).map(|j| -x[j] * under[j]).collect();
            let (dx, dy, ds, dz) = direction(&row_target, &column_target);
            let (primal, dual) = (step(&x, &dx).min(step(&over, &ds)), step(&y, &dy).min(step(&under, &dz)));
            let after: f64 = (0..columns).map(|j| (x[j] + primal * dx[j]) * (under[j] + dual * dz[j])).sum::<f64>()
                + (0..count).map(|i| (y[i] + dual * dy[i]) * (over[i] + primal * ds[i])).sum::<f64>();
            let aim = (after / complementarity).powi(3) * mean;
            let row_target: Vec<f64> = (0..count).map(|i| aim - y[i] * over[i] - dy[i] * ds[i]).collect();
            let column_target: Vec<f64> = (0..columns).map(|j| aim - x[j] * under[j] - dx[j] * dz[j]).collect();
            let (dx, dy, ds, dz) = direction(&row_target, &column_target);
            let primal = (0.995 * step(&x, &dx).min(step(&over, &ds))).min(1.0);
            let dual = (0.995 * step(&y, &dy).min(step(&under, &dz))).min(1.0);
            if !(primal > 1e-13 || dual > 1e-13) {
                break;
            }
            let add = |values: &mut [f64], change: &[f64], step: f64| {
                values.iter_mut().zip(change).for_each(|(value, change)| *value += step * change);
            };
            add(&mut x, &dx, primal);
            add(&mut over, &ds, primal);
            add(&mut y, &dy, dual);
            add(&mut under, &dz, dual);
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `min 2x + 3y` with `x + y ≥ 4`, `x + 3y ≥ 6`: at (3, 1), of value 9, with the dual (1.5, 0.5).
    #[test]
    fn solves_a_program_known_by_hand() {
        let program =
            Program { cost: vec![2.0, 3.0], rows: vec![vec![1.0, 1.0], vec![1.0, 3.0]], floor: vec![4.0, 6.0] };
        let solution = program.solve(1e-11);
        let near = |found: &[f64], known: &[f64]| found.iter().zip(known).all(|(a, b)| (a - b).abs() < 1e-8);
        assert!(near(&solution.primal, &[3.0, 1.0]), "{:?}", solution.primal);
        assert!(near(&solution.dual, &[1.5, 0.5]), "{:?}", solution.dual);
        assert!(solution.error < 1e-11);
    }
}
