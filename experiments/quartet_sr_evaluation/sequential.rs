//! Fit left rows against the unrounded right operand. Draw the left matrix
//! once, then fit the right rows against that actual draw.
use super::coupling::{Row, inner, mean};
use super::{G, N};
use std::array;

const WIDTH: usize = N / G;
const REFINEMENTS: usize = 3;

// Shortest augmenting path algorithm for the dense linear assignment problem.
// Indices 1..=S denote slots and words; column zero starts a new augmenting path.
fn assignment<const S: usize>(cost: &[[f64; S]; S]) -> [usize; S] {
    let mut u = vec![0.; S + 1];
    let mut v = vec![0.; S + 1];
    let mut owner = vec![0; S + 1];
    let mut parent = vec![0; S + 1];
    let mut distance = vec![0.; S + 1];
    let mut used = vec![false; S + 1];
    for slot in 1..=S {
        owner[0] = slot;
        distance.fill(f64::INFINITY);
        used.fill(false);
        let mut column = 0;
        loop {
            used[column] = true;
            let row = owner[column];
            let mut delta = f64::INFINITY;
            let mut next = 0;
            for j in 1..=S {
                if used[j] {
                    continue;
                }
                let reduced = cost[row - 1][j - 1] - u[row] - v[j];
                if reduced < distance[j] {
                    distance[j] = reduced;
                    parent[j] = column;
                }
                if distance[j] < delta {
                    delta = distance[j];
                    next = j;
                }
            }
            for j in 0..=S {
                if used[j] {
                    u[owner[j]] += delta;
                    v[j] -= delta;
                } else {
                    distance[j] -= delta;
                }
            }
            column = next;
            if owner[column] == 0 {
                break;
            }
        }
        while column != 0 {
            let prev = parent[column];
            owner[column] = owner[prev];
            column = prev;
        }
    }
    let mut out = [0; S];
    for j in 1..=S {
        out[owner[j] - 1] = j - 1;
    }
    out
}

fn match_block<const S: usize>(sums: &[Vec<f64>; S], features: &[Vec<f64>; S]) -> [usize; S] {
    if sums[0].len() == 1 {
        // For a scalar projection the opposite sorted order minimizes the sum of products.
        let mut a: [usize; S] = array::from_fn(|i| i);
        let mut b = a;
        a.sort_by(|&i, &j| sums[i][0].total_cmp(&sums[j][0]));
        b.sort_by(|&i, &j| features[j][0].total_cmp(&features[i][0]));
        let mut result = [0; S];
        for (i, j) in a.into_iter().zip(b) {
            result[i] = j;
        }
        result
    } else {
        assignment(&array::from_fn(|i| {
            array::from_fn(|j| inner(&sums[i], &features[j]))
        }))
    }
}

/// All refinements reuse the same group projections. Keep a permutation of
/// the original words in each group, hence a uniform slot keeps its marginal.
fn fit<const S: usize, const H: usize>(panel: &[Row; S], refs: &[Row]) -> [Row; S] {
    const {
        assert!(H >= G && N.is_multiple_of(H));
    }
    let width = N / H;
    let center = mean(panel);
    let features: Vec<[Vec<f64>; S]> = (0..H)
        .map(|g| {
            let start = g * width;
            array::from_fn(|a| {
                let mut difference = [0.; WIDTH];
                for j in 0..width {
                    difference[j] = panel[a][start + j] - center[start + j];
                }
                refs.iter()
                    .map(|r| inner(&difference[..width], &r[start..start + width]))
                    .collect()
            })
        })
        .collect();
    let energy: [f64; H] = array::from_fn(|g| features[g].iter().map(|x| inner(x, x)).sum());
    let mut order: [usize; H] = array::from_fn(|g| g);
    order.sort_by(|&g, &h| energy[h].total_cmp(&energy[g]));
    let mut words = [[0; S]; H];
    let mut sums: [Vec<f64>; S] = array::from_fn(|_| vec![0.; refs.len()]);
    for pass in 0..=REFINEMENTS {
        let mut changed = false;
        for &g in &order {
            if pass > 0 {
                for (s, &old) in sums.iter_mut().zip(&words[g]) {
                    for (x, y) in s.iter_mut().zip(&features[g][old]) {
                        *x -= y;
                    }
                }
            }
            let assign = match_block(&sums, &features[g]);
            changed |= assign != words[g];
            words[g] = assign;
            for (s, &word) in sums.iter_mut().zip(&assign) {
                for (x, y) in s.iter_mut().zip(&features[g][word]) {
                    *x += y;
                }
            }
        }
        if !changed {
            break;
        }
        order.reverse();
    }
    array::from_fn(|slot| array::from_fn(|j| panel[words[j / width][slot]][j]))
}

// Each of the input digits is uniform on 0..8 and independent of the pool
// jitter. Two digits give a single uniform index for up to 64 candidate slots.
fn slot<const S: usize>(digits: &[usize; G]) -> usize {
    const {
        assert!(S.is_power_of_two() && S <= 64);
    }
    (digits[0] + 8 * digits[1]) % S
}

pub struct Draw<const S: usize> {
    pub left: Vec<Row>,
    pub right: Vec<Row>,
    pub left_panels: Vec<[Row; S]>,
    pub right_panels: Vec<[Row; S]>,
}

/// The reference rows and all candidate panels are in the same contraction
/// order. Right pool randomness and its final slot must be fresh relative
/// to the left draw; neither is used in fitting the left.
pub fn round<const S: usize>(
    panels: &[[Row; S]],
    right_input: &[Row],
    digits: &[[usize; G]],
) -> Draw<S> {
    round_tiled::<S, G>(panels, right_input, digits)
}

/// Finer tiles can use separate matchings when every slot has the same
/// physical group scale. Variable-scale codebook words must stay intact.
pub(super) fn round_tiled<const S: usize, const H: usize>(
    panels: &[[Row; S]],
    right_input: &[Row],
    digits: &[[usize; G]],
) -> Draw<S> {
    assert!(
        !right_input.is_empty() && panels.len() > right_input.len() && panels.len() == digits.len()
    );
    let split = panels.len() - right_input.len();
    let (a, b) = panels.split_at(split);
    let left_panels: Vec<_> = a.iter().map(|p| fit::<S, H>(p, right_input)).collect();
    let left: Vec<_> = left_panels
        .iter()
        .zip(&digits[..split])
        .map(|(p, u)| p[slot::<S>(u)])
        .collect();
    let right_panels: Vec<_> = b.iter().map(|p| fit::<S, H>(p, &left)).collect();
    let right = right_panels
        .iter()
        .zip(&digits[split..])
        .map(|(p, u)| p[slot::<S>(u)])
        .collect();
    Draw {
        left,
        right,
        left_panels,
        right_panels,
    }
}

#[cfg(test)]
#[path = "sequential_tests.rs"]
mod tests;
