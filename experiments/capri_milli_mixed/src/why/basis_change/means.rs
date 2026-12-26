//! What one pass over the whole table leaves of a network: the means by `x` and `c` of its states, of its units and of its
//! scores, and the units' best lines and parabolas.

use super::function::{Basis, Spectrum, centered, functions_of, power, projected};
use super::network::{Change, Curve, Network, Pairs, Run, product};
use crate::model::{P, POSITIONS, ROW_EPS};

/// Sums of the powers of a unit's input, 0 to 4, of its output times 1, the input and its square, and of the output's square.
#[derive(Clone, Copy, Default)]
pub struct Moments([f64; 9]);

impl Moments {
    pub fn add(&mut self, input: f32, output: f32) {
        let (n, y) = (f64::from(input), f64::from(output));
        let square = n * n;
        for (sum, term) in
            self.0.iter_mut().zip([1.0, n, square, square * n, square * square, y, y * n, y * square, y * y])
        {
            *sum += term;
        }
    }

    pub fn merge(&mut self, other: &Moments) {
        self.0.iter_mut().zip(other.0).for_each(|(a, b)| *a += b);
    }

    pub fn mean_output(&self) -> f64 {
        self.0[5] / self.0[0]
    }

    /// The least-squares polynomial of degree 1 or 2.
    pub fn fit(&self, degree: usize) -> [f32; 3] {
        let size = degree + 1;
        let mut rows: Vec<Vec<f64>> =
            (0..size).map(|i| (0..size).map(|j| self.0[i + j]).chain([self.0[5 + i]]).collect()).collect();
        for i in 0..size {
            let pivot = (i..size).max_by(|&a, &b| rows[a][i].abs().total_cmp(&rows[b][i].abs())).unwrap_or(i);
            rows.swap(i, pivot);
            let lead = rows[i].clone();
            for (j, row) in rows.iter_mut().enumerate() {
                if j != i && lead[i].abs() > 1e-12 {
                    let factor = row[i] / lead[i];
                    row.iter_mut().zip(&lead).for_each(|(a, b)| *a -= factor * b);
                }
            }
        }
        let mut out = [0f32; 3];
        for i in 0..size {
            out[i] = if rows[i][i].abs() > 1e-12 { (rows[i][size] / rows[i][i]) as f32 } else { 0.0 };
        }
        out
    }
}

/// What the pass keeps of the pairs of one `x`.
struct OfQuotient {
    states_b: Vec<Vec<f64>>,
    states: Vec<Vec<f64>>,
    softmax: Vec<Vec<f64>>,
    softmax_squares: Vec<Vec<f64>>,
    sizes: Vec<[f64; 2]>,
    softmax_b: Vec<Vec<f64>>,
    inputs: Vec<Vec<f64>>,
    input_squares: Vec<f64>,
    fired: Vec<Vec<f64>>,
    scores: Vec<f64>,
    power: f64,
    moments: Vec<Vec<Moments>>,
    moments_b: Vec<Vec<Moments>>,
    acts_b: Vec<Vec<f64>>,
}

pub struct Means {
    /// By state at `b`, `97 × width`.
    pub states_b: Vec<Vec<f32>>,
    /// By state at `c`, `97 × 97 × width`.
    pub states: Vec<Vec<f32>>,
    /// By block at `c`, `97 × heads × 3`, of each `c`.
    pub softmax: Vec<Vec<f32>>,
    /// By block at `b`, heads by the sources `a` and `b`.
    pub softmax_b: Vec<Vec<f32>>,
    /// By block, the variance of each head's weights over the triples, heads by source.
    pub softmax_variance: Vec<Vec<f64>>,
    /// By write at `c`, the mean root mean square and its deviation.
    pub sizes: Vec<[f64; 2]>,
    /// By block, the inputs of the units at `c`, `97 × 97 × ffn`, and of the last block the variance over the triples.
    pub inputs: Vec<Vec<f32>>,
    pub input_variance: Vec<f64>,
    /// By block, their outputs over the write's root mean square, `97 × 97 × ffn`.
    pub fired: Vec<Vec<f32>>,
    /// The centered scores by `x`, `c` and candidate, and the mean square of a triple's centered scores, summed over candidates.
    pub scores: Vec<f32>,
    pub power: f64,
    /// By block and unit, at `c` and at `b`.
    pub moments: Vec<Vec<Moments>>,
    pub moments_b: Vec<Vec<Moments>>,
    /// By block, what the units give at `b`, `97 × ffn`.
    pub acts_b: Vec<Vec<f32>>,
}

fn add(sums: &mut [f64], values: &[f32]) {
    sums.iter_mut().zip(values).for_each(|(sum, value)| *sum += f64::from(*value));
}

impl Means {
    pub fn of(network: &Network, threads: usize, pairs: &Pairs) -> Self {
        let shape = network.shape;
        let (width, ffn, layers, weights) = (shape.width, shape.ffn, shape.layers, shape.heads * POSITIONS);
        let last = layers - 1;
        let make = |_| OfQuotient {
            states_b: vec![vec![0.0; width]; 2 * layers + 1],
            states: vec![vec![0.0; P * width]; 2 * layers + 1],
            softmax: vec![vec![0.0; P * weights]; layers],
            softmax_squares: vec![vec![0.0; weights]; layers],
            sizes: vec![[0.0; 2]; 2 * layers],
            softmax_b: vec![vec![0.0; shape.heads * 2]; layers],
            inputs: vec![vec![0.0; P * ffn]; layers],
            input_squares: vec![0.0; ffn],
            fired: vec![vec![0.0; P * ffn]; layers],
            scores: vec![0.0; P * P],
            power: 0.0,
            moments: vec![vec![Moments::default(); ffn]; layers],
            moments_b: vec![vec![Moments::default(); ffn]; layers],
            acts_b: vec![vec![0.0; ffn]; layers],
        };
        let visit = |kept: &mut OfQuotient, run: &Run| {
            for i in 0..=2 * layers {
                add(&mut kept.states_b[i], &run.states_b[i]);
                add(&mut kept.states[i], &run.states[i]);
            }
            for l in 0..layers {
                add(&mut kept.softmax[l], &run.weights[l]);
                for row in run.weights[l].chunks_exact(weights) {
                    kept.softmax_squares[l].iter_mut().zip(row).for_each(|(sum, p)| *sum += f64::from(*p).powi(2));
                }
                for (moments, (input, act)) in
                    kept.moments_b[l].iter_mut().zip(run.inputs_b[l].iter().zip(&run.acts_b[l]))
                {
                    moments.add(*input, *act);
                }
                add(&mut kept.acts_b[l], &run.acts_b[l]);
                add(&mut kept.softmax_b[l], &run.weights_b[l]);
                add(&mut kept.inputs[l], &run.inputs[l]);
                for c in 0..P {
                    let size = f64::from(run.sizes[2 * l + 1][c]);
                    let part = c * ffn..(c + 1) * ffn;
                    kept.fired[l][part.clone()]
                        .iter_mut()
                        .zip(&run.acts[l][part])
                        .for_each(|(sum, y)| *sum += f64::from(*y) / size);
                }
                for (inputs, acts) in run.inputs[l].chunks_exact(ffn).zip(run.acts[l].chunks_exact(ffn)) {
                    kept.moments[l].iter_mut().zip(inputs.iter().zip(acts)).for_each(|(m, (n, y))| m.add(*n, *y));
                }
            }
            for (kept, sizes) in kept.sizes.iter_mut().zip(&run.sizes) {
                for size in sizes {
                    kept[0] += f64::from(*size);
                    kept[1] += f64::from(*size).powi(2);
                }
            }
            for row in run.inputs[last].chunks_exact(ffn) {
                kept.input_squares.iter_mut().zip(row).for_each(|(sum, n)| *sum += f64::from(*n).powi(2));
            }
            for c in 0..P {
                let scores = &run.scores[c * P..(c + 1) * P];
                let mean = scores.iter().sum::<f32>() / P as f32;
                for (sum, score) in kept.scores[c * P..].iter_mut().zip(scores) {
                    let score = f64::from(score - mean);
                    *sum += score;
                    kept.power += score * score;
                }
            }
        };
        let kept = network.fold(threads, pairs, &Change::default(), make, visit);
        let count = |x: usize| pairs.0[x].len() as f64;
        let triples = (pairs.count() * P) as f64;
        // The tables by `x` first are the parts of each `x` in a row.
        let table = |part: &dyn Fn(&OfQuotient) -> &[f64]| -> Vec<f32> {
            kept.iter()
                .enumerate()
                .flat_map(|(x, of)| part(of).iter().map(move |sum| (sum / count(x)) as f32))
                .collect()
        };
        let merged = |part: &dyn Fn(&OfQuotient) -> &Vec<Vec<Moments>>| {
            let mut out = vec![vec![Moments::default(); ffn]; layers];
            for of in &kept {
                for (l, units) in part(of).iter().enumerate() {
                    out[l].iter_mut().zip(units).for_each(|(a, b)| a.merge(b));
                }
            }
            out
        };
        let softmax: Vec<Vec<f32>> = (0..layers)
            .map(|l| {
                (0..P * weights)
                    .map(|i| (kept.iter().map(|of| of.softmax[l][i]).sum::<f64>() / pairs.count() as f64) as f32)
                    .collect()
            })
            .collect();
        let softmax_variance = (0..layers)
            .map(|l| {
                (0..weights)
                    .map(|i| {
                        let mean = (0..P).map(|c| f64::from(softmax[l][c * weights + i])).sum::<f64>() / P as f64;
                        kept.iter().map(|of| of.softmax_squares[l][i]).sum::<f64>() / triples - mean * mean
                    })
                    .collect()
            })
            .collect();
        let sizes = (0..2 * layers)
            .map(|i| {
                let sum = |j: usize| kept.iter().map(|of| of.sizes[i][j]).sum::<f64>() / triples;
                [sum(0), (sum(1) - sum(0).powi(2)).max(0.0).sqrt()]
            })
            .collect();
        let input_variance = (0..ffn)
            .map(|u| {
                let sum: f64 = kept.iter().map(|of| (0..P).map(|c| of.inputs[last][c * ffn + u]).sum::<f64>()).sum();
                kept.iter().map(|of| of.input_squares[u]).sum::<f64>() / triples - (sum / triples).powi(2)
            })
            .collect();
        Means {
            states_b: (0..=2 * layers).map(|i| table(&|of| &of.states_b[i])).collect(),
            states: (0..=2 * layers).map(|i| table(&|of| &of.states[i])).collect(),
            softmax,
            softmax_b: (0..layers)
                .map(|l| {
                    (0..shape.heads * 2)
                        .map(|i| (kept.iter().map(|of| of.softmax_b[l][i]).sum::<f64>() / pairs.count() as f64) as f32)
                        .collect()
                })
                .collect(),
            softmax_variance,
            sizes,
            inputs: (0..layers).map(|l| table(&|of| &of.inputs[l])).collect(),
            input_variance,
            fired: (0..layers).map(|l| table(&|of| &of.fired[l])).collect(),
            scores: table(&|of| &of.scores),
            power: kept.iter().map(|of| of.power).sum::<f64>() / triples,
            moments: merged(&|of| &of.moments),
            moments_b: merged(&|of| &of.moments_b),
            acts_b: (0..layers).map(|l| table(&|of| &of.acts_b[l])).collect(),
        }
    }

    /// The best polynomials of the units of a block.
    pub fn curves(moments: &[Moments], degree: usize) -> Curve {
        moments.iter().map(|m| m.fit(degree)).collect()
    }

    /// `1 − |S − F|² / |S|²` over the triples, for a formula of the centered scores by `x`, `c` and candidate.
    pub fn share(&self, formula: &[f32]) -> f64 {
        let (mut across, mut own) = (0.0, 0.0);
        for (score, foretold) in self.scores.iter().zip(formula) {
            across += f64::from(*score) * f64::from(*foretold);
            own += f64::from(*foretold).powi(2);
        }
        let pairs = (P * P) as f64;
        (2.0 * across - own) / pairs / self.power
    }

    /// The share when the formula may have one factor: the square of its cosine with the scores.
    pub fn likeness(&self, formula: &[f32]) -> f64 {
        let across: f64 =
            self.scores.iter().zip(formula).map(|(score, foretold)| f64::from(*score) * f64::from(*foretold)).sum();
        across * across / power(formula).max(1e-300) / (P * P) as f64 / self.power
    }
}

/// A table by `x`, `c` and column as a constant, a function of `x`, a function of `c`, of each column.
pub struct Additive {
    pub mean: Vec<f64>,
    /// `97 × columns` each, of mean 0.
    pub of_quotient: Vec<f32>,
    pub of_shift: Vec<f32>,
}

impl Additive {
    pub fn of(table: &[f32]) -> Self {
        let columns = table.len() / (P * P);
        let (mut by_quotient, mut by_shift) = (vec![0f64; P * columns], vec![0f64; P * columns]);
        for (i, row) in table.chunks_exact(columns).enumerate() {
            let (x, c) = (i / P, i % P);
            add(&mut by_quotient[x * columns..(x + 1) * columns], row);
            add(&mut by_shift[c * columns..(c + 1) * columns], row);
        }
        let mean: Vec<f64> =
            (0..columns).map(|j| (0..P).map(|x| by_quotient[x * columns + j]).sum::<f64>() / (P * P) as f64).collect();
        let less = |sums: &[f64]| {
            sums.iter().enumerate().map(|(i, sum)| (sum / P as f64 - mean[i % columns]) as f32).collect()
        };
        Additive { of_quotient: less(&by_quotient), of_shift: less(&by_shift), mean }
    }

    /// The table again, without what is no sum of the two.
    pub fn table(&self) -> Vec<f32> {
        let columns = self.mean.len();
        (0..P * P * columns)
            .map(|i| {
                let (row, j) = (i / columns, i % columns);
                self.mean[j] as f32 + self.of_quotient[row / P * columns + j] + self.of_shift[row % P * columns + j]
            })
            .collect()
    }

    /// With both functions in these waves alone.
    pub fn in_waves(&self, waves: &[usize]) -> Self {
        let functions = functions_of(Basis::Waves, waves);
        Additive {
            mean: self.mean.clone(),
            of_quotient: projected(&self.of_quotient, &functions),
            of_shift: projected(&self.of_shift, &functions),
        }
    }

    /// With each column's functions in the one wave that holds the most of both.
    pub fn in_one_wave(&self) -> Self {
        let columns = self.mean.len();
        let mut out =
            Additive { mean: self.mean.clone(), of_quotient: vec![0.0; P * columns], of_shift: vec![0.0; P * columns] };
        for j in 0..columns {
            let column = |table: &[f32]| -> Vec<f32> { table.iter().skip(j).step_by(columns).copied().collect() };
            let both: Vec<f32> =
                column(&self.of_quotient).into_iter().zip(column(&self.of_shift)).flat_map(|(a, b)| [a, b]).collect();
            let wave = Spectrum::of(&both, Basis::Waves).largest().0;
            let kept = projected(&both, &functions_of(Basis::Waves, &[wave]));
            for v in 0..P {
                (out.of_quotient[v * columns + j], out.of_shift[v * columns + j]) = (kept[2 * v], kept[2 * v + 1]);
            }
        }
        out
    }
}

/// The centered scores, by `x`, `c` and candidate, of the last feed-forward's write alone when its units read `input`, by SiLU or
/// by `curve`: `⟨row_q, γ RMSNorm(Down σ(input))⟩`.
pub fn scores_of_units(network: &Network, input: &[f32], curve: Option<&Curve>) -> Vec<f32> {
    let shape = network.shape;
    let (width, ffn) = (shape.width, shape.ffn);
    let mut out = Vec::with_capacity(P * P * P);
    let (mut acts, mut write) = (vec![0f32; ffn], vec![0f32; width]);
    for input in input.chunks_exact(ffn) {
        for (u, (act, &n)) in acts.iter_mut().zip(input).enumerate() {
            *act = curve.map_or_else(
                || shape.activation.of(f64::from(n)) as f32,
                |curve| curve[u][0] + n * (curve[u][1] + n * curve[u][2]),
            );
        }
        product(network.down(shape.layers - 1), &acts, &mut write);
        let size = (write.iter().map(|w| w * w).sum::<f32>() / width as f32 + ROW_EPS as f32).sqrt();
        let scores: Vec<f32> = network.rows[..P * width]
            .chunks_exact(width)
            .map(|row| network.gamma / size * row.iter().zip(&write).map(|(r, w)| r * w).sum::<f32>())
            .collect();
        let mean = scores.iter().sum::<f32>() / P as f32;
        out.extend(scores.iter().map(|score| score - mean));
    }
    out
}

/// The same with the stream that the units read, `97 × 97 × width`, added.
pub fn scores_of_block(network: &Network, stream: &[f32], input: &[f32]) -> Vec<f32> {
    let width = network.shape.width;
    let mut out = scores_of_units(network, input, None);
    for (scores, state) in out.chunks_exact_mut(P).zip(stream.chunks_exact(width)) {
        let read: Vec<f32> = network.rows[..P * width]
            .chunks_exact(width)
            .map(|row| row.iter().zip(state).map(|(r, s)| r * s).sum())
            .collect();
        let mean = read.iter().sum::<f32>() / P as f32;
        scores.iter_mut().zip(read).for_each(|(score, one)| *score += one - mean);
    }
    out
}

/// What each unit gives the scores of the candidates, `97 × ffn`, for an output of the root mean square of its write: `γ` times its
/// column of Down against the rows, less its mean.
pub fn units_on_candidates(network: &Network) -> Vec<f32> {
    let shape = network.shape;
    let (width, ffn) = (shape.width, shape.ffn);
    let down = network.down(shape.layers - 1);
    let mut table = vec![0f32; P * ffn];
    for (q, row) in network.rows[..P * width].chunks_exact(width).enumerate() {
        for u in 0..ffn {
            table[q * ffn + u] =
                network.gamma * row.iter().zip(&down[u * width..(u + 1) * width]).map(|(r, w)| r * w).sum::<f32>();
        }
    }
    centered(&table)
}

/// The mean of a table of the scores by the distance of the candidate from `x + c`.
pub fn clock(scores: &[f32]) -> Vec<f64> {
    let mut out = vec![0f64; P];
    for (i, score) in scores.iter().enumerate() {
        let (x, c, q) = (i / (P * P), i / P % P, i % P);
        out[(q + 2 * P - x - c) % P] += f64::from(*score) / (P * P) as f64;
    }
    out
}

/// The scores of a clock.
pub fn told_by(clock: &[f64]) -> Vec<f32> {
    (0..P * P * P).map(|i| clock[(i % P + 2 * P - i / (P * P) - i / P % P) % P] as f32).collect()
}

/// The share of the pairs `(x, c)` whose largest score is the answer's.
pub fn right(scores: &[f32]) -> f64 {
    let hit = |(i, row): (usize, &[f32])| {
        let answer = (i / P + i % P) % P;
        row.iter().enumerate().all(|(q, score)| q == answer || *score < row[answer])
    };
    scores.chunks_exact(P).enumerate().filter(|&row| hit(row)).count() as f64 / (P * P) as f64
}
