//! The models, what AdamW lowers on them, and which questions their weights answer.
//!
//! At a limit of AdamW all pairs `(a, b)` that have one quotient and are seen with the same summands have one code
//! (`RealFactors.rank_code_le`, `FreeLogits.code_eq_of_same_questions`). So for a set given by pairs `(a / b, c)` one row
//! stands for the `modulus - 1` pairs of a quotient, with that weight in the loss and in the penalty.

use crate::linear::{add_scaled, cholesky, dot, eigenvalues, solve_lower, solve_upper};
use crate::random::Random;
use std::f64::consts::TAU;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Model {
    /// Two real matrices and the given wave of the answer: `RealFactors.realOutput`.
    Wave,
    /// Two real matrices and a trained row for each summand and residue: `FreeLogits.bilinearLogit`.
    OwnReadout,
    /// Three-fold products of a number for the pair, the summand and the residue: `FreeLogits.sharedLogit`.
    SharedReadout,
}

/// Which pairs `(a / b, c)`, or which triples, are seen.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Seen {
    /// Every pair `(a / b, c)` with this probability.
    Pairs(f64),
    /// Every triple `(a, b, c)` with this probability.
    Triples(f64),
    /// The set of `RealFactors.mostPairs`: `c = 0` with the quotients `0`, `1` and `25`, all other `c` without `25`.
    Apart,
}

pub struct Problem {
    pub model: Model,
    pub modulus: usize,
    pub width: usize,
    /// The number of the pairs that a row stands for.
    pub weight: f64,
    /// The quotient of each row.
    pub quotients: Vec<usize>,
    /// For each row and summand the label, or nothing for a question that is not seen.
    pub labels: Vec<Option<usize>>,
    /// The number of the seen triples, times the `ε` of AdamW.
    pub strength: f64,
    pub decay: f64,
    /// The cosine and the sine of each residue.
    waves: Vec<[f64; 2]>,
}

pub struct Answers {
    pub seen: usize,
    pub seen_wrong: usize,
    pub hidden: usize,
    pub hidden_wrong: usize,
}

/// The factors of the diagonal blocks of the second derivative, one for each row of weights.
pub struct Blocks {
    width: usize,
    factors: Vec<f64>,
}

impl Blocks {
    fn each(&self, vector: &mut [f64], solve: impl Fn(&[f64], usize, &mut [f64])) {
        let blocks = self.factors.chunks_exact(self.width * self.width);
        for (lower, part) in blocks.zip(vector.chunks_exact_mut(self.width)) {
            solve(lower, self.width, part);
        }
    }

    pub fn solve_lower(&self, vector: &mut [f64]) {
        self.each(vector, solve_lower);
    }

    pub fn solve_upper(&self, vector: &mut [f64]) {
        self.each(vector, solve_upper);
    }
}

impl Problem {
    pub fn new(
        model: Model,
        modulus: usize,
        width: usize,
        seen: Seen,
        epsilon: f64,
        decay: f64,
        random: &mut Random,
    ) -> Self {
        let units = modulus - 1;
        let (weight, quotients): (f64, Vec<usize>) = match seen {
            Seen::Triples(_) => (1.0, (0..modulus * units).map(|pair| pair % modulus).collect()),
            _ => (units as f64, (0..modulus).collect()),
        };
        let mut labels = Vec::with_capacity(quotients.len() * modulus);
        for &quotient in &quotients {
            for summand in 0..modulus {
                let member = match seen {
                    Seen::Pairs(share) | Seen::Triples(share) => random.uniform() < share,
                    Seen::Apart if summand == 0 => [0, 1, 25].contains(&quotient),
                    Seen::Apart => quotient != 25,
                };
                labels.push(member.then_some((quotient + summand) % modulus));
            }
        }
        let strength = labels.iter().flatten().count() as f64 * weight * epsilon;
        let waves = (0..modulus).map(|residue| {
            let (sine, cosine) = (TAU * residue as f64 / modulus as f64).sin_cos();
            [cosine, sine]
        });
        Self { model, modulus, width, weight, quotients, labels, strength, decay, waves: waves.collect() }
    }

    /// The weights of `RealFactors.reflected` in the first two units: the summand `0` is turned over against the others, and the
    /// quotient `25` has a code that suits it.
    pub fn reflected(&self) -> Vec<f64> {
        let modulus = self.modulus;
        let mut weights = vec![0.0; self.size()];
        let (codes, readout) = weights.split_at_mut(self.quotients.len() * self.width);
        for (code, &quotient) in codes.chunks_exact_mut(self.width).zip(&self.quotients) {
            code[..2].copy_from_slice(&self.waves[if quotient == 25 { modulus - 24 } else { quotient }]);
        }
        for (summand, rows) in readout.chunks_exact_mut(2 * self.width).enumerate() {
            let [cosine, sine] = self.waves[if summand == 0 { 1 } else { summand }];
            let turn = if summand == 0 { -1.0 } else { 1.0 };
            rows[..2].copy_from_slice(&[cosine, -turn * sine]);
            rows[self.width..self.width + 2].copy_from_slice(&[sine, turn * cosine]);
        }
        weights
    }

    /// The numbers of a row of the table: two for a summand, or a logit for each summand and residue.
    fn outputs(&self) -> usize {
        self.modulus * if self.model == Model::Wave { 2 } else { self.modulus }
    }

    fn readout_rows(&self) -> usize {
        if self.model == Model::SharedReadout { 2 * self.modulus } else { self.outputs() }
    }

    pub fn size(&self) -> usize {
        (self.quotients.len() + self.readout_rows()) * self.width
    }

    /// The number of the pairs that the weight at `place` stands for.
    pub fn copies(&self, place: usize) -> f64 {
        if place < self.quotients.len() * self.width { self.weight } else { 1.0 }
    }

    /// The squared length of a direction, each row counted as often as it stands for a pair.
    pub fn squared_length(&self, direction: &[f64]) -> f64 {
        let (codes, readout) = direction.split_at(self.quotients.len() * self.width);
        self.weight * dot(codes, codes) + dot(readout, readout)
    }

    fn output(&self, point: &[f64], row: usize, output: &mut [f64]) {
        let (width, modulus) = (self.width, self.modulus);
        let (codes, readout) = point.split_at(self.quotients.len() * width);
        let code = &codes[row * width..(row + 1) * width];
        if self.model == Model::SharedReadout {
            let (summands, residues) = readout.split_at(modulus * width);
            for (summand, logits) in summands.chunks_exact(width).zip(output.chunks_exact_mut(modulus)) {
                let units: Vec<f64> = code.iter().zip(summand).map(|(first, second)| first * second).collect();
                for (logit, residue) in logits.iter_mut().zip(residues.chunks_exact(width)) {
                    *logit = dot(&units, residue);
                }
            }
        } else {
            for (entry, column) in output.iter_mut().zip(readout.chunks_exact(width)) {
                *entry = dot(code, column);
            }
        }
    }

    /// The loss of one row and its slopes in the outputs.
    fn row_loss(&self, row: usize, output: &[f64], slopes: &mut [f64]) -> f64 {
        slopes.fill(0.0);
        let modulus = self.modulus;
        let mut loss = 0.0;
        for summand in 0..modulus {
            let Some(label) = self.labels[row * modulus + summand] else { continue };
            if self.model == Model::Wave {
                for (part, wave) in self.waves[label].into_iter().enumerate() {
                    let error = output[2 * summand + part] - wave;
                    loss += 0.5 * self.weight * error * error;
                    slopes[2 * summand + part] = self.weight * error;
                }
            } else {
                let logits = &output[summand * modulus..(summand + 1) * modulus];
                let largest = logits.iter().copied().fold(f64::MIN, f64::max);
                let total: f64 = logits.iter().map(|logit| (logit - largest).exp()).sum();
                loss += self.weight * (total.ln() + largest - logits[label]);
                for (slope, logit) in slopes[summand * modulus..].iter_mut().zip(logits) {
                    *slope = self.weight * (logit - largest).exp() / total;
                }
                slopes[summand * modulus + label] -= self.weight;
            }
        }
        loss
    }

    /// The penalty `count ε Σ h`. Outside the box `decay |x| < 1` it is infinite.
    pub fn penalty(&self, point: &[f64]) -> f64 {
        let mut total = 0.0;
        for (place, value) in point.iter().enumerate() {
            let room = 1.0 - self.decay * value.abs();
            if room <= 0.0 {
                return f64::INFINITY;
            }
            total += self.copies(place) * (-value.abs() - room.ln() / self.decay);
        }
        self.strength * total
    }

    /// The first and the second derivative of the penalty in one weight.
    pub fn penalty_slopes(&self, place: usize, value: f64) -> (f64, f64) {
        let room = 1.0 - self.decay * value.abs();
        let scale = self.strength * self.copies(place) * self.decay;
        (scale * value / room, scale / (room * room))
    }

    /// The loss alone, without the penalty.
    pub fn loss(&self, point: &[f64]) -> f64 {
        let (mut output, mut slopes) = (vec![0.0; self.outputs()], vec![0.0; self.outputs()]);
        let rows = 0..self.quotients.len();
        rows.map(|row| {
            self.output(point, row, &mut output);
            self.row_loss(row, &output, &mut slopes)
        })
        .sum()
    }

    /// The energy `loss + count ε Σ h` that AdamW lowers, and its gradient. Outside the box `decay |x| < 1` it is infinite.
    pub fn energy(&self, point: &[f64], gradient: &mut [f64]) -> f64 {
        let (width, modulus, rows) = (self.width, self.modulus, self.quotients.len());
        let (mut output, mut slopes) = (vec![0.0; self.outputs()], vec![0.0; self.outputs()]);
        gradient.fill(0.0);
        let mut energy = 0.0;
        let (codes, readout) = point.split_at(rows * width);
        let (code_gradients, readout_gradient) = gradient.split_at_mut(rows * width);
        for row in 0..rows {
            self.output(point, row, &mut output);
            energy += self.row_loss(row, &output, &mut slopes);
            let code = &codes[row * width..(row + 1) * width];
            let code_gradient = &mut code_gradients[row * width..(row + 1) * width];
            if self.model == Model::SharedReadout {
                let (summands, residues) = readout.split_at(modulus * width);
                let (summand_gradients, residue_gradients) = readout_gradient.split_at_mut(modulus * width);
                for summand in 0..modulus {
                    if self.labels[row * modulus + summand].is_none() {
                        continue;
                    }
                    let place = summand * width..(summand + 1) * width;
                    let units: Vec<f64> =
                        code.iter().zip(&summands[place.clone()]).map(|(first, second)| first * second).collect();
                    let mut back = vec![0.0; width];
                    for residue in 0..modulus {
                        let slope = slopes[summand * modulus + residue];
                        let residue_place = residue * width..(residue + 1) * width;
                        add_scaled(slope, &residues[residue_place.clone()], &mut back);
                        add_scaled(slope, &units, &mut residue_gradients[residue_place]);
                    }
                    for unit in 0..width {
                        code_gradient[unit] += back[unit] * summands[place.start + unit];
                        summand_gradients[place.start + unit] += back[unit] * code[unit];
                    }
                }
            } else {
                for (column, &slope) in slopes.iter().enumerate() {
                    if slope != 0.0 {
                        let place = column * width..(column + 1) * width;
                        add_scaled(slope, &readout[place.clone()], code_gradient);
                        add_scaled(slope, code, &mut readout_gradient[place]);
                    }
                }
            }
        }
        for (place, (value, slope)) in point.iter().zip(gradient).enumerate() {
            *slope += self.penalty_slopes(place, *value).0;
        }
        energy + self.penalty(point)
    }

    /// The diagonal blocks of the second derivative of the energy, for two factors and the given wave.
    pub fn blocks(&self, point: &[f64]) -> Option<Blocks> {
        if self.model != Model::Wave {
            return None;
        }
        let (width, modulus, rows) = (self.width, self.modulus, self.quotients.len());
        let mut factors = vec![0.0; self.size() * width];
        let mut add = |block: usize, vector: &[f64]| {
            let matrix = &mut factors[block * width * width..(block + 1) * width * width];
            for (row, &entry) in vector.iter().enumerate() {
                add_scaled(self.weight * entry, &vector[..=row], &mut matrix[row * width..=row * width + row]);
            }
        };
        let row_of = |row: usize| &point[row * width..(row + 1) * width];
        for row in 0..rows {
            for summand in (0..modulus).filter(|summand| self.labels[row * modulus + summand].is_some()) {
                for column in [rows + 2 * summand, rows + 2 * summand + 1] {
                    add(row, row_of(column));
                    add(column, row_of(row));
                }
            }
        }
        for (block, matrix) in factors.chunks_exact_mut(width * width).enumerate() {
            for unit in 0..width {
                let place = block * width + unit;
                matrix[unit * width + unit] += self.penalty_slopes(place, point[place]).1;
            }
            cholesky(matrix, width);
        }
        Some(Blocks { width, factors })
    }

    /// How many singular values of the codes are above `1e-6` of the largest one.
    pub fn rank(&self, point: &[f64]) -> usize {
        let width = self.width;
        let mut gram = vec![0.0; width * width];
        for code in point[..self.quotients.len() * width].chunks_exact(width) {
            for (entry, row) in code.iter().zip(gram.chunks_exact_mut(width)) {
                add_scaled(*entry, code, row);
            }
        }
        let squares = eigenvalues(gram, width);
        let largest = squares.iter().copied().fold(0.0, f64::max);
        squares.iter().filter(|square| **square > 1e-12 * largest).count()
    }

    /// A question is answered when the right residue has the strictly largest score.
    pub fn answers(&self, point: &[f64]) -> Answers {
        let modulus = self.modulus;
        let mut output = vec![0.0; self.outputs()];
        let mut answers = Answers { seen: 0, seen_wrong: 0, hidden: 0, hidden_wrong: 0 };
        for (row, quotient) in self.quotients.iter().enumerate() {
            self.output(point, row, &mut output);
            for summand in 0..modulus {
                let score = |residue: usize| {
                    if self.model == Model::Wave {
                        dot(&output[2 * summand..2 * summand + 2], &self.waves[residue])
                    } else {
                        output[summand * modulus + residue]
                    }
                };
                let right = (quotient + summand) % modulus;
                let wrong = (0..modulus).any(|residue| residue != right && score(residue) >= score(right));
                if self.labels[row * modulus + summand].is_some() {
                    answers.seen += 1;
                    answers.seen_wrong += wrong as usize;
                } else {
                    answers.hidden += 1;
                    answers.hidden_wrong += wrong as usize;
                }
            }
        }
        answers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reflected_weights_have_a_low_loss_and_two_wrong_seen_pairs() {
        let problem = Problem::new(Model::Wave, 97, 2, Seen::Apart, 1e-8, 0.01, &mut Random(0));
        let weights = problem.reflected();
        let step = 2.0 - 2.0 * problem.waves[1][0];
        assert_eq!(problem.labels.iter().flatten().count(), 9219);
        assert!((problem.loss(&weights) - 96.0 * step).abs() < 1e-12);
        assert_eq!(problem.answers(&weights).seen_wrong, 2);
    }
}
