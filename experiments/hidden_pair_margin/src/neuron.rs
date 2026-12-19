//! One hidden neuron with the square activation, `(u(x) + v(c))² · w(q)`, and the search for the
//! neuron of unit norm that a weighting of the margins likes best.

use std::f64::consts::TAU;

/// The weights `u`, `v` and `w` of a neuron, `modulus` of each, of norm 1 together.
#[derive(Clone)]
pub struct Neuron(pub Vec<f64>);

/// A sequence of numbers that look random, the same for the same start.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// A number between −½ and ½.
    pub fn centered(&mut self) -> f64 {
        self.next() as f64 / u64::MAX as f64 - 0.5
    }

    /// `count` different numbers below `bound`.
    pub fn choose(&mut self, count: usize, bound: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..bound).collect();
        (0..count).map(|_| all.swap_remove(self.next() as usize % all.len())).collect()
    }
}

/// Scales `values` to the norm `norm`.
fn normalize(values: &mut [f64], norm: f64) {
    let scale = norm / values.iter().map(|value| value * value).sum::<f64>().sqrt().max(1e-300);
    values.iter_mut().for_each(|value| *value *= scale);
}

/// A weighting of the scores of every triple, `tensor[(x · p + c) · p + q]`; a neuron's value is the
/// sum of its scores so weighted.
pub struct Weighting {
    pub modulus: usize,
    pub tensor: Vec<f64>,
}

impl Weighting {
    pub fn zero(modulus: usize) -> Self {
        Weighting { modulus, tensor: vec![0.0; modulus * modulus * modulus] }
    }

    /// Adds `weight` times the margin of the pair `(x, c)` over the candidate at `distance` from its
    /// answer.
    pub fn add_margin(&mut self, (x, c): (usize, usize), distance: usize, weight: f64) {
        let modulus = self.modulus;
        let row = (x * modulus + c) * modulus;
        self.tensor[row + (x + c) % modulus] += weight;
        self.tensor[row + (x + c + distance) % modulus] -= weight;
    }

    /// The sum that [`Weighting::climb`] climbs, written out: the reference of its test.
    #[cfg(test)]
    pub fn value(&self, neuron: &Neuron) -> f64 {
        let modulus = self.modulus;
        let (inputs, output) = neuron.0.split_at(2 * modulus);
        let mut sum = 0.0;
        for x in 0..modulus {
            for c in 0..modulus {
                let row = &self.tensor[(x * modulus + c) * modulus..][..modulus];
                let vote: f64 = row.iter().zip(output).map(|(weight, score)| weight * score).sum();
                sum += (inputs[x] + inputs[modulus + c]).powi(2) * vote;
            }
        }
        sum
    }

    /// A local maximum of the value over neurons of norm 1, by turns: the best output weights for the
    /// input ones, then one step of the shifted power method on the input ones, whose shift keeps
    /// the value from falling. At a maximum the inputs hold two thirds of the square norm.
    pub fn climb(&self, mut neuron: Neuron, steps: usize) -> (f64, Neuron) {
        let modulus = self.modulus;
        let (input_norm, output_norm) = ((2.0f64 / 3.0).sqrt(), (1.0f64 / 3.0).sqrt());
        normalize(&mut neuron.0[..2 * modulus], input_norm);
        let mut shift = 0.0;
        let mut best = f64::NEG_INFINITY;
        let mut held = neuron.clone();
        for step in 0..steps {
            // The best output weights.
            let mut output = vec![0.0; modulus];
            for x in 0..modulus {
                for c in 0..modulus {
                    let square = (neuron.0[x] + neuron.0[modulus + c]).powi(2);
                    let row = &self.tensor[(x * modulus + c) * modulus..][..modulus];
                    output.iter_mut().zip(row).for_each(|(sum, weight)| *sum += square * weight);
                }
            }
            let value = output.iter().map(|value| value * value).sum::<f64>().sqrt() * output_norm;
            normalize(&mut output, output_norm);
            neuron.0[2 * modulus..].copy_from_slice(&output);
            if value < best * (1.0 - 1e-15) - 1e-300 && step > 0 {
                // The step was too long: from the last point again, with a larger shift.
                shift = f64::max(2.0 * shift, 0.5 * best.abs());
                neuron = held.clone();
                if shift > 1e6 * best.abs() {
                    break;
                }
            } else {
                let gain = value - best;
                best = value;
                held = neuron.clone();
                if gain.abs() < 1e-14 * best.abs() {
                    break;
                }
                // Never 0: the two inputs alone make eigenvalues of both signs, between which it would turn.
                shift = f64::max(0.9 * shift, 0.5 * best.abs());
            }
            // The gradient of the input weights is twice `inputs'`.
            let output = &neuron.0[2 * modulus..];
            let mut inputs = vec![0.0; 2 * modulus];
            for x in 0..modulus {
                for c in 0..modulus {
                    let row = &self.tensor[(x * modulus + c) * modulus..][..modulus];
                    let vote: f64 = row.iter().zip(output).map(|(weight, score)| weight * score).sum();
                    let pulled = vote * (neuron.0[x] + neuron.0[modulus + c]);
                    inputs[x] += pulled;
                    inputs[modulus + c] += pulled;
                }
            }
            let unit = shift / (input_norm * input_norm);
            inputs.iter_mut().zip(&neuron.0).for_each(|(sum, value)| *sum += unit * value);
            normalize(&mut inputs, input_norm);
            neuron.0[..2 * modulus].copy_from_slice(&inputs);
        }
        (best, held)
    }
}

/// The clock neuron of a frequency, with the phases of its two inputs in turns: the output's phase is
/// their sum.
pub fn clock_neuron(modulus: usize, frequency: usize, phases: (f64, f64)) -> Neuron {
    let wave = |value: usize, phase: f64| (TAU * ((frequency * value % modulus) as f64 / modulus as f64 + phase)).cos();
    let mut weights: Vec<f64> = (0..modulus).map(|x| wave(x, phases.0)).collect();
    weights.extend((0..modulus).map(|c| wave(c, phases.1)));
    weights.extend((0..modulus).map(|q| wave(q, phases.0 + phases.1)));
    normalize(&mut weights, 1.0);
    Neuron(weights)
}

/// The share of a neuron's square weights in its one best frequency, the same in `u`, `v` and `w`:
/// 1 for a clock neuron.
pub fn purity(modulus: usize, neuron: &Neuron) -> f64 {
    (1..=modulus / 2)
        .map(|frequency| {
            let mut power = 0.0;
            for part in neuron.0.chunks(modulus) {
                let (mut real, mut imaginary) = (0.0, 0.0);
                for (value, weight) in part.iter().enumerate() {
                    let angle = TAU * (frequency * value % modulus) as f64 / modulus as f64;
                    real += weight * angle.cos();
                    imaginary += weight * angle.sin();
                }
                power += 2.0 * (real * real + imaginary * imaginary) / modulus as f64;
            }
            power
        })
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On the uniform weighting of every margin the best neurons are the clock ones, of the value
    /// `√(2/27) / (√p (p − 1))` (Morwani et al., arXiv 2311.07568, Theorem 7), and the search from
    /// random starts finds no better one.
    #[test]
    fn the_uniform_weighting_likes_the_clock_neurons() {
        for modulus in [5, 7, 11] {
            let mut weighting = Weighting::zero(modulus);
            let cells = modulus * modulus * (modulus - 1);
            for pair in 0..modulus * modulus {
                for distance in 1..modulus {
                    weighting.add_margin((pair / modulus, pair % modulus), distance, 1.0 / cells as f64);
                }
            }
            let known = (2.0f64 / 27.0).sqrt() / ((modulus as f64).sqrt() * (modulus - 1) as f64);
            let clock = weighting.value(&clock_neuron(modulus, 2, (0.1, 0.27)));
            assert!((clock / known - 1.0).abs() < 1e-12, "{modulus}: {clock} {known}");
            let mut random = Random(1);
            let found = (0..200)
                .map(|_| weighting.climb(Neuron((0..3 * modulus).map(|_| random.centered()).collect()), 5000))
                .fold(
                    (0.0, 0.0),
                    |best, (value, neuron)| {
                        if value > best.0 { (value, purity(modulus, &neuron)) } else { best }
                    },
                );
            assert!((found.0 / known - 1.0).abs() < 1e-9, "{modulus}: {} {known}", found.0);
            assert!(found.1 > 1.0 - 1e-6, "{modulus}: purity {}", found.1);
        }
    }

    /// The search gives a neuron of norm 1 whose value is the one it names.
    #[test]
    fn the_search_names_its_neurons_value() {
        let (modulus, mut random) = (7, Random(3));
        let mut weighting = Weighting::zero(modulus);
        weighting.tensor.iter_mut().for_each(|weight| *weight = random.centered());
        let start = Neuron((0..3 * modulus).map(|_| random.centered()).collect());
        let (value, neuron) = weighting.climb(start, 5000);
        let norm: f64 = neuron.0.iter().map(|weight| weight * weight).sum();
        assert!((norm - 1.0).abs() < 1e-12 && (weighting.value(&neuron) - value).abs() < 1e-12);
        // No direction raises it.
        for _ in 0..100 {
            let mut near = neuron.clone();
            near.0.iter_mut().for_each(|weight| *weight += 1e-4 * random.centered());
            normalize(&mut near.0, 1.0);
            assert!(weighting.value(&near) <= value + 1e-11);
        }
    }
}
