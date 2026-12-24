//! Functions of the quotient `x`, their two bases, and the linear changes made to them.
//!
//! A function of `x` takes a row of the stream for each of the 97 values. Less its mean over `x` it lies in a space of
//! 96 dimensions. The waves `cos, sin(2πk x / 97)`, `k = 1..48`, are a basis of it, and so are the characters
//! `cos, sin(2πk log x / 96)`, `k = 1..48` (one function for `k = 48`), zero at `x = 0`, together with the function
//! that tells `x = 0` from the rest. A change is a 97 × 97 matrix that is added: `F ← F + change · F`.

use crate::task::{MODULUS, Task, UNITS, mix};
use std::f64::consts::TAU;

/// The frequencies of either basis, a frequency and its mirror counted as one.
pub const FREQUENCIES: usize = 48;
/// The dimensions of the functions of `x` whose mean is 0.
pub const DIMENSIONS: usize = MODULUS - 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Basis {
    Characters,
    Waves,
}

impl Basis {
    pub fn name(self) -> &'static str {
        match self {
            Basis::Characters => "characters",
            Basis::Waves => "waves",
        }
    }

    /// The phase that the shift `amount` gives frequency `frequency`: `x → 5^amount x` or `x → x + amount`.
    pub fn phase(self, frequency: usize, amount: usize) -> f64 {
        let period = match self {
            Basis::Characters => UNITS,
            Basis::Waves => MODULUS,
        };
        TAU * (frequency * amount % period) as f64 / period as f64
    }

    /// The real dimensions of a frequency.
    pub fn width(self, frequency: usize) -> usize {
        if self == Basis::Characters && frequency == UNITS / 2 { 1 } else { 2 }
    }

    /// An orthonormal basis of real functions for one frequency.
    fn directions(self, task: &Task, frequency: usize) -> Vec<Vec<f64>> {
        let function = |shape: fn(f64) -> f64| -> Vec<f64> {
            (0..MODULUS)
                .map(|value| match self {
                    Basis::Characters if value == 0 => 0.0,
                    Basis::Characters => shape(self.phase(frequency, task.logarithm[value])),
                    Basis::Waves => shape(self.phase(frequency, value)),
                })
                .collect()
        };
        let mut directions = vec![function(f64::cos)];
        if self.width(frequency) == 2 {
            directions.push(function(f64::sin));
        }
        for direction in &mut directions {
            let size = dot(direction, direction).sqrt();
            direction.iter_mut().for_each(|value| *value /= size);
        }
        directions
    }

    /// An orthonormal basis of the span of the `frequencies`.
    pub fn span(self, task: &Task, frequencies: &[usize]) -> Vec<Vec<f64>> {
        frequencies.iter().flat_map(|&frequency| self.directions(task, frequency)).collect()
    }
}

pub fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(left, right)| left * right).sum()
}

/// A function of `x`, less its mean: `channels` values for each of the 97.
pub struct Function {
    channels: usize,
    values: Vec<f32>,
    /// The inner products of the rows of every two values of `x`.
    products: Vec<f64>,
}

impl Function {
    /// `sums[x]` is the sum of `count` rows.
    pub fn new(mut sums: Vec<f64>, count: usize) -> Self {
        let channels = sums.len() / MODULUS;
        for channel in 0..channels {
            let mean = (0..MODULUS).map(|value| sums[value * channels + channel]).sum::<f64>() / MODULUS as f64;
            (0..MODULUS).for_each(|value| {
                let entry = &mut sums[value * channels + channel];
                *entry = (*entry - mean) / count as f64;
            });
        }
        let row = |value: usize| &sums[value * channels..][..channels];
        let mut products = vec![0.0; MODULUS * MODULUS];
        for left in 0..MODULUS {
            for right in 0..=left {
                let product = dot(row(left), row(right));
                (products[left * MODULUS + right], products[right * MODULUS + left]) = (product, product);
            }
        }
        Self { channels, values: sums.iter().map(|&value| value as f32).collect(), products }
    }

    /// The sum of squares of the function, over `x` and the channels.
    pub fn size(&self) -> f64 {
        (0..MODULUS).map(|value| self.products[value * (MODULUS + 1)]).sum()
    }

    /// The part of [`Self::size`] in a direction of length 1.
    pub fn along(&self, direction: &[f64]) -> f64 {
        self.products
            .as_chunks::<MODULUS>()
            .0
            .iter()
            .zip(direction)
            .map(|(row, weight)| weight * dot(row, direction))
            .sum()
    }

    /// The part of [`Self::size`] in each frequency, 1 to 48.
    pub fn spectrum(&self, task: &Task, basis: Basis) -> Vec<f64> {
        (1..=FREQUENCIES)
            .map(|frequency| basis.directions(task, frequency).iter().map(|direction| self.along(direction)).sum())
            .collect()
    }

    /// `change · F`.
    pub fn changed(&self, change: &Change) -> Vec<f32> {
        let mut result = vec![0.0f32; self.values.len()];
        for (row, weights) in result.chunks_exact_mut(self.channels).zip(change.0.as_chunks::<MODULUS>().0) {
            for (from, &weight) in self.values.chunks_exact(self.channels).zip(weights) {
                let weight = weight as f32;
                row.iter_mut().zip(from).for_each(|(sum, value)| *sum = weight.mul_add(*value, *sum));
            }
        }
        result
    }

    /// The share of [`Self::size`] that is left after the change.
    pub fn left(&self, change: &Change) -> f64 {
        let square: f64 = (0..MODULUS)
            .map(|value| {
                let mut row = change.0[value * MODULUS..][..MODULUS].to_vec();
                row[value] += 1.0;
                self.along(&row)
            })
            .sum();
        square / self.size()
    }
}

/// The frequencies by falling size, 1 to 48.
pub fn ranked(spectrum: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (1..=spectrum.len()).collect();
    order.sort_by(|&left, &right| spectrum[right - 1].total_cmp(&spectrum[left - 1]));
    order
}

/// The smallest number of frequencies that together hold `share` of the spectrum.
pub fn needed(spectrum: &[f64], share: f64) -> usize {
    let (total, mut held) = (spectrum.iter().sum::<f64>(), 0.0);
    let order = ranked(spectrum);
    order.iter().take_while(|&&frequency| (held < share * total, held += spectrum[frequency - 1]).0).count()
}

/// A 97 × 97 matrix `change`: the function `F` becomes `F + change · F`.
#[derive(Clone)]
pub struct Change(pub Vec<f64>);

impl Change {
    pub fn nothing() -> Self {
        Self(vec![0.0; MODULUS * MODULUS])
    }

    /// Adds `weight · left rightᵀ`.
    fn add(&mut self, weight: f64, left: &[f64], right: &[f64]) {
        for (row, left) in self.0.as_chunks_mut::<MODULUS>().0.iter_mut().zip(left) {
            row.iter_mut().zip(right).for_each(|(entry, right)| *entry += weight * left * right);
        }
    }

    /// Takes away everything that depends on `x`.
    pub fn remove_all() -> Self {
        let mut change = Self::nothing();
        (0..MODULUS).for_each(|value| change.0[value * (MODULUS + 1)] = -1.0);
        change.0.iter_mut().for_each(|entry| *entry += 1.0 / MODULUS as f64);
        change
    }

    /// Takes away the span of orthonormal directions, each by its `amount` (1: the whole of it).
    pub fn remove(directions: &[Vec<f64>], amounts: &[f64]) -> Self {
        let mut change = Self::nothing();
        directions.iter().zip(amounts).for_each(|(direction, amount)| change.add(-amount, direction, direction));
        change
    }

    /// Takes away everything but the span of orthonormal directions, of which each keeps its `amount`.
    pub fn keep(directions: &[Vec<f64>], amounts: &[f64]) -> Self {
        let mut change = Self::remove_all();
        directions.iter().zip(amounts).for_each(|(direction, amount)| change.add(*amount, direction, direction));
        change
    }

    /// Turns each of the `frequencies` by its phase: its coefficient is multiplied by `e^(i phase)`.
    pub fn turn(task: &Task, basis: Basis, frequencies: &[usize], phases: &[f64]) -> Self {
        let mut change = Self::nothing();
        for (&frequency, &phase) in frequencies.iter().zip(phases) {
            let directions = basis.directions(task, frequency);
            let (cosine, sine) = (phase.cos() - 1.0, phase.sin());
            directions.iter().for_each(|direction| change.add(cosine, direction, direction));
            // cos(θ + φ) = cos φ cos θ − sin φ sin θ and sin(θ + φ) = cos φ sin θ + sin φ cos θ.
            if let [even, odd] = &directions[..] {
                change.add(-sine, odd, even);
                change.add(sine, even, odd);
            }
        }
        change
    }

    /// The turn that puts `F(5^amount x)` or `F(x + amount)` in the place of `F(x)` in the chosen frequencies.
    pub fn shift(task: &Task, basis: Basis, frequencies: &[usize], amount: usize) -> Self {
        let phases: Vec<f64> = frequencies.iter().map(|&frequency| basis.phase(frequency, amount)).collect();
        Self::turn(task, basis, frequencies, &phases)
    }

    /// Mixes the span of orthonormal directions by an orthogonal matrix, given by its rows.
    pub fn mix(directions: &[Vec<f64>], rotation: &[Vec<f64>]) -> Self {
        let mut change = Self::nothing();
        for (row, (target, weights)) in directions.iter().zip(rotation).enumerate() {
            for (column, (source, weight)) in directions.iter().zip(weights).enumerate() {
                change.add(weight - f64::from(u8::from(row == column)), target, source);
            }
        }
        change
    }
}

/// Random numbers of SplitMix64.
pub struct Random(pub u64);

impl Random {
    pub fn number(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(1);
        mix(self.0)
    }

    pub fn below(&mut self, bound: usize) -> usize {
        (self.number() % bound as u64) as usize
    }

    /// Uniform in (0, 1].
    pub fn unit(&mut self) -> f64 {
        ((self.number() >> 11) + 1) as f64 / 2f64.powi(53)
    }

    pub fn normal(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (TAU * self.unit()).cos()
    }

    pub fn shuffle<Item>(&mut self, items: &mut [Item]) {
        (1..items.len()).rev().for_each(|last| items.swap(last, self.below(last + 1)));
    }

    /// A unit vector of `length` entries at right angles to the orthonormal `others`, uniform among those.
    fn direction(&mut self, length: usize, others: &[&[f64]]) -> Vec<f64> {
        let mut direction: Vec<f64> = (0..length).map(|_| self.normal()).collect();
        for _ in 0..2 {
            for other in others {
                let overlap = dot(&direction, other);
                direction.iter_mut().zip(*other).for_each(|(value, other)| *value -= overlap * other);
            }
        }
        let size = dot(&direction, &direction).sqrt();
        direction.iter_mut().for_each(|value| *value /= size);
        direction
    }

    /// Adds a random direction of functions of `x` with mean 0 at right angles to those already there.
    fn extend(&mut self, directions: &mut Vec<Vec<f64>>) {
        let constant = vec![(MODULUS as f64).sqrt().recip(); MODULUS];
        let mut others: Vec<&[f64]> = directions.iter().map(Vec::as_slice).collect();
        others.push(&constant);
        let direction = self.direction(MODULUS, &others);
        directions.push(direction);
    }

    /// A random space of functions of `x` of the given dimension, as an orthonormal basis.
    pub fn space(&mut self, dimensions: usize) -> Vec<Vec<f64>> {
        let mut directions = Vec::new();
        (0..dimensions).for_each(|_| self.extend(&mut directions));
        directions
    }

    /// Random directions until they hold `size` of the function, each with what they hold of it; and of the last one
    /// the part that is still missing.
    pub fn space_of_size(&mut self, function: &Function, size: f64) -> (Vec<Vec<f64>>, f64, f64) {
        let (mut directions, mut held) = (Vec::new(), 0.0);
        loop {
            self.extend(&mut directions);
            let part = function.along(&directions[directions.len() - 1]);
            if held + part >= size || directions.len() == DIMENSIONS {
                return (directions, ((size - held) / part).clamp(0.0, 1.0), part);
            }
            held += part;
        }
    }

    /// An orthogonal matrix uniform among all of them, by its rows.
    pub fn rotation(&mut self, dimensions: usize) -> Vec<Vec<f64>> {
        let mut rows: Vec<Vec<f64>> = Vec::new();
        for _ in 0..dimensions {
            let others: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            let row = self.direction(dimensions, &others);
            rows.push(row);
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERY: [usize; FREQUENCIES] = {
        let mut every = [0; FREQUENCIES];
        let mut index = 0;
        while index < FREQUENCIES {
            every[index] = index + 1;
            index += 1;
        }
        every
    };

    fn synthetic(seed: u64, channels: usize) -> Function {
        let mut random = Random(seed);
        Function::new((0..MODULUS * channels).map(|_| random.normal()).collect(), 1)
    }

    fn close(left: &Change, right: &Change) {
        let gap = left.0.iter().zip(&right.0).map(|(left, right)| (left - right).abs()).fold(0.0, f64::max);
        assert!(gap < 1e-12, "{gap}");
    }

    fn whole(count: usize) -> Vec<f64> {
        vec![1.0; count]
    }

    /// All 48 waves are everything that depends on `x`; all 48 characters are, with the function that tells `x = 0`.
    #[test]
    fn all_of_either_basis_is_everything() {
        let task = Task::new(0, 0);
        let waves = Basis::Waves.span(&task, &EVERY);
        assert_eq!(waves.len(), DIMENSIONS);
        close(&Change::remove(&waves, &whole(waves.len())), &Change::remove_all());
        let mut characters = Basis::Characters.span(&task, &EVERY);
        assert_eq!(characters.len(), DIMENSIONS - 1);
        let mut zero = vec![-1.0; MODULUS];
        zero[0] = UNITS as f64;
        let size = dot(&zero, &zero).sqrt();
        characters.push(zero.into_iter().map(|value| value / size).collect());
        close(&Change::remove(&characters, &whole(characters.len())), &Change::remove_all());
        let random = Random(3).space(DIMENSIONS);
        close(&Change::remove(&random, &whole(DIMENSIONS)), &Change::remove_all());
    }

    #[test]
    fn keeping_all_or_turning_by_nothing_changes_nothing() {
        let task = Task::new(0, 0);
        let waves = Basis::Waves.span(&task, &EVERY);
        close(&Change::keep(&waves, &whole(waves.len())), &Change::nothing());
        for basis in [Basis::Characters, Basis::Waves] {
            close(&Change::shift(&task, basis, &EVERY, 0), &Change::nothing());
            close(&Change::turn(&task, basis, &[3, 48], &[0.0, 0.0]), &Change::nothing());
        }
        let identity: Vec<Vec<f64>> =
            (0..5).map(|row| (0..5).map(|column| f64::from(u8::from(row == column))).collect()).collect();
        close(&Change::mix(&Random(1).space(5), &identity), &Change::nothing());
    }

    /// Turning every character by `5^amount` puts `F(5^amount x)` in the place of `F(x)`, turning every wave by
    /// `amount` puts `F(x + amount)` there.
    #[test]
    fn turning_all_is_a_shift() {
        let task = Task::new(0, 0);
        let function = synthetic(5, 3);
        for amount in [1, 37, 48] {
            for basis in [Basis::Characters, Basis::Waves] {
                let turned = function.changed(&Change::shift(&task, basis, &EVERY, amount));
                for value in 0..MODULUS {
                    let from = match basis {
                        Basis::Characters => task.power[amount] * value % MODULUS,
                        Basis::Waves => (value + amount) % MODULUS,
                    };
                    for channel in 0..3 {
                        let now = function.values[value * 3 + channel] + turned[value * 3 + channel];
                        assert!((now - function.values[from * 3 + channel]).abs() < 1e-5);
                    }
                }
            }
        }
    }

    /// Removing a wave from that wave leaves nothing, and a character keeps most of itself without any one wave.
    #[test]
    fn a_wave_is_one_wave_and_many_characters() {
        let task = Task::new(0, 0);
        let wave = Function::new((0..MODULUS).map(|value| Basis::Waves.phase(7, value).cos()).collect(), 1);
        let spectrum = wave.spectrum(&task, Basis::Waves);
        assert!((spectrum[6] / wave.size() - 1.0).abs() < 1e-9);
        assert_eq!((needed(&spectrum, 0.9), ranked(&spectrum)[0]), (1, 7));
        assert!(needed(&wave.spectrum(&task, Basis::Characters), 0.9) > 20);
        let span = Basis::Waves.span(&task, &[7]);
        assert!(wave.left(&Change::remove(&span, &[1.0, 1.0])) < 1e-12);
        let span = Basis::Characters.span(&task, &[7]);
        assert!(wave.left(&Change::remove(&span, &[1.0, 1.0])) > 0.9);
    }

    #[test]
    fn random_spaces_take_what_was_asked() {
        let function = synthetic(9, 4);
        let mut random = Random(2);
        for share in [0.05, 0.4, 0.9] {
            let (directions, missing, _) = random.space_of_size(&function, share * function.size());
            let mut amounts = whole(directions.len());
            *amounts.last_mut().unwrap() = 1.0 - (1.0 - missing).sqrt();
            assert!((function.left(&Change::remove(&directions, &amounts)) - (1.0 - share)).abs() < 1e-9);
            *amounts.last_mut().unwrap() = missing.sqrt();
            assert!((function.left(&Change::keep(&directions, &amounts)) - share).abs() < 1e-9);
        }
        let rotation = random.rotation(6);
        let directions = random.space(6);
        assert!((function.left(&Change::mix(&directions, &rotation)) - 1.0).abs() < 0.5);
        for (index, row) in rotation.iter().enumerate() {
            for (other, column) in rotation.iter().enumerate() {
                assert!((dot(row, column) - f64::from(u8::from(index == other))).abs() < 1e-12);
            }
        }
    }
}
