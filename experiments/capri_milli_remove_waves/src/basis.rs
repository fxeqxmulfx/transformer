//! Functions of a number modulo 97 as vectors of 97 values, their two bases, and what is done to them.
//!
//! The functions with mean 0 have 96 dimensions. The additive waves `k = 1, …, 48` span them, a cosine and a sine each.
//! The characters `k = 1, …, 48` span 95 of them, the character 48 being its own mirror and real; they are 0 at 0.
//! What they leave is the contrast of the value at 0 with the mean of the others.

use crate::{
    spectrum::{FREQUENCIES, Gram, ORDER, Random, logarithms},
    split::MODULUS,
};
use std::f64::consts::TAU;

/// The values of a function at `0, …, 96`.
pub type Direction = Vec<f64>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Basis {
    Characters,
    Waves,
}

/// `x → factor · x` or `x → x + step`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shift {
    Times(usize),
    Plus(usize),
}

impl Shift {
    pub fn apply(self, value: usize) -> usize {
        match self {
            Self::Times(factor) => value * factor % MODULUS,
            Self::Plus(step) => (value + step) % MODULUS,
        }
    }
}

impl Basis {
    pub fn other(self) -> Self {
        match self {
            Self::Characters => Self::Waves,
            Self::Waves => Self::Characters,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Characters => "characters",
            Self::Waves => "waves",
        }
    }

    /// The shift that multiplies every component of this basis by a phase.
    pub fn shift(self, by: usize) -> Shift {
        match self {
            Self::Characters => Shift::Times(by),
            Self::Waves => Shift::Plus(by),
        }
    }

    /// The orthonormal directions of a frequency from 1 to 48: a cosine and a sine, or the real character 48.
    pub fn component(self, frequency: usize) -> Vec<Direction> {
        let logarithms = logarithms();
        let (period, turns): (usize, Vec<Option<usize>>) = match self {
            Self::Characters => (ORDER, (0..MODULUS).map(|value| (value > 0).then(|| logarithms[value])).collect()),
            Self::Waves => (MODULUS, (0..MODULUS).map(Some).collect()),
        };
        let real = 2 * frequency == period;
        let size = (if real { 1.0 } else { 2.0 } / period as f64).sqrt();
        let angle = |turn: usize| TAU * (frequency * turn % period) as f64 / period as f64;
        let direction = |wave: fn(f64) -> f64| -> Direction {
            turns.iter().map(|turn| turn.map_or(0.0, |turn| size * wave(angle(turn)))).collect()
        };
        if real { vec![direction(f64::cos)] } else { vec![direction(f64::cos), direction(f64::sin)] }
    }

    pub fn components(self, frequencies: &[usize]) -> Vec<Direction> {
        frequencies.iter().flat_map(|&frequency| self.component(frequency)).collect()
    }

    /// What has to stay when only some components of this basis are kept: the characters cannot say that a number is 0.
    pub fn always_kept(self) -> Vec<Direction> {
        match self {
            Self::Characters => vec![contrast_at_zero()],
            Self::Waves => vec![],
        }
    }
}

pub fn every_frequency() -> Vec<usize> {
    (1..=FREQUENCIES).collect()
}

pub fn contrast_at_zero() -> Direction {
    let order = ORDER as f64;
    let size = (order * MODULUS as f64).sqrt();
    (0..MODULUS).map(|value| if value == 0 { order / size } else { -1.0 / size }).collect()
}

fn product(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(left, right)| left * right).sum()
}

/// Makes the directions orthonormal, one after another.
pub fn orthonormal(directions: Vec<Direction>) -> Vec<Direction> {
    let mut done: Vec<Direction> = Vec::with_capacity(directions.len());
    for mut direction in directions {
        // Twice, against rounding.
        for _ in 0..2 {
            for other in &done {
                let share = product(&direction, other);
                direction.iter_mut().zip(other).for_each(|(value, other)| *value -= share * other);
            }
        }
        let size = product(&direction, &direction).sqrt();
        assert!(size > 1e-9, "the directions are dependent");
        direction.iter_mut().for_each(|value| *value /= size);
        done.push(direction);
    }
    done
}

fn normals(random: &mut Random, count: usize) -> Vec<f64> {
    random.normals(count, 1.0).into_iter().map(f64::from).collect()
}

/// Random orthonormal directions among the functions with mean 0, every rotation of them as likely.
pub fn random_directions(random: &mut Random, count: usize) -> Vec<Direction> {
    let centered = (0..count).map(|_| {
        let mut values = normals(random, MODULUS);
        let mean = values.iter().sum::<f64>() / MODULUS as f64;
        values.iter_mut().for_each(|value| *value -= mean);
        values
    });
    orthonormal(centered.collect())
}

/// The sum of squares that the directions hold of the function with these products.
pub fn held(gram: &Gram, directions: &[Direction]) -> f64 {
    let along = |direction: &Direction| {
        let rows = gram.0.chunks_exact(MODULUS);
        rows.zip(direction).map(|(row, value)| value * product(row, direction)).sum::<f64>()
    };
    directions.iter().map(along).sum()
}

/// Random directions, as many as it takes to hold `target` of the function.
pub fn random_directions_holding(random: &mut Random, gram: &Gram, target: f64) -> Vec<Direction> {
    let mut directions = random_directions(random, ORDER);
    let mut sum = 0.0;
    let count = directions.iter().take_while(|&direction| {
        let short = sum < target;
        sum += held(gram, std::slice::from_ref(direction));
        short
    });
    let count = count.count();
    directions.truncate(count);
    directions
}

/// The orthonormal directions along which the function's sum of squares splits, the largest first (Jacobi's method).
pub fn principal_directions(gram: &Gram) -> Vec<Direction> {
    let mut matrix = centered(gram);
    let mut directions = vec![vec![0.0; MODULUS]; MODULUS];
    directions.iter_mut().enumerate().for_each(|(place, direction)| direction[place] = 1.0);
    let total: f64 = (0..MODULUS).map(|place| matrix[place][place]).sum();
    for _ in 0..100 {
        let beside = |row: usize| matrix[row].iter().take(row).map(|value| value * value).sum::<f64>();
        if (0..MODULUS).map(beside).sum::<f64>().sqrt() <= 1e-12 * total {
            break;
        }
        for first in 0..MODULUS {
            for second in first + 1..MODULUS {
                let across = matrix[first][second];
                if across.abs() <= 1e-300 {
                    continue;
                }
                let ratio = (matrix[second][second] - matrix[first][first]) / (2.0 * across);
                let tangent = ratio.signum() / (ratio.abs() + (ratio * ratio + 1.0).sqrt());
                let cosine = 1.0 / (tangent * tangent + 1.0).sqrt();
                let sine = tangent * cosine;
                for row in &mut matrix {
                    let (left, right) = (row[first], row[second]);
                    row[first] = cosine * left - sine * right;
                    row[second] = sine * left + cosine * right;
                }
                rotate_rows(&mut matrix, first, second, cosine, sine);
                rotate_rows(&mut directions, first, second, cosine, sine);
            }
        }
    }
    let mut order = Vec::from_iter(0..MODULUS);
    order.sort_by(|&left, &right| matrix[right][right].total_cmp(&matrix[left][left]));
    // The constant function has nothing of a centered matrix. It is left out, whatever place rounding gives it.
    let constant = |place: usize| directions[place].iter().sum::<f64>().abs() / (MODULUS as f64).sqrt();
    let mean = order.iter().copied().max_by(|&left, &right| constant(left).total_cmp(&constant(right))).unwrap();
    let kept = order.into_iter().filter(|&place| place != mean).map(|place| {
        let mut direction = directions[place].clone();
        let mean = direction.iter().sum::<f64>() / MODULUS as f64;
        direction.iter_mut().for_each(|value| *value -= mean);
        direction
    });
    orthonormal(kept.collect())
}

fn rotate_rows(rows: &mut [Direction], first: usize, second: usize, cosine: f64, sine: f64) {
    let (head, tail) = rows.split_at_mut(second);
    for (left, right) in head[first].iter_mut().zip(&mut tail[0]) {
        (*left, *right) = (cosine * *left - sine * *right, sine * *left + cosine * *right);
    }
}

fn centered(gram: &Gram) -> Vec<Direction> {
    let count = MODULUS as f64;
    let means = Vec::from_iter(gram.0.chunks_exact(MODULUS).map(|row| row.iter().sum::<f64>() / count));
    let mean = means.iter().sum::<f64>() / count;
    let rows = gram.0.chunks_exact(MODULUS).zip(&means);
    rows.map(|(row, left)| row.iter().zip(&means).map(|(value, right)| value - left - right + mean).collect()).collect()
}

/// `count` random directions that hold `target` of the function: random ones, leant towards its largest principal
/// directions, or its smallest where random ones hold too much already.
pub fn leaning_directions(
    random: &mut Random,
    gram: &Gram,
    principal: &[Direction],
    count: usize,
    target: f64,
) -> Vec<Direction> {
    let free = random_directions(random, count);
    let towards = if held(gram, &free) < target { &principal[..count] } else { &principal[principal.len() - count..] };
    // Any rotation of the principal directions among themselves holds as much.
    let turned = combine(&random_rotation(random, count), towards);
    let leaning = |weight: f64| {
        let mixed = free.iter().zip(&turned).map(|(free, turned)| {
            free.iter().zip(turned).map(|(free, turned)| (1.0 - weight) * free + weight * turned).collect()
        });
        orthonormal(mixed.collect())
    };
    let rises = held(gram, &free) < target;
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..40 {
        let middle = 0.5 * (low + high);
        if (held(gram, &leaning(middle)) < target) == rises { low = middle } else { high = middle }
    }
    leaning(high)
}

/// The share of the space of `directions` that lies in the space of `others`: 1 if it is the same or a part.
pub fn overlap(directions: &[Direction], others: &[Direction]) -> f64 {
    let squares = directions.iter().flat_map(|left| others.iter().map(move |right| product(left, right).powi(2)));
    squares.sum::<f64>() / directions.len() as f64
}

/// A random rotation or reflection of `count` directions, each as likely.
pub fn random_rotation(random: &mut Random, count: usize) -> Vec<Vec<f64>> {
    orthonormal((0..count).map(|_| normals(random, count)).collect())
}

fn combine(weights: &[Vec<f64>], directions: &[Direction]) -> Vec<Direction> {
    let combined = weights.iter().map(|weights| {
        let mut sum = vec![0.0; MODULUS];
        for (weight, direction) in weights.iter().zip(directions) {
            sum.iter_mut().zip(direction).for_each(|(sum, value)| *sum += weight * value);
        }
        sum
    });
    combined.collect()
}

/// What is added to a function: the new value at `x` less the old one is `Σ_y rows[x][y] · value(y)`.
#[derive(Clone)]
pub struct Operator {
    pub rows: Vec<Direction>,
}

impl Operator {
    pub fn nothing() -> Self {
        Self { rows: vec![vec![0.0; MODULUS]; MODULUS] }
    }

    /// Adds `scale · after beforeᵀ`.
    fn add(&mut self, after: &[f64], before: &[f64], scale: f64) {
        for (row, after) in self.rows.iter_mut().zip(after) {
            row.iter_mut().zip(before).for_each(|(entry, before)| *entry += scale * after * before);
        }
    }

    /// Takes the orthonormal directions out of the function.
    pub fn remove(directions: &[Direction]) -> Self {
        let mut operator = Self::nothing();
        directions.iter().for_each(|direction| operator.add(direction, direction, -1.0));
        operator
    }

    /// Leaves of the function its mean and the orthonormal directions.
    pub fn keep(directions: &[Direction]) -> Self {
        let mut operator = Self::nothing();
        for (value, row) in operator.rows.iter_mut().enumerate() {
            row.fill(1.0 / MODULUS as f64);
            row[value] -= 1.0;
        }
        directions.iter().for_each(|direction| operator.add(direction, direction, 1.0));
        operator
    }

    /// Puts each direction in the place of another: `after[i]` gets what `before[i]` had.
    fn replace(before: &[Direction], after: &[Direction]) -> Self {
        let mut operator = Self::remove(before);
        after.iter().zip(before).for_each(|(after, before)| operator.add(after, before, 1.0));
        operator
    }

    /// Gives the part along the directions, whose span the shift maps to itself, the value at `x` that it had at the
    /// shifted `x`. That multiplies every wave or character by its phase.
    pub fn turn(directions: &[Direction], shift: Shift) -> Self {
        let shifted = |direction: &Direction| (0..MODULUS).map(|value| direction[shift.apply(value)]).collect();
        Self::replace(directions, &directions.iter().map(shifted).collect::<Vec<_>>())
    }

    /// Multiplies every component by a random phase of its own, the real character 48 by a random sign.
    pub fn turn_by_random_phases(random: &mut Random, basis: Basis, frequencies: &[usize]) -> Self {
        let (mut before, mut after) = (Vec::new(), Vec::new());
        for &frequency in frequencies {
            let component = basis.component(frequency);
            let (sine, cosine) = (TAU * random.unit()).sin_cos();
            let weights = match component.len() {
                1 => vec![vec![cosine.signum()]],
                _ => vec![vec![cosine, sine], vec![-sine, cosine]],
            };
            after.extend(combine(&weights, &component));
            before.extend(component);
        }
        Self::replace(&before, &after)
    }

    /// Rotates the space of the directions by a random rotation or reflection.
    pub fn rotate(random: &mut Random, directions: &[Direction]) -> Self {
        let after = combine(&random_rotation(random, directions.len()), directions);
        Self::replace(directions, &after)
    }

    /// `Σ_y rows[x][y] · values(y)` for every `x`, where `values` has `width` entries for each of the 97 numbers.
    pub fn apply(&self, values: &[f64], width: usize) -> Vec<f64> {
        let mut results = vec![0.0; MODULUS * width];
        for (row, result) in self.rows.iter().zip(results.chunks_exact_mut(width)) {
            for (&weight, values) in row.iter().zip(values.chunks_exact(width)) {
                result.iter_mut().zip(values).for_each(|(sum, value)| *sum = weight.mul_add(*value, *sum));
            }
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn largest_difference(left: &Operator, right: &Operator) -> f64 {
        let pairs = left.rows.iter().flatten().zip(right.rows.iter().flatten());
        pairs.map(|(left, right)| (left - right).abs()).fold(0.0, f64::max)
    }

    fn every(basis: Basis) -> Vec<Direction> {
        [basis.components(&every_frequency()), basis.always_kept()].concat()
    }

    fn some_function(seed: u64) -> Gram {
        let mut values = normals(&mut Random(seed), MODULUS * 5);
        // One entry larger than the others, so that the principal directions differ in size.
        values.chunks_exact_mut(5).for_each(|entries| entries[0] *= 4.0);
        Gram::new(&values, 5)
    }

    #[test]
    fn both_bases_are_orthonormal_and_span_the_same() {
        for basis in [Basis::Characters, Basis::Waves] {
            let directions = every(basis);
            assert_eq!(directions.len(), 96);
            for (place, left) in directions.iter().enumerate() {
                assert!(left.iter().sum::<f64>().abs() < 1e-12);
                for (other, right) in directions.iter().enumerate() {
                    let expected = if place == other { 1.0 } else { 0.0 };
                    assert!((product(left, right) - expected).abs() < 1e-12);
                }
            }
        }
        let [characters, waves] = [Basis::Characters, Basis::Waves].map(|basis| Operator::remove(&every(basis)));
        assert!(largest_difference(&characters, &waves) < 1e-12);
        assert!(largest_difference(&characters, &Operator::keep(&[])) < 1e-12);
    }

    #[test]
    fn keeping_all_and_turning_by_nothing_change_nothing() {
        let nothing = Operator::nothing();
        for basis in [Basis::Characters, Basis::Waves] {
            assert!(largest_difference(&Operator::keep(&every(basis)), &nothing) < 1e-12);
            let still = if basis == Basis::Characters { 1 } else { 0 };
            for frequencies in [&[7][..], &[3, 48, 11]] {
                let directions = basis.components(frequencies);
                assert!(largest_difference(&Operator::turn(&directions, basis.shift(still)), &nothing) < 1e-12);
            }
        }
        assert!(largest_difference(&Operator::remove(&[]), &nothing) < 1e-12);
    }

    /// Turning all components of a basis is the shift itself; turning some moves them and leaves the others.
    #[test]
    fn turning_is_shifting() {
        let mut random = Random(5);
        let values = normals(&mut random, MODULUS * 3);
        for (basis, by) in [(Basis::Characters, 35), (Basis::Waves, 35)] {
            let shift = basis.shift(by);
            let change = Operator::turn(&basis.components(&every_frequency()), shift).apply(&values, 3);
            for value in 0..MODULUS {
                for entry in 0..3 {
                    let found = values[value * 3 + entry] + change[value * 3 + entry];
                    assert!((found - values[shift.apply(value) * 3 + entry]).abs() < 1e-9);
                }
            }
            let (turned, left) = (basis.component(9), basis.component(10));
            let operator = Operator::turn(&turned, shift);
            for direction in &turned {
                let change = operator.apply(direction, 1);
                for value in 0..MODULUS {
                    assert!((direction[value] + change[value] - direction[shift.apply(value)]).abs() < 1e-12);
                }
            }
            assert!(left.iter().all(|direction| operator.apply(direction, 1).iter().all(|value| value.abs() < 1e-12)));
        }
    }

    /// Random turns keep the sizes inside the space they act on, and touch nothing beside it.
    #[test]
    fn random_turns() {
        let mut random = Random(6);
        for basis in [Basis::Characters, Basis::Waves] {
            let frequencies = [48, 5, 20];
            let directions = basis.components(&frequencies);
            let operators = [
                Operator::turn_by_random_phases(&mut random, basis, &frequencies),
                Operator::rotate(&mut random, &directions),
            ];
            for operator in operators {
                for direction in every(basis) {
                    let change = operator.apply(&direction, 1);
                    let after = Vec::from_iter(direction.iter().zip(&change).map(|(before, change)| before + change));
                    assert!((product(&after, &after) - 1.0).abs() < 1e-9);
                    if overlap(std::slice::from_ref(&direction), &directions) < 0.5 {
                        assert!(change.iter().all(|value| value.abs() < 1e-9));
                    } else {
                        assert!((overlap(&[after], &directions) - 1.0).abs() < 1e-9);
                    }
                }
            }
        }
    }

    #[test]
    fn principal_directions_hold_the_most() {
        let gram = some_function(1);
        let principal = principal_directions(&gram);
        assert_eq!(principal.len(), 96);
        let sizes = Vec::from_iter(principal.iter().map(|direction| held(&gram, std::slice::from_ref(direction))));
        assert!((sizes.iter().sum::<f64>() / gram.spread() - 1.0).abs() < 1e-9);
        assert!(sizes.is_sorted_by(|left, right| *left >= right - 1e-9));
        // A function of five entries has five principal directions.
        assert!(sizes[4] > 1.0 && sizes[5].abs() < 1e-6);
        let mut random = Random(3);
        assert!(held(&gram, &random_directions(&mut random, 1)) < sizes[0]);
    }

    #[test]
    fn random_directions_hold_what_they_should() {
        let gram = some_function(2);
        let principal = principal_directions(&gram);
        let mut random = Random(4);
        for share in [0.05, 0.5, 0.9] {
            let target = share * gram.spread();
            let many = random_directions_holding(&mut random, &gram, target);
            let last = held(&gram, &many[many.len() - 1..]);
            assert!(held(&gram, &many) >= target && held(&gram, &many) - last < target);
            let leaning = leaning_directions(&mut random, &gram, &principal, 12, target);
            assert_eq!(leaning.len(), 12);
            assert!((held(&gram, &leaning) / target - 1.0).abs() < 1e-6, "{share}");
        }
        assert!((overlap(&principal[..7], &principal[..20]) - 1.0).abs() < 1e-9);
        assert!(overlap(&principal[..7], &principal[7..]) < 1e-9);
    }
}
