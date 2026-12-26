//! S16 of `task.md`, the track *groups*: other tables in place of `a / b`, and the waves a network finds
//! on them. The 96 nonzero labels name the elements of a group of order 96 and the answer is `q = a b⁻¹`;
//! row `a = 0` keeps the answer 0.
//!
//! For any group `G` of order `N` a unit that reads `u(a) + v(b)` and writes `w(q)` meets the table in
//!
//! ```text
//! T(u, v, w) = Σ_{a, b} u(a) v(b) w(a b⁻¹) = Σ_{q, b} w(q) u(q b) v(b) = wᵀ U v,   U(q, b) = u(q b).
//! ```
//!
//! `U` commutes with the left shifts on one side and the right shifts on the other, so by Schur it is
//! block-diagonal over the real irreducible representations, and in the block of a representation of real
//! degree `D` each of its singular values comes `D` times. As `‖U‖_F² = N ‖u‖²`, the *gain*
//! `T / (‖u‖ ‖v‖ ‖w‖)` is at most `√(N / D)`, and it is reached only within one block and by a `u` whose
//! matrix there has rank one. A wave of `ℤ/96` is the case `D = 2`, a sign the case `D = 1`.
//!
//! A *block* here is such an isotypic part of the functions on `G`. Blocks are found from the product
//! alone, as the eigenspaces of the convolution with a random symmetric class function.

use crate::data::{P, Random, Split};
use crate::engine::State;
use crate::model::{self, Shape};
use crate::spectrum::discrete_log;
use crate::{Result, neurons};
use std::collections::HashMap;
use std::path::Path;

mod rules;

/// The number of nonzero labels, and the order of every group here.
const ORDER: usize = P - 1;
/// The random namings a share is compared with.
const NAMINGS: usize = 20;
/// The share of the units' strength from which on a block counts as main (`explain`).
const MAIN_SHARE: f64 = 0.05;

/// A group of order 96: `product[x][y] = x y`, the identity is 0.
pub struct Group {
    product: Vec<Vec<usize>>,
    inverse: Vec<usize>,
}

impl Group {
    /// The group that some permutations generate.
    fn generated(generators: &[Vec<usize>]) -> Self {
        let identity: Vec<usize> = (0..generators[0].len()).collect();
        let compose = |outer: &[usize], inner: &[usize]| inner.iter().map(|&point| outer[point]).collect::<Vec<_>>();
        let mut elements = vec![identity.clone()];
        let mut place = HashMap::from([(identity, 0)]);
        let mut next = 0;
        while next < elements.len() {
            for generator in generators {
                let element = compose(&elements[next], generator);
                if !place.contains_key(&element) {
                    place.insert(element.clone(), elements.len());
                    elements.push(element);
                }
            }
            next += 1;
        }
        let product: Vec<Vec<usize>> =
            elements.iter().map(|outer| elements.iter().map(|inner| place[&compose(outer, inner)]).collect()).collect();
        let inverse = product.iter().map(|row| row.iter().position(|&element| element == 0).unwrap()).collect();
        Self { product, inverse }
    }

    /// The direct product of cyclic groups.
    fn abelian(orders: &[usize]) -> Self {
        let points: usize = orders.iter().sum();
        let mut generators = Vec::new();
        let mut first = 0;
        for &order in orders {
            let turn = |point: usize| {
                if (first..first + order).contains(&point) { first + (point - first + 1) % order } else { point }
            };
            generators.push((0..points).map(turn).collect());
            first += order;
        }
        Self::generated(&generators)
    }

    /// `ℤ/96` with element `t` in place `t`.
    fn cyclic() -> Self {
        let product = (0..ORDER).map(|x| (0..ORDER).map(|y| (x + y) % ORDER).collect()).collect();
        Self { product, inverse: (0..ORDER).map(|x| (ORDER - x) % ORDER).collect() }
    }

    /// The symmetries of the regular polygon of 48 corners.
    fn dihedral() -> Self {
        Self::generated(&[
            (0..48).map(|point| (point + 1) % 48).collect(),
            (0..48).map(|point| (48 - point) % 48).collect(),
        ])
    }

    /// `(ℤ/4 × ℤ/4) ⋊ S₃`: the triples of `ℤ/4` with sum 0, and the orders of the three places.
    fn triples() -> Self {
        let act = |change: &dyn Fn(usize, usize) -> (usize, usize)| -> Vec<usize> {
            (0..12).map(|point| change(point / 4, point % 4)).map(|(place, value)| 4 * place + value % 4).collect()
        };
        Self::generated(&[
            act(&|place, value| (place, value + [1, 3, 0][place])),
            act(&|place, value| ([1, 0, 2][place], value)),
            act(&|place, value| ((place + 1) % 3, value)),
        ])
    }

    /// `GL(2, 3) × ℤ/2`: the matrices act on the 9 vectors of the plane over `ℤ/3`.
    fn matrices() -> Self {
        let act = |[first, second, third, fourth]: [usize; 4], swap: bool| -> Vec<usize> {
            let vector = |point: usize| {
                let (x, y) = (point / 3, point % 3);
                3 * ((first * x + second * y) % 3) + (third * x + fourth * y) % 3
            };
            let sign = if swap { [10, 9] } else { [9, 10] };
            (0..9).map(vector).chain(sign).collect()
        };
        Self::generated(&[
            act([1, 1, 0, 1], false),
            act([1, 0, 1, 1], false),
            act([2, 0, 0, 1], false),
            act([1, 0, 0, 1], true),
        ])
    }

    /// The group whose table `a b⁻¹` is given, its identity in place 0.
    fn of_quotients(quotients: &[Vec<usize>]) -> Self {
        let inverse = quotients[0].clone();
        let product = quotients.iter().map(|row| inverse.iter().map(|&other| row[other]).collect()).collect();
        Self { product, inverse }
    }

    fn quotient(&self, numerator: usize, divisor: usize) -> usize {
        self.product[numerator][self.inverse[divisor]]
    }
}

/// One isotypic part of the real functions on a group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    /// The dimension of the part.
    pub dimension: usize,
    /// The degree `D` of its real irreducible representation: `√(N / D)` bounds the gain.
    pub degree: usize,
}

/// An orthonormal basis of the functions on a group, block after block; block 0 holds the constants.
pub struct Basis {
    /// The vectors, each with the number of its block.
    vectors: Vec<(usize, Vec<f64>)>,
    pub blocks: Vec<Block>,
}

/// The eigenvalues and eigenvectors of a symmetric matrix, by Jacobi's rotations.
fn eigenvectors(mut matrix: Vec<Vec<f64>>) -> Vec<(f64, Vec<f64>)> {
    let size = matrix.len();
    let mut vectors: Vec<Vec<f64>> =
        (0..size).map(|row| (0..size).map(|column| f64::from(u8::from(row == column))).collect()).collect();
    for _ in 0..60 {
        let rest: f64 = (0..size)
            .flat_map(|row| (0..row).map(move |column| (row, column)))
            .map(|(row, column)| matrix[row][column].powi(2))
            .sum();
        if rest < 1e-24 {
            break;
        }
        for first in 0..size {
            for second in first + 1..size {
                if matrix[first][second].abs() < 1e-300 {
                    continue;
                }
                let ratio = (matrix[second][second] - matrix[first][first]) / (2.0 * matrix[first][second]);
                let tangent = ratio.signum() / (ratio.abs() + ratio.hypot(1.0));
                let cosine = tangent.hypot(1.0).recip();
                let sine = tangent * cosine;
                let rotate = |x: &mut f64, y: &mut f64| (*x, *y) = (cosine * *x - sine * *y, sine * *x + cosine * *y);
                for row in &mut matrix {
                    let (left, right) = row.split_at_mut(second);
                    rotate(&mut left[first], &mut right[0]);
                }
                let (upper, lower) = matrix.split_at_mut(second);
                upper[first].iter_mut().zip(&mut lower[0]).for_each(|(x, y)| rotate(x, y));
                let (upper, lower) = vectors.split_at_mut(second);
                upper[first].iter_mut().zip(&mut lower[0]).for_each(|(x, y)| rotate(x, y));
            }
        }
    }
    let mut pairs: Vec<(f64, Vec<f64>)> =
        vectors.into_iter().enumerate().map(|(place, vector)| (matrix[place][place], vector)).collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    pairs
}

impl Basis {
    pub fn of(group: &Group) -> Self {
        // A random function that is constant on the classes and the same at an element and its inverse.
        let mut random = Random(0x67726f757073);
        let mut value = vec![f64::NAN; ORDER];
        for element in 0..ORDER {
            if value[element].is_nan() {
                let draw = random.unit();
                for by in 0..ORDER {
                    let conjugate = group.quotient(group.product[by][element], by);
                    value[conjugate] = draw;
                    value[group.inverse[conjugate]] = draw;
                }
            }
        }
        let matrix =
            (0..ORDER).map(|x| (0..ORDER).map(|y| value[group.product[group.inverse[x]][y]]).collect()).collect();
        let mut parts: Vec<(f64, Vec<Vec<f64>>)> = Vec::new();
        for (eigenvalue, vector) in eigenvectors(matrix) {
            match parts.last_mut() {
                Some((last, vectors)) if (eigenvalue - *last).abs() < 1e-8 => vectors.push(vector),
                _ => parts.push((eigenvalue, vec![vector])),
            }
        }
        let is_constant =
            |part: &(f64, Vec<Vec<f64>>)| (part.1[0].iter().sum::<f64>().abs() - (ORDER as f64).sqrt()).abs() < 1e-6;
        let constant = parts.iter().position(is_constant).expect("the constants are a block");
        let first = parts.remove(constant);
        parts.insert(0, first);
        let block = |(_, vectors): &(f64, Vec<Vec<f64>>)| {
            let dimension = vectors.len();
            // The projector is `kernel(x⁻¹ y)`, and Σ kernel(x²) is the degree over ℂ times the
            // indicator of Frobenius and Schur: positive for a real type, 0 for a complex one.
            let kernel = |element: usize| vectors.iter().map(|vector| vector[0] * vector[element]).sum::<f64>();
            let indicator: f64 = (0..ORDER).map(|element| kernel(group.product[element][element])).sum();
            let degree = if indicator > 0.5 {
                (dimension as f64).sqrt()
            } else if indicator < -0.5 {
                2.0 * (dimension as f64).sqrt()
            } else {
                (2.0 * dimension as f64).sqrt()
            };
            assert!((degree - degree.round()).abs() < 1e-9, "a block of dimension {dimension}, indicator {indicator}");
            Block { dimension, degree: degree.round() as usize }
        };
        let blocks = parts.iter().map(block).collect();
        let vectors = parts
            .into_iter()
            .enumerate()
            .flat_map(|(place, (_, vectors))| vectors.into_iter().map(move |vector| (place, vector)));
        Self { vectors: vectors.collect(), blocks }
    }

    /// The normal subgroup on which every block of less than the largest degree is trivial: what those
    /// blocks alone can tell of an element is its coset.
    fn common_kernel(&self, group: &Group) -> Vec<bool> {
        let top = self.blocks.iter().map(|block| block.degree).max().unwrap_or(0);
        let still = |shift: usize| {
            self.vectors.iter().filter(|(block, _)| self.blocks[*block].degree < top).all(|(_, vector)| {
                (0..ORDER).all(|element| (vector[element] - vector[group.product[element][shift]]).abs() < 1e-6)
            })
        };
        (0..ORDER).map(still).collect()
    }

    /// The power of a function on each block, `naming` taking its places to elements.
    fn powers(&self, signal: &[f64], naming: &[usize]) -> Vec<f64> {
        let mut powers = vec![0.0; self.blocks.len()];
        for (block, vector) in &self.vectors {
            powers[*block] +=
                signal.iter().zip(naming).map(|(value, &element)| value * vector[element]).sum::<f64>().powi(2);
        }
        powers
    }

    /// The part of a function in one block, over the elements.
    fn part(&self, signal: &[f64], naming: &[usize], block: usize) -> Vec<f64> {
        let mut part = vec![0.0; ORDER];
        for (_, vector) in self.vectors.iter().filter(|(place, _)| *place == block) {
            let factor: f64 = signal.iter().zip(naming).map(|(value, &element)| value * vector[element]).sum();
            part.iter_mut().zip(vector).for_each(|(sum, value)| *sum += factor * value);
        }
        part
    }

    /// The dimension that the power fills: `(Σ p)² / Σ (p² / dimension)` over the blocks without the
    /// constant, 95 for power spread evenly and the summed dimension of the blocks that share it evenly.
    fn filled(&self, powers: &[f64]) -> f64 {
        let total: f64 = powers[1..].iter().sum();
        total * total
            / powers
                .iter()
                .zip(&self.blocks)
                .skip(1)
                .map(|(power, block)| power * power / block.dimension as f64)
                .sum::<f64>()
    }
}

/// A table of answers and the group whose waves fit it, if there is one: `namings` takes the label
/// `place + 1` in the role of the numerator, the divisor and the candidate to an element.
pub struct Task {
    pub answers: Vec<u32>,
    waves: Option<(Group, [Vec<usize>; 3])>,
    /// For the tables of `rules`, whose product is no group: the element of each label, in every role.
    naming: Option<Vec<usize>>,
}

/// New names go at the end: a table's random draws follow from its place.
pub const NAMES: [&str; 19] = [
    "division",
    "renamed",
    "two-cyclic",
    "elementary",
    "dihedral",
    "triples",
    "matrices",
    "isotope",
    "latin",
    "scrambled-10",
    "scrambled-20",
    "scrambled-40",
    "scrambled-60",
    "scrambled-45",
    "scrambled-50",
    "scrambled-55",
    "cycles",
    "twisted",
    "squares",
];

fn random_naming(random: &mut Random) -> Vec<usize> {
    let mut naming: Vec<usize> = (0..ORDER).collect();
    random.shuffle(&mut naming);
    naming
}

/// The labels by their discrete logarithms.
fn logarithms() -> Vec<usize> {
    let (_, logarithm) = discrete_log();
    logarithm[1..].to_vec()
}

fn below(random: &mut Random, bound: usize) -> usize {
    (random.next() % bound as u64) as usize
}

/// A random Latin square by the walk of Jacobson and Matthews from the cyclic one.
fn latin_square(random: &mut Random, order: usize) -> Vec<Vec<usize>> {
    let place = |[row, column, symbol]: [usize; 3]| (row * order + column) * order + symbol;
    let mut cube = vec![0i8; order * order * order];
    for row in 0..order {
        for column in 0..order {
            cube[place([row, column, (row + column) % order])] = 1;
        }
    }
    let mut improper: Option<[usize; 3]> = None;
    let mut steps = 0;
    while steps < 3 * order * order * order || improper.is_some() {
        steps += 1;
        let cell = improper.unwrap_or_else(|| {
            loop {
                let cell = [0; 3].map(|_| below(random, order));
                if cube[place(cell)] == 0 {
                    break cell;
                }
            }
        });
        // On each of the three lines through the cell, one of the ones on it.
        let mut other = [0; 3];
        for axis in 0..3 {
            let along = |value: usize| {
                let mut moved = cell;
                moved[axis] = value;
                moved
            };
            let ones: Vec<usize> = (0..order).filter(|&value| cube[place(along(value))] == 1).collect();
            other[axis] = ones[if ones.len() > 1 { below(random, ones.len()) } else { 0 }];
        }
        for corner in 0..8 {
            let moved = [0, 1, 2].map(|axis| if corner >> axis & 1 == 1 { other[axis] } else { cell[axis] });
            cube[place(moved)] += if (corner as u32).count_ones() % 2 == 0 { 1 } else { -1 };
        }
        improper = (cube[place(other)] == -1).then_some(other);
    }
    let symbol =
        |row: usize, column: usize| (0..order).find(|&symbol| cube[place([row, column, symbol])] == 1).unwrap();
    (0..order).map(|row| (0..order).map(|column| symbol(row, column)).collect()).collect()
}

impl Task {
    pub fn named(name: &str) -> Result<Self> {
        let place = NAMES.iter().position(|&known| known == name).ok_or_else(|| format!("{name}: one of {NAMES:?}"))?;
        let mut random = Random(0x7461626c65 + place as u64);
        let one_name = |random: &mut Random| {
            let naming = random_naming(random);
            [naming.clone(), naming.clone(), naming]
        };
        if let Some(rule) = rules::Rule::named(name) {
            let naming = random_naming(&mut random);
            let mut label = vec![0; ORDER];
            naming.iter().enumerate().for_each(|(place, &element)| label[element] = place as u32 + 1);
            let mut answers = vec![0; ORDER];
            for &numerator in &naming {
                answers.extend(naming.iter().map(|&divisor| label[rule.product[numerator][divisor]]));
            }
            let group = (name == "cycles").then(|| Group::of_quotients(&rule.product));
            let waves = group.map(|group| (group, [0; 3].map(|_| naming.clone())));
            return Ok(Self { answers, waves, naming: Some(naming) });
        }
        let (group, namings) = match name {
            "renamed" => (Group::cyclic(), one_name(&mut random)),
            "two-cyclic" => (Group::abelian(&[2, 48]), one_name(&mut random)),
            "elementary" => (Group::abelian(&[2, 2, 2, 2, 2, 3]), one_name(&mut random)),
            "dihedral" => (Group::dihedral(), one_name(&mut random)),
            "triples" => (Group::triples(), one_name(&mut random)),
            "matrices" => (Group::matrices(), one_name(&mut random)),
            "isotope" => (Group::cyclic(), [0; 3].map(|_| random_naming(&mut random))),
            "latin" => {
                let square = latin_square(&mut random, ORDER);
                let answers = square.into_iter().flatten().map(|symbol| symbol as u32 + 1);
                let answers = vec![0; ORDER].into_iter().chain(answers).collect();
                return Ok(Self { answers, waves: None, naming: None });
            }
            _ => (Group::cyclic(), [logarithms(), logarithms(), logarithms()]),
        };
        let mut label = vec![0; ORDER];
        namings[2].iter().enumerate().for_each(|(place, &element)| label[element] = place as u32 + 1);
        let mut answers = vec![0; ORDER];
        for &numerator in &namings[0] {
            answers.extend(namings[1].iter().map(|&divisor| label[group.quotient(numerator, divisor)]));
        }
        if let Some(percent) = name.strip_prefix("scrambled-") {
            let mut cells: Vec<usize> = (ORDER..P * ORDER).collect();
            random.shuffle(&mut cells);
            cells.truncate(ORDER * ORDER * percent.parse::<usize>()? / 100);
            let mut taken: Vec<u32> = cells.iter().map(|&cell| answers[cell]).collect();
            random.shuffle(&mut taken);
            cells.iter().zip(taken).for_each(|(&cell, answer)| answers[cell] = answer);
        }
        Ok(Self { answers, waves: Some((group, namings)), naming: None })
    }

    /// The blocks that fit the table and the naming of each role, if there are any.
    fn basis(&self, name: &str) -> Option<(Basis, [Vec<usize>; 3])> {
        let of_group = self.waves.as_ref().map(|(group, namings)| (Basis::of(group), namings.clone()));
        let of_rule = || self.naming.as_ref().map(|naming| (Basis::of_rule(name), [0; 3].map(|_| naming.clone())));
        of_group.or_else(of_rule)
    }

    /// The 97 rows of 96 answers that `train --table` reads.
    pub fn text(&self) -> String {
        let row = |row: &[u32]| row.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
        self.answers.chunks(ORDER).map(|answers| row(answers) + "\n").collect()
    }

    fn answer(&self, numerator: usize, divisor: usize) -> usize {
        self.answers[numerator * ORDER + divisor - 1] as usize
    }

    /// The cells with a nonzero numerator that the training half of a split holds, by `[a − 1][b − 1]`.
    fn trained(split: u32) -> Vec<bool> {
        let mut trained = vec![false; ORDER * ORDER];
        for [numerator, divisor, _] in Split::new(split).train.into_iter().filter(|row| row[0] != 0) {
            trained[(numerator as usize - 1) * ORDER + divisor as usize - 1] = true;
        }
        trained
    }

    /// The slopes of `T` over some cells in `u`, `v` and `w`, all over the labels less one.
    fn slopes(&self, [numerator, divisor, candidate]: [&[f64]; 3], cells: &[bool]) -> [Vec<f64>; 3] {
        let mut slopes = [0; 3].map(|_| vec![0.0; ORDER]);
        for row in 0..ORDER {
            for column in (0..ORDER).filter(|column| cells[row * ORDER + column]) {
                let symbol = self.answer(row + 1, column + 1) - 1;
                slopes[0][row] += divisor[column] * candidate[symbol];
                slopes[1][column] += numerator[row] * candidate[symbol];
                slopes[2][symbol] += numerator[row] * divisor[column];
            }
        }
        slopes
    }

    /// `T(u, v, w)` over some cells.
    fn coupling(&self, signals: [&[f64]; 3], cells: &[bool]) -> f64 {
        dot(&self.slopes(signals, cells)[0], signals[0])
    }

    /// The gain of the units of a network over some cells, the mean by strength and per share of the cells.
    fn mean_gain(&self, signals: &[[Vec<f64>; 3]], total: f64, cells: &[bool]) -> f64 {
        let couplings = signals.iter().map(|[u, v, w]| self.coupling([u, v, w], cells));
        couplings.sum::<f64>() / total / share_of(cells)
    }
}

fn share_of(cells: &[bool]) -> f64 {
    cells.iter().filter(|&&cell| cell).count() as f64 / cells.len() as f64
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

fn length(signal: &[f64]) -> f64 {
    dot(signal, signal).sqrt()
}

fn centered(signal: &[f64]) -> Vec<f64> {
    let mean = signal.iter().sum::<f64>() / signal.len() as f64;
    signal.iter().map(|value| value - mean).collect()
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The place and the value of the largest number.
fn largest(values: &[f64]) -> (usize, f64) {
    values.iter().copied().enumerate().max_by(|x, y| x.1.total_cmp(&y.1)).unwrap()
}

/// How a checkpoint sits in the blocks of one basis under one naming of each role.
struct Fit {
    /// The dimension that the rows fill, the mean over the three namings.
    filled: f64,
    /// The mean share of a unit's power in its best block, over the units by strength and the roles.
    share: f64,
    /// The share of the strength in units with one best block in all roles.
    agree: f64,
    /// The share of the strength of each block, by the best block of `u`.
    strengths: Vec<f64>,
    /// The share of each block in the power of the rows without the constant, under the first naming.
    rows: Vec<f64>,
    /// The best block of `u` of each unit.
    own: Vec<usize>,
}

fn fit(
    rows: &[Vec<f64>],
    signals: &[[Vec<f64>; 3]],
    strength: &[f64],
    basis: &Basis,
    namings: &[Vec<usize>; 3],
) -> Fit {
    let table = |naming: &Vec<usize>| {
        let mut sums = vec![0.0; basis.blocks.len()];
        for column in 0..rows[0].len() {
            let signal: Vec<f64> = rows.iter().map(|row| row[column]).collect();
            sums.iter_mut().zip(basis.powers(&signal, naming)).for_each(|(sum, power)| *sum += power);
        }
        sums
    };
    let same = namings[0] == namings[1] && namings[1] == namings[2];
    let tables: Vec<Vec<f64>> = namings.iter().take(if same { 1 } else { 3 }).map(table).collect();
    let filled = tables.iter().map(|powers| basis.filled(powers)).sum::<f64>() / tables.len() as f64;
    let without: f64 = tables[0][1..].iter().sum();
    let mut found = Fit {
        filled,
        share: 0.0,
        agree: 0.0,
        strengths: vec![0.0; basis.blocks.len()],
        rows: tables[0]
            .iter()
            .enumerate()
            .map(|(block, power)| if block == 0 { 0.0 } else { power / without })
            .collect(),
        own: Vec::new(),
    };
    for (unit, strength) in signals.iter().zip(strength) {
        let best = [0, 1, 2].map(|role| {
            let mut powers = basis.powers(&unit[role], &namings[role]);
            powers[0] = 0.0;
            let total: f64 = powers.iter().sum();
            let (block, power) = largest(&powers);
            (block, power / total)
        });
        found.share += strength * best.iter().map(|(_, share)| share).sum::<f64>() / 3.0;
        if best.iter().all(|(block, _)| *block == best[0].0) {
            found.agree += strength;
        }
        found.strengths[best[0].0] += strength;
        found.own.push(best[0].0);
    }
    found
}

/// The number of directions the centered rows fill whatever the basis: `(Σ λ)² / Σ λ²` over the eigenvalues
/// of their Gram matrix.
fn participation(rows: &[Vec<f64>]) -> f64 {
    let columns: Vec<Vec<f64>> =
        (0..rows[0].len()).map(|column| centered(&rows.iter().map(|row| row[column]).collect::<Vec<_>>())).collect();
    let trace: f64 = columns.iter().map(|column| dot(column, column)).sum();
    let squares: f64 = columns.iter().flat_map(|left| columns.iter().map(|right| dot(left, right).powi(2))).sum();
    trace * trace / squares
}

pub const HEADER: &str = "table,run,epoch,held_right,held_clean_right,held_quotient,quotient_chance,participation,filled_own,filled_other_least,filled_other,\
                          filled_multiplicative,share_own,share_other,share_other_most,share_multiplicative,agree,agree_other,\
                          alignment,rank,gain,gain_trained,gain_hidden,main_blocks,main_dimension";
pub const BLOCK_HEADER: &str = "table,run,epoch,block,dimension,degree,rows_share,strength_share";

/// The normalized rows of the nonzero labels.
fn rows_of(weights: &[f64], shape: Shape) -> Vec<Vec<f64>> {
    (1..P).map(|label| model::rms_norm(&weights[label * shape.width..][..shape.width])).collect()
}

/// `u`, `v` and `w` of every unit over the labels, without their means; the share of each unit in the strength; and the
/// strength of all.
fn units_of(weights: &[f64], shape: Shape) -> (Vec<[Vec<f64>; 3]>, Vec<f64>, f64) {
    let logarithm = logarithms();
    // `neurons::signals` orders by the discrete logarithm; here a signal is over the labels.
    let by_label = |signal: Vec<f64>| centered(&logarithm.iter().map(|&place| signal[place]).collect::<Vec<_>>());
    let signals: Vec<[Vec<f64>; 3]> =
        neurons::signals(weights, shape).into_iter().map(|unit| unit.map(by_label)).collect();
    let sizes: Vec<f64> = signals.iter().map(|unit| unit.iter().map(|signal| length(signal)).product()).collect();
    let total: f64 = sizes.iter().sum();
    let strength = sizes.iter().map(|size| size / total).collect();
    (signals, strength, total)
}

/// The table, the run, the seed and the epoch that the path `.../NAME/ckpt/RUN/eEPOCH.bin` tells.
fn place_of(file: &str) -> Result<(String, String, u32, usize)> {
    let path = Path::new(file);
    let parts: Vec<&str> = path.iter().filter_map(|part| part.to_str()).collect();
    let [.., name, _, run, _] = parts[..] else { return Err(format!("{file}: NAME/ckpt/RUN/eEPOCH.bin").into()) };
    let epoch = path.file_stem().and_then(|name| name.to_str()).and_then(|name| name.strip_prefix('e'));
    let seed = run.split("-s").nth(1).and_then(|rest| rest.split('-').next()).ok_or("no seed in the folder")?;
    Ok((name.into(), run.into(), seed.parse()?, epoch.ok_or("e*.bin")?.parse()?))
}

/// One checkpoint of a network trained on `task`: a row of `HEADER` and the rows of `BLOCK_HEADER`.
pub fn checkpoint(
    name: &str,
    run: &str,
    (split, epoch): (u32, usize),
    params: &[f32],
    shape: Shape,
) -> Result<(String, Vec<String>)> {
    let task = Task::named(name)?;
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let rows = rows_of(&weights, shape);
    let (signals, strength, total) = units_of(&weights, shape);
    let logarithm = logarithms();
    let multiplicative = (Basis::of(&Group::cyclic()), [logarithm.clone(), logarithm.clone(), logarithm]);
    let own = task.basis(name);
    let on_multiplicative = fit(&rows, &signals, &strength, &multiplicative.0, &multiplicative.1);
    let basis = own.as_ref().map_or(&multiplicative.0, |(basis, _)| basis);
    let mut random = Random(0x636f6e74726f6c);
    let others: Vec<Fit> = (0..NAMINGS)
        .map(|_| {
            let naming = random_naming(&mut random);
            fit(&rows, &signals, &strength, basis, &[naming.clone(), naming.clone(), naming])
        })
        .collect();
    let found = own.as_ref().map(|(basis, namings)| fit(&rows, &signals, &strength, basis, namings));

    let trained = Task::trained(split);
    let hidden: Vec<bool> = trained.iter().map(|cell| !cell).collect();
    let whole = vec![true; ORDER * ORDER];
    let gains = [&whole, &trained, &hidden].map(|cells| task.mean_gain(&signals, total, cells));

    // The alignment and the effective rank of each unit within its own block.
    let (mut alignment, mut rank) = (f64::NAN, f64::NAN);
    if let (Some((group, _)), Some((basis, namings)), Some(found)) = (&task.waves, &own, &found) {
        (alignment, rank) = (0.0, 0.0);
        for ((unit, &block), strength) in signals.iter().zip(&found.own).zip(&strength) {
            let parts = [0, 1, 2].map(|role| basis.part(&unit[role], &namings[role], block));
            let degree = basis.blocks[block].degree as f64;
            let mut coupling = 0.0;
            for divisor in 0..ORDER {
                for candidate in 0..ORDER {
                    coupling += parts[0][group.product[candidate][divisor]] * parts[1][divisor] * parts[2][candidate];
                }
            }
            let lengths: f64 = parts.iter().map(|part| length(part)).product();
            alignment += strength * coupling / lengths / (ORDER as f64 / degree).sqrt();
            rank += strength * parts.iter().map(|part| effective_rank(group, part, degree)).sum::<f64>() / 3.0;
        }
    }

    // The answers on the hidden cells with a nonzero numerator, all of them and those of the group's table.
    let mut right = [0usize; 2];
    let mut counted = [0usize; 2];
    let below_top = task.waves.as_ref().zip(own.as_ref()).map(|((group, _), (basis, _))| basis.common_kernel(group));
    let mut in_coset = 0;
    let clean = if name.starts_with("scrambled") { Some(Task::named("division")?) } else { None };
    for [numerator, divisor, _] in Split::new(split).heldout.into_iter().filter(|row| row[0] != 0) {
        let answer = task.answer(numerator as usize, divisor as usize);
        let said = largest(&model::logits(&weights, shape, numerator, divisor)).0;
        let kept = clean.as_ref().is_none_or(|clean| clean.answer(numerator as usize, divisor as usize) == answer);
        if let (Some((group, namings)), Some(kernel)) = (&task.waves, &below_top) {
            let said = if said == 0 { None } else { Some(namings[2][said - 1]) };
            in_coset += usize::from(
                said.is_some_and(|said| kernel[group.product[group.inverse[namings[2][answer - 1]]][said]]),
            );
        }
        for (place, counts) in [true, kept].into_iter().enumerate() {
            counted[place] += usize::from(counts);
            right[place] += usize::from(counts && said == answer);
        }
    }
    let held = [0, 1].map(|place| right[place] as f64 / counted[place] as f64);

    let other = |read: &dyn Fn(&Fit) -> f64| others.iter().map(read).collect::<Vec<f64>>();
    let read = |read: &dyn Fn(&Fit) -> f64| found.as_ref().map_or(f64::NAN, read);
    let is_main = |strength: f64| strength >= MAIN_SHARE;
    let main = |fit: &Fit| fit.strengths.iter().filter(|&&strength| is_main(strength)).count() as f64;
    let dimension = |fit: &Fit| {
        fit.strengths
            .iter()
            .zip(&basis.blocks)
            .filter(|(strength, _)| is_main(**strength))
            .map(|(_, block)| block.dimension)
            .sum::<usize>() as f64
    };
    let row = [
        held[0],
        held[1],
        if below_top.is_some() { in_coset as f64 / counted[0] as f64 } else { f64::NAN },
        below_top
            .as_ref()
            .map_or(f64::NAN, |kernel| kernel.iter().filter(|&&inside| inside).count() as f64 / ORDER as f64),
        participation(&rows),
        read(&|fit| fit.filled),
        other(&|fit| fit.filled).into_iter().fold(f64::INFINITY, f64::min),
        median(other(&|fit| fit.filled)),
        on_multiplicative.filled,
        read(&|fit| fit.share),
        median(other(&|fit| fit.share)),
        other(&|fit| fit.share).into_iter().fold(0.0, f64::max),
        on_multiplicative.share,
        read(&|fit| fit.agree),
        median(other(&|fit| fit.agree)),
        alignment,
        rank,
        gains[0],
        gains[1],
        gains[2],
        read(&main),
        read(&dimension),
    ];
    let row: Vec<String> = row.iter().map(|value| format!("{value:.4}")).collect();
    let mut blocks = Vec::new();
    if let Some(found) = &found {
        for (place, block) in basis.blocks.iter().enumerate().skip(1) {
            blocks.push(format!(
                "{name},{run},{epoch},{place},{},{},{:.5},{:.5}",
                block.dimension, block.degree, found.rows[place], found.strengths[place]
            ));
        }
    }
    Ok((format!("{name},{run},{epoch},{}", row.join(",")), blocks))
}

/// The effective rank `(Σ λ)² / Σ λ²` of the matrix `X` of `u(g) = tr(D(g) X)`, `λ` its squared singular
/// values, from the correlation of `u` with its own shifts: 1 for a wave and for any rank-one matrix.
fn effective_rank(group: &Group, signal: &[f64], degree: f64) -> f64 {
    let correlation =
        |shift: usize| (0..ORDER).map(|element| signal[element] * signal[group.product[element][shift]]).sum::<f64>();
    let squares: f64 = (0..ORDER).map(|shift| correlation(shift).powi(2)).sum();
    ORDER as f64 * correlation(0).powi(2) / (degree * squares)
}

pub const GAIN_HEADER: &str =
    "table,split,cells,unit,gain_fitted,gain_whole,gain_hidden,best_block_share,best_degree,start,best_block";

/// The gain of single units fitted to a table with no network around them: from Gaussian `u`, `v`, `w` the
/// flow `u̇ = ∂T/∂u` and so on, over all cells and over the training half of `split`, until it has grown a
/// thousandfold; then alternating maximization to its fixed point.
pub fn gains(name: &str, split: u32, units: usize) -> Result<Vec<String>> {
    let task = Task::named(name)?;
    let own = task.basis(name);
    let trained = Task::trained(split);
    let hidden: Vec<bool> = trained.iter().map(|cell| !cell).collect();
    let whole = vec![true; ORDER * ORDER];
    let mut random = Random(u64::from(split) ^ 0x756e697473);
    let mut out = Vec::new();
    for unit in 0..units {
        let start: [Vec<f64>; 3] =
            [0; 3].map(|_| centered(&random.normals(ORDER, 1.0).into_iter().map(f64::from).collect::<Vec<_>>()));
        for (label, cells) in [("whole", &whole), ("half", &trained)] {
            let mut signals = start.clone();
            let first: f64 = signals.iter().map(|signal| length(signal)).product();
            let mut flow = true;
            for turn in 0..4000 {
                let slopes = task.slopes([&signals[0], &signals[1], &signals[2]], cells).map(|slope| centered(&slope));
                if flow {
                    let step = 0.05
                        * (0..3)
                            .map(|role| length(&signals[role]) / length(&slopes[role]))
                            .fold(f64::INFINITY, f64::min);
                    for (signal, slope) in signals.iter_mut().zip(&slopes) {
                        signal.iter_mut().zip(slope).for_each(|(value, slope)| *value += step * slope);
                    }
                    flow = signals.iter().map(|signal| length(signal)).product::<f64>() < 1e3 * first;
                    if !flow {
                        out.push(gain_row(
                            (name, split, label, unit, "flow"),
                            &task,
                            &own,
                            &signals,
                            [cells, &whole, &hidden],
                        ));
                    }
                } else {
                    let role = turn % 3;
                    let size = length(&slopes[role]);
                    signals[role] = slopes[role].iter().map(|value| value / size).collect();
                }
            }
            out.push(gain_row((name, split, label, unit, "fixed"), &task, &own, &signals, [cells, &whole, &hidden]));
        }
    }
    Ok(out)
}

fn gain_row(
    (name, split, label, unit, stage): (&str, u32, &str, usize, &str),
    task: &Task,
    own: &Option<(Basis, [Vec<usize>; 3])>,
    signals: &[Vec<f64>; 3],
    cells: [&[bool]; 3],
) -> String {
    let lengths: f64 = signals.iter().map(|signal| length(signal)).product();
    let gains =
        cells.map(|cells| task.coupling([&signals[0], &signals[1], &signals[2]], cells) / lengths / share_of(cells));
    let (concentration, degree, block) = own.as_ref().map_or((f64::NAN, 0, 0), |(basis, namings)| {
        let powers = basis.powers(&signals[0], &namings[0]);
        let (block, power) = largest(&powers);
        (power / powers.iter().sum::<f64>(), basis.blocks[block].degree, block)
    });
    format!(
        "{name},{split},{label},{unit},{:.4},{:.4},{:.4},{concentration:.4},{degree},{stage},{block}",
        gains[0], gains[1], gains[2]
    )
}

/// The largest gain found for a unit whose `u`, `v` and `w` lie in one block, for every block but the constants, over
/// some cells and per share of them: alternating maximization within the block from `starts` starts.
pub fn block_gains(name: &str, cells: &[bool], starts: usize) -> Result<Vec<(Block, f64)>> {
    let task = Task::named(name)?;
    let (basis, namings) = task.basis(name).ok_or("a table with blocks")?;
    let mut random = Random(0x74696573);
    let mut out = Vec::new();
    for block in 1..basis.blocks.len() {
        let cut = |role: usize, signal: &[f64]| {
            let part = basis.part(signal, &namings[role], block);
            let size = length(&part);
            namings[role].iter().map(|&element| part[element] / size).collect::<Vec<f64>>()
        };
        let mut most: f64 = 0.0;
        for _ in 0..starts {
            let mut signals = [0, 1, 2]
                .map(|role| cut(role, &random.normals(ORDER, 1.0).into_iter().map(f64::from).collect::<Vec<_>>()));
            for turn in 0..240 {
                let slopes = task.slopes([&signals[0], &signals[1], &signals[2]], cells);
                signals[turn % 3] = cut(turn % 3, &slopes[turn % 3]);
            }
            most = most.max(task.coupling([&signals[0], &signals[1], &signals[2]], cells) / share_of(cells));
        }
        out.push((basis.blocks[block], most));
    }
    Ok(out)
}

/// Runs `work` on every item, three at a time, and gives the results in order.
fn on_threads<Item: Sync, Output: Send>(items: &[Item], work: impl Fn(&Item) -> Output + Sync) -> Vec<Output> {
    let mut out = Vec::new();
    for items in items.chunks(3) {
        out.extend(std::thread::scope(|scope| {
            let workers: Vec<_> = items.iter().map(|item| scope.spawn(|| work(item))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker finishes")).collect::<Vec<_>>()
        }));
    }
    out
}

/// `summary EPOCH READ.csv BLOCKS.csv`: for each table the median and the range over its networks of every
/// column of `HEADER`, then the strength and the rows' power of each degree, and how much the main
/// blocks of two networks overlap, against sets drawn anew among the blocks of one degree and dimension
/// (*tied*) and among all blocks (*any*).
fn summary(epoch: &str, read: &str, blocks: &str) -> Result<()> {
    let text = std::fs::read_to_string(read)?;
    let columns: Vec<&str> = HEADER.split(',').collect();
    let rows: Vec<Vec<&str>> =
        text.lines().skip(1).map(|line| line.split(',').collect()).filter(|row: &Vec<&str>| row[2] == epoch).collect();
    let block_text = std::fs::read_to_string(blocks)?;
    let block_rows: Vec<Vec<&str>> = block_text
        .lines()
        .skip(1)
        .map(|line| line.split(',').collect())
        .filter(|row: &Vec<&str>| row[2] == epoch)
        .collect();
    for name in NAMES {
        let mine: Vec<&Vec<&str>> = rows.iter().filter(|row| row[0] == name).collect();
        if mine.is_empty() {
            continue;
        }
        println!("{name}, {} networks", mine.len());
        for (place, column) in columns.iter().enumerate().skip(3) {
            let mut values: Vec<f64> =
                mine.iter().map(|row| row[place].parse()).collect::<std::result::Result<_, _>>()?;
            values.sort_by(f64::total_cmp);
            println!(
                "  {column:<22} {:.3} [{:.3}, {:.3}]",
                median(values.clone()),
                values[0],
                values[values.len() - 1]
            );
        }
        // For each network its blocks: degree, dimension, the share of the rows and of the strength.
        let networks: Vec<Vec<(usize, usize, f64, f64)>> = mine
            .iter()
            .map(|row| {
                let own = block_rows.iter().filter(|block| block[0] == name && block[1] == row[1]);
                own.map(|block| Ok((block[4].parse()?, block[5].parse()?, block[6].parse()?, block[7].parse()?)))
                    .collect::<Result<_>>()
            })
            .collect::<Result<_>>()?;
        if networks[0].is_empty() {
            continue;
        }
        let kinds: std::collections::BTreeSet<(usize, usize)> =
            networks[0].iter().map(|block| (block.1, block.0)).collect();
        for (degree, dimension) in kinds {
            let of_kind = |network: &Vec<(usize, usize, f64, f64)>| -> Vec<(f64, f64)> {
                network
                    .iter()
                    .filter(|block| (block.1, block.0) == (degree, dimension))
                    .map(|block| (block.2, block.3))
                    .collect()
            };
            let count = of_kind(&networks[0]).len();
            let over = |read: &dyn Fn(&(f64, f64)) -> f64| {
                networks.iter().map(|network| of_kind(network).iter().map(read).sum()).collect::<Vec<f64>>()
            };
            let (table, strength) = (over(&|block| block.0), over(&|block| block.1));
            let main = over(&|block| f64::from(u8::from(block.1 >= MAIN_SHARE)));
            println!(
                "  degree {degree} dimension {dimension}: {count} blocks, {:.3} of the dimensions, rows {:.3}, strength {:.3} [{:.3}, {:.3}], \
                 a block is main in {:.2} of the networks",
                (count * dimension) as f64 / (ORDER - 1) as f64,
                median(table),
                median(strength.clone()),
                strength.iter().copied().fold(f64::INFINITY, f64::min),
                strength.iter().copied().fold(0.0, f64::max),
                main.iter().sum::<f64>() / (count * networks.len()) as f64
            );
        }
        let chosen: Vec<Vec<bool>> =
            networks.iter().map(|network| network.iter().map(|block| block.3 >= MAIN_SHARE).collect()).collect();
        let overlap = |chosen: &[Vec<bool>]| {
            let mut shares = Vec::new();
            for (place, first) in chosen.iter().enumerate() {
                for second in &chosen[..place] {
                    let both = first.iter().zip(second).filter(|(x, y)| **x && **y).count() as f64;
                    let either = first.iter().zip(second).filter(|(x, y)| **x || **y).count() as f64;
                    shares.push(both / either.max(1.0));
                }
            }
            shares.iter().sum::<f64>() / shares.len().max(1) as f64
        };
        let mut random = Random(0x7469656473);
        let mut redrawn = |tied: bool| {
            let mut values: Vec<f64> = (0..1000)
                .map(|_| {
                    let sets: Vec<Vec<bool>> = chosen
                        .iter()
                        .map(|set| {
                            let mut set = set.clone();
                            let mut places: Vec<Vec<usize>> = Vec::new();
                            for place in 0..set.len() {
                                let kind = |place: usize| (networks[0][place].0, networks[0][place].1);
                                match places.iter_mut().find(|places| !tied || kind(places[0]) == kind(place)) {
                                    Some(places) => places.push(place),
                                    None => places.push(vec![place]),
                                }
                            }
                            for places in places {
                                let mut values: Vec<bool> = places.iter().map(|&place| set[place]).collect();
                                random.shuffle(&mut values);
                                places.iter().zip(values).for_each(|(&place, value)| set[place] = value);
                            }
                            set
                        })
                        .collect();
                    overlap(&sets)
                })
                .collect();
            values.sort_by(f64::total_cmp);
            format!("{:.3} [{:.3}, {:.3}]", values[500], values[25], values[975])
        };
        println!(
            "  main blocks shared by two networks {:.3}, redrawn among tied {}, among any {}",
            overlap(&chosen),
            redrawn(true),
            redrawn(false)
        );
    }
    Ok(())
}

/// The command `groups`: `tables DIR`, `blocks`, `gains OUT.csv SPLITS UNITS NAME...`,
/// `ties SPLITS STARTS NAME...`, `summary EPOCH READ.csv BLOCKS.csv`, `read OUT.csv BLOCKS.csv FILE.bin...`, `rules` and
/// `rules-read EPOCH OUT.csv FILE.bin...`, a file being `.../NAME/ckpt/RUN/eEPOCH.bin`.
pub fn command(args: &[String], variant: model::Variant) -> Result<()> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match &words[..] {
        ["tables", directory] => {
            std::fs::create_dir_all(directory)?;
            for name in NAMES {
                std::fs::write(Path::new(directory).join(format!("{name}.txt")), Task::named(name)?.text())?;
            }
        }
        ["blocks"] => {
            for name in NAMES {
                if let Some((group, _)) = Task::named(name)?.waves {
                    let mut counts: Vec<(Block, usize)> = Vec::new();
                    for block in Basis::of(&group).blocks {
                        match counts.iter_mut().find(|(known, _)| *known == block) {
                            Some((_, count)) => *count += 1,
                            None => counts.push((block, 1)),
                        }
                    }
                    counts.sort_by_key(|(block, _)| (block.degree, block.dimension));
                    let list: Vec<String> =
                        counts.iter().map(|(block, count)| format!("{count} of degree {} dimension {}", block.degree, block.dimension)).collect();
                    println!("{name}: {}", list.join(", "));
                }
            }
        }
        ["gains", out, splits, units, names @ ..] => {
            let units: usize = units.parse()?;
            let splits: Vec<u32> = splits.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
            let items: Vec<(&str, u32)> = names.iter().flat_map(|&name| splits.iter().map(move |&split| (name, split))).collect();
            let mut text = format!("{GAIN_HEADER}\n");
            for rows in on_threads(&items, |&(name, split)| gains(name, split, units)) {
                rows?.into_iter().for_each(|row| text += &(row + "\n"));
            }
            std::fs::write(out, text)?;
        }
        ["ties", splits, starts, names @ ..] => {
            let starts: usize = starts.parse()?;
            let splits: Vec<u32> = splits.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
            for name in names {
                for split in std::iter::once(None).chain(splits.iter().map(Some)) {
                    let cells = split.map_or(vec![true; ORDER * ORDER], |&split| Task::trained(split));
                    let list: Vec<(Block, f64)> = block_gains(name, &cells, starts)?;
                    let place = split.map_or("whole".into(), |split| format!("half {split}"));
                    let kinds: std::collections::BTreeSet<(usize, usize)> =
                        list.iter().map(|(block, _)| (block.degree, block.dimension)).collect();
                    for (degree, dimension) in kinds {
                        let of_kind = |(block, _): &&(Block, f64)| (block.degree, block.dimension) == (degree, dimension);
                        let mut gains: Vec<f64> = list.iter().filter(of_kind).map(|(_, gain)| *gain).collect();
                        gains.sort_by(f64::total_cmp);
                        println!(
                            "{name}, {place}: {} blocks of degree {degree} dimension {dimension}, gains {:.3} [{:.3}, {:.3}]",
                            gains.len(), median(gains.clone()), gains[0], gains[gains.len() - 1]
                        );
                    }
                }
            }
        }
        ["rules"] => rules::describe()?,
        ["rules-read", epoch, out, files @ ..] => rules::report(epoch, out, files, Shape::parse("128", "1", "128", variant)?)?,
        ["read", out, blocks, files @ ..] => {
            let shape = Shape::parse("128", "1", "128", variant)?;
            let read = |file: &&str| -> Result<(String, Vec<String>)> {
                let (name, run, seed, epoch) = place_of(file)?;
                checkpoint(&name, &run, (seed, epoch), &State::load(Path::new(file))?.params, shape)
            };
            let (mut text, mut block_text) = (format!("{HEADER}\n"), format!("{BLOCK_HEADER}\n"));
            for result in on_threads(files, read) {
                let (row, rows) = result?;
                text += &(row + "\n");
                rows.into_iter().for_each(|row| block_text += &(row + "\n"));
            }
            std::fs::write(out, text)?;
            std::fs::write(blocks, block_text)?;
        }
        ["summary", epoch, read, blocks] => summary(epoch, read, blocks)?,
        _ => return Err("usage: groups tables DIR | blocks | gains OUT.csv SPLITS UNITS NAME... | ties SPLITS STARTS NAME... | rules | rules-read EPOCH OUT.csv FILE.bin... | read OUT.csv BLOCKS.csv FILE.bin... | summary EPOCH READ.csv BLOCKS.csv".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn groups() -> Vec<(Group, Vec<(usize, usize, usize)>)> {
        vec![
            (Group::cyclic(), vec![(1, 1, 2), (2, 2, 47)]),
            (Group::abelian(&[2, 48]), vec![(1, 1, 4), (2, 2, 46)]),
            (Group::abelian(&[2, 2, 2, 2, 2, 3]), vec![(1, 1, 32), (2, 2, 32)]),
            (Group::dihedral(), vec![(1, 1, 4), (2, 4, 23)]),
        ]
    }

    /// The blocks of the known groups, and that the blocks of every table's group fill the 96 functions.
    #[test]
    fn blocks_are_the_real_representations() {
        for (group, expected) in groups() {
            let blocks = Basis::of(&group).blocks;
            for &(degree, dimension, count) in &expected {
                assert_eq!(blocks.iter().filter(|&&block| block == Block { dimension, degree }).count(), count);
            }
            assert_eq!(blocks.len(), expected.iter().map(|(_, _, count)| count).sum::<usize>());
        }
        for name in NAMES {
            if let Some((group, _)) = Task::named(name).unwrap().waves {
                assert_eq!(group.inverse.len(), ORDER, "{name}");
                assert_eq!(
                    Basis::of(&group).blocks.iter().map(|block| block.dimension).sum::<usize>(),
                    ORDER,
                    "{name}"
                );
            }
        }
    }

    /// Every table is a Latin square on the nonzero labels but for the scrambled ones, and `division` is
    /// the table that `Split` holds.
    #[test]
    fn tables_are_latin_squares() {
        for name in NAMES {
            let task = Task::named(name).unwrap();
            assert_eq!(task.answers.len(), P * ORDER);
            assert!(task.answers[..ORDER].iter().all(|&answer| answer == 0));
            if !name.starts_with("scrambled") {
                for line in 1..P {
                    let sorted = |mut line: Vec<usize>| {
                        line.sort_unstable();
                        line
                    };
                    assert_eq!(
                        sorted((1..P).map(|other| task.answer(line, other)).collect()),
                        (1..P).collect::<Vec<_>>(),
                        "{name}"
                    );
                    assert_eq!(
                        sorted((1..P).map(|other| task.answer(other, line)).collect()),
                        (1..P).collect::<Vec<_>>(),
                        "{name}"
                    );
                }
            }
        }
        let division = Task::named("division").unwrap();
        assert!(Split::new(3).train.iter().all(|&[a, b, q]| division.answer(a as usize, b as usize) == q as usize));
        let scrambled = Task::named("scrambled-40").unwrap();
        let changed = scrambled.answers.iter().zip(&division.answers).filter(|(x, y)| x != y).count() as f64;
        assert!((changed / (ORDER * ORDER) as f64 - 0.4 * 95.0 / 96.0).abs() < 0.01, "{changed}");
    }

    /// The bound of the module's text on every group: a random unit cut to one block stays under
    /// `√(N / D)`, and alternating maximization from it ends at a unit of rank one that reaches the bound
    /// of its block.
    #[test]
    fn the_gain_of_a_block_is_bounded_by_its_degree() {
        for name in ["renamed", "elementary", "dihedral", "triples", "matrices"] {
            let task = Task::named(name).unwrap();
            let (group, namings) = task.waves.as_ref().unwrap();
            let basis = Basis::of(group);
            let whole = vec![true; ORDER * ORDER];
            let mut random = Random(5);
            for block in 1..basis.blocks.len() {
                let bound = (ORDER as f64 / basis.blocks[block].degree as f64).sqrt();
                let cut = |signal: &[f64]| {
                    let part = basis.part(signal, &namings[0], block);
                    let size = length(&part);
                    namings[0].iter().map(|&element| part[element] / size).collect::<Vec<f64>>()
                };
                let mut signals =
                    [0; 3].map(|_| cut(&random.normals(ORDER, 1.0).into_iter().map(f64::from).collect::<Vec<_>>()));
                for turn in 0..600 {
                    let slopes = task.slopes([&signals[0], &signals[1], &signals[2]], &whole);
                    let gain = dot(&slopes[0], &signals[0]);
                    assert!(gain.abs() <= bound + 1e-9, "{name} {block}: {gain} over {bound}");
                    signals[turn % 3] = cut(&slopes[turn % 3]);
                }
                let gain = task.coupling([&signals[0], &signals[1], &signals[2]], &whole);
                assert!((gain - bound).abs() < 1e-3 * bound, "{name} {block}: {gain} against {bound}");
                let part = basis.part(&signals[0], &namings[0], block);
                assert!(
                    (effective_rank(group, &part, basis.blocks[block].degree as f64) - 1.0).abs() < 1e-2,
                    "{name} {block}"
                );
            }
        }
    }

    /// The blocks below the largest degree see `triples` modulo 4 elements, `matrices` modulo 2, and
    /// `elementary` modulo its three-cycle.
    #[test]
    fn the_blocks_of_small_degree_see_a_quotient() {
        for (name, order) in [("triples", 4), ("matrices", 2), ("elementary", 3), ("division", 48)] {
            let (group, _) = Task::named(name).unwrap().waves.unwrap();
            let kernel = Basis::of(&group).common_kernel(&group);
            assert_eq!(kernel.iter().filter(|&&inside| inside).count(), order, "{name}");
        }
    }

    /// `cycles` is the table of the group that `Group::of_quotients` finds in it.
    #[test]
    fn the_group_of_the_cycles() {
        let task = Task::named("cycles").unwrap();
        let (group, [naming, _, _]) = task.waves.as_ref().unwrap();
        for numerator in 1..P {
            for divisor in 1..P {
                let answer = task.answer(numerator, divisor);
                assert_eq!(group.quotient(naming[numerator - 1], naming[divisor - 1]), naming[answer - 1]);
                assert_eq!(group.product[naming[answer - 1]][naming[divisor - 1]], naming[numerator - 1]);
            }
        }
    }

    /// Power in two waves of `ℤ/96` fills four dimensions, power spread evenly all 95.
    #[test]
    fn the_filled_dimension_counts_the_blocks() {
        let basis = Basis::of(&Group::cyclic());
        let naming: Vec<usize> = (0..ORDER).collect();
        let wave =
            |frequency: usize, place: usize| (std::f64::consts::TAU * (frequency * place) as f64 / ORDER as f64).cos();
        let signal: Vec<f64> = naming.iter().map(|&place| wave(5, place) + wave(11, place) + 3.0).collect();
        assert!((basis.filled(&basis.powers(&signal, &naming)) - 4.0).abs() < 1e-9);
        let even: Vec<f64> = basis.blocks.iter().map(|block| block.dimension as f64).collect();
        assert!((basis.filled(&even) - 95.0).abs() < 1e-9);
    }
}
