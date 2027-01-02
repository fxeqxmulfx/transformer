//! Exact nonnegative masses, approximate characters and certified row
//! decompositions. All angles and rotations are proposals. Only integer
//! inequalities matter for the final estimate.
use super::{P, PAIRS, Profile};
use crate::Outcome;

pub(super) const SCALE: u128 = 1 << 36;
pub(super) type Mass = [u128; P];
pub(super) type Matrix = Vec<[Coordinate; P]>;

pub(super) fn ceiling_root(square: u128) -> u128 {
    let root = square.isqrt();
    root + u128::from(root * root != square)
}

/// Preserve a strict winner whenever any dyadic mass exceeds one half.
/// No label or task rule enters this check.
pub(super) fn quantize(probabilities: &Profile, scores: &[f64]) -> Outcome<Mass> {
    if scores.len() != P
        || scores.iter().any(|value| !value.is_finite())
        || probabilities.iter().any(|value| !(0.0..=1.0).contains(value))
        || (probabilities.iter().sum::<f64>() - 1.0).abs() > 1e-13
    {
        return Err("invalid predictions".into());
    }
    let winner = (0..P).max_by(|&first, &second| scores[first].total_cmp(&scores[second])).unwrap();
    let mut mass = probabilities.map(|value| (value * SCALE as f64) as u128);
    mass[winner] = 0;
    mass[winner] = SCALE.checked_sub(mass.iter().sum()).ok_or("mass exceeds one")?;
    for (class, &amount) in mass.iter().enumerate() {
        if amount > SCALE / 2 && (0..P).any(|other| class != other && scores[other] >= scores[class]) {
            return Err("a majority mass does not identify a unique logit maximum".into());
        }
    }
    Ok(mass)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Coordinate {
    pub(super) real: i128,
    pub(super) imaginary: i128,
}

impl Coordinate {
    pub(super) fn propose(real: f64, imaginary: f64) -> Outcome<Self> {
        let convert = |component: f64| {
            if component.abs() <= 2.0 { Ok((component * SCALE as f64) as i128) } else { Err("invalid coordinate") }
        };
        Ok(Self { real: convert(real)?, imaginary: convert(imaginary)? })
    }

    fn conjugate(self) -> Self {
        Self { real: self.real, imaginary: -self.imaginary }
    }

    fn magnitude_upper(self) -> u128 {
        self.real.unsigned_abs() + self.imaginary.unsigned_abs()
    }

    fn product_add(&mut self, first: Self, second: Self) {
        self.real += first.real * second.real - first.imaginary * second.imaginary;
        self.imaginary += first.real * second.imaginary + first.imaginary * second.real;
    }
}

pub(super) struct Characters {
    pub(super) phases: [Coordinate; P],
    pub(super) error: u128,
}

impl Characters {
    pub(super) fn propose() -> Outcome<Self> {
        let mut phases = [Coordinate::default(); P];
        for index in 0..=PAIRS {
            let (sine, cosine) = (std::f64::consts::TAU * index as f64 / P as f64).sin_cos();
            phases[index] = Coordinate::propose(cosine, -sine)?;
            phases[(P - index) % P] = phases[index].conjugate();
        }
        Self::check(phases)
    }

    pub(super) fn check(phases: [Coordinate; P]) -> Outcome<Self> {
        let unit = SCALE as i128;
        if phases[0] != (Coordinate { real: unit, imaginary: 0 }) {
            return Err("expected the unit at index zero".into());
        }
        let mut sum = Coordinate::default();
        let mut defect = 0;
        for (index, &first) in phases.iter().enumerate() {
            if first.real.unsigned_abs() > SCALE
                || first.imaginary.unsigned_abs() > SCALE
                || first.real.pow(2) + first.imaginary.pow(2) > unit.pow(2)
                || first.conjugate() != phases[(P - index) % P]
            {
                return Err("invalid character contraction or reflection".into());
            }
            sum.real += first.real;
            sum.imaginary += first.imaginary;
        }
        for (index, &first) in phases.iter().enumerate() {
            for (other, &second) in phases.iter().enumerate() {
                let target = phases[(index + other) % P];
                let mut difference = Coordinate { real: -unit * target.real, imaginary: -unit * target.imaginary };
                difference.product_add(first, second);
                defect = defect.max(difference.magnitude_upper());
            }
        }
        let error = 2 * defect.div_ceil(SCALE) + sum.magnitude_upper().div_ceil(P as u128);
        Ok(Self { phases, error })
    }

    /// The exact Fourier matrix has denominator SCALE².
    pub(super) fn matrix(&self, probabilities: &[Mass], frequency: usize) -> Matrix {
        let wave: [Coordinate; P] = std::array::from_fn(|index| self.phases[(frequency * index) % P]);
        let mut result = vec![[Coordinate::default(); P]; P];
        for (output, row) in result.iter_mut().flatten().zip(probabilities) {
            for (&mass, phase) in row.iter().zip(&wave) {
                output.real += mass as i128 * phase.real;
                output.imaginary += mass as i128 * phase.imaginary;
            }
        }
        result
    }
}

/// Bound ‖I − U U*‖ by the largest absolute row sum. Each proposed
/// entry has both components bounded by two before scaling.
pub(super) fn orthogonality(matrix: &Matrix) -> Outcome<u128> {
    let mut sums = [0_u128; P];
    for (index, row) in matrix.iter().enumerate() {
        for (other, column) in matrix[..=index].iter().enumerate() {
            let mut product = Coordinate::default();
            for (&first, &second) in row.iter().zip(column) {
                product.product_add(first, second.conjugate());
            }
            if index == other {
                product.real -= (SCALE * SCALE) as i128;
            } else {
                sums[other] += product.magnitude_upper();
            }
            sums[index] += product.magnitude_upper();
        }
    }
    let error = sums.into_iter().max().unwrap().div_ceil(SCALE);
    if error >= SCALE {
        return Err("row transform has no certified lower singular bound".into());
    }
    Ok(error)
}

/// Return an upper bound on the nuclear norm. Each scalar product
/// uses SCALE³ units. For 97 terms its components are below 2^117.
/// Round magnitudes upward to SCALE units before taking row norms.
pub(super) fn nuclear_upper(matrix: &Matrix, transform: &Matrix) -> Outcome<u128> {
    let error = orthogonality(transform)?;
    let mut total = 0_u128;
    for row in transform {
        let mut result = [Coordinate::default(); P];
        for (&entry, column) in row.iter().zip(matrix) {
            for (output, &value) in result.iter_mut().zip(column) {
                output.product_add(entry, value);
            }
        }
        let square = result
            .iter()
            .map(|value| {
                value.real.unsigned_abs().div_ceil(SCALE * SCALE).pow(2)
                    + value.imaginary.unsigned_abs().div_ceil(SCALE * SCALE).pow(2)
            })
            .sum();
        total += ceiling_root(square);
    }
    Ok((total * SCALE).div_ceil(SCALE - error))
}
