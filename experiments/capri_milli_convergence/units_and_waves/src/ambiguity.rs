//! Number of nonzero quotients left indistinguishable by sets of exact character phases.
//! A phase and its complex conjugate always define the same equivalence relation.

use crate::Outcome;
use crate::network;
use crate::spectrum::{FREQUENCIES, ORDER};
use crate::split::MODULUS;
use crate::statistics::{character_powers, greatest_common_divisor};
use std::path::Path;

struct Profile {
    order: [usize; FREQUENCIES],
    shares: [f64; FREQUENCIES],
    remaining: [usize; FREQUENCIES],
}

impl Profile {
    fn new(powers: [f64; FREQUENCIES]) -> Option<Self> {
        let total: f64 = powers.iter().sum();
        if total <= 0.0 || !total.is_finite() || powers.iter().any(|power| *power < 0.0) {
            return None;
        }
        let mut order = std::array::from_fn(|index| index + 1);
        order.sort_by(|left, right| powers[right - 1].total_cmp(&powers[left - 1]));
        let shares = order.map(|index| powers[index - 1] / total);
        let mut multiplicity = ORDER;
        let remaining = order.map(|index| {
            if powers[index - 1] > 0.0 {
                multiplicity = greatest_common_divisor(multiplicity, index);
            }
            multiplicity
        });
        Some(Self { order, shares, remaining })
    }

    /// With an empty observation all 96 phases of the quotient are still possible.
    fn threshold(&self, minimum: f64) -> (usize, usize) {
        let count = self.shares.partition_point(|share| *share >= minimum);
        let multiplicity = if count == 0 { ORDER } else { self.remaining[count - 1] };
        (count, multiplicity)
    }
}

/// Partition variance according to the action of multiplication by 22 on a quartet.
fn quartet_powers(powers: &[f64; FREQUENCIES]) -> [f64; 3] {
    let mut sums = [0.0; 3];
    for (index, power) in powers.iter().enumerate() {
        let part = match (index + 1) % 4 {
            1 | 3 => 0,
            2 => 1,
            _ => 2,
        };
        sums[part] += power;
    }
    sums
}

/// Independent spatial check on the same unit means, without selecting any frequencies.
fn agrees_with_activations(units: &[network::Unit], [odd, paired, invariant]: [f64; 3]) -> bool {
    let mut opposite = 0.0;
    let mut within = 0.0;
    let mut total = 0.0;
    for unit in units {
        total += unit.size();
        let weight = unit.written / ORDER as f64;
        for quotient in 1..MODULUS {
            let value = unit.means[quotient];
            let negative = unit.means[MODULUS - quotient];
            let neighbor = 22 * quotient % MODULUS;
            let average = (value + negative + unit.means[neighbor] + unit.means[MODULUS - neighbor]) / 4.0;
            opposite += weight * ((value - negative) / 2.0).powi(2);
            within += weight * (value - average).powi(2);
        }
    }
    let close = |difference: f64| difference.abs() <= 1e-9 * total;
    close(odd - opposite) && close(odd + paired - within) && close(odd + paired + invariant - total)
}

pub(super) fn run(files: &[&str]) -> Outcome {
    println!(concat!(
        "weights\tfirst\tsecond\tthird\tfourth\tfirst_share\tsecond_share\tthird_share\tfourth_share",
        "\tone\ttwo\tthree\tfour\tcount_2\tminimum_2\tcount_5\tminimum_5\tcount_10\tminimum_10",
        "\todd_power\tpaired_power\tinvariant_power"
    ));
    for file in files {
        let path = Path::new(file);
        if path.metadata()?.len() != 4 * crate::model::PARAMETERS as u64 {
            return Err(format!("unexpected weight count in {file}").into());
        }
        let units = network::of_units(path, network::unit_of_table)?;
        let powers = character_powers(&units);
        let profile = Profile::new(powers).ok_or("invalid character spectrum")?;
        let portions = quartet_powers(&powers);
        if !agrees_with_activations(&units, portions) {
            return Err(format!("quartet powers disagree with unit means in {file}").into());
        }
        print!("{file}");
        for index in &profile.order[..4] {
            print!("\t{index}");
        }
        for share in &profile.shares[..4] {
            print!("\t{share:.12}");
        }
        for multiplicity in &profile.remaining[..4] {
            print!("\t{multiplicity}");
        }
        for minimum in [0.02, 0.05, 0.10] {
            let (count, multiplicity) = profile.threshold(minimum);
            print!("\t{count}\t{multiplicity}");
        }
        let [odd, paired, invariant] = portions;
        println!("\t{odd:.16e}\t{paired:.16e}\t{invariant:.16e}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_character_contributes_to_the_expected_quartet_contrast() {
        let logarithms = crate::spectrum::logarithms();
        for character in 1..=FREQUENCIES {
            let mut means = vec![123.0; MODULUS];
            for quotient in 1..MODULUS {
                let turns = (character * logarithms[quotient]) as f64 / ORDER as f64;
                means[quotient] = 5.0 + (std::f64::consts::TAU * turns).cos();
            }
            let units = [network::Unit { written: 2.0, means, whole: 0.0, beside_zero: 0.0 }];
            let portions = quartet_powers(&character_powers(&units));
            assert!(agrees_with_activations(&units, portions));
            assert!(!agrees_with_activations(&units, [0.0; 3]));
            let largest = portions.into_iter().fold(0.0, f64::max);
            let expected = if character == FREQUENCIES { 2.0 } else { 1.0 };
            assert!((largest - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn a_weaker_character_separates_the_last_four_members() {
        let mut powers = [0.0; FREQUENCIES];
        powers[3] = 65.0;
        powers[43] = 30.0;
        powers[10] = 5.0;
        let profile = Profile::new(powers).unwrap();
        assert_eq!(&profile.remaining[..4], &[4, 4, 1, 1]);
        assert_eq!(profile.threshold(0.10), (2, 4));
        assert_eq!(profile.threshold(0.05), (3, 1));
    }

    #[test]
    fn empty_selection_and_ties_are_explicit() {
        let flat = Profile::new([1.0; FREQUENCIES]).unwrap();
        assert_eq!(flat.threshold(0.05), (0, ORDER));
        assert_eq!(flat.threshold(0.02), (FREQUENCIES, 1));
        assert_eq!(&flat.order[..4], &[1, 2, 3, 4]);
        assert!(Profile::new([0.0; FREQUENCIES]).is_none());
        assert!(Profile::new([f64::NAN; FREQUENCIES]).is_none());
    }

    #[test]
    fn every_pair_agrees_with_direct_phase_counting() {
        for first in 1..=FREQUENCIES {
            for second in 1..=FREQUENCIES {
                let mut powers = [0.0; FREQUENCIES];
                powers[first - 1] += 2.0;
                powers[second - 1] += 1.0;
                let profile = Profile::new(powers).unwrap();
                let matching =
                    (0..ORDER).filter(|shift| first * shift % ORDER == 0 && second * shift % ORDER == 0).count();
                assert_eq!(profile.threshold(0.05).1, matching);
            }
        }
    }
}
