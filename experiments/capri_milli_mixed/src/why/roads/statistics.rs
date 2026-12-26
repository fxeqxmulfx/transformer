//! The statistics of the track, each exact or by draws of [`Random`], so that they come out the same every time.

use crate::data::Random;

pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The sample's deviation, over `count − 1`.
pub fn deviation(values: &[f64]) -> f64 {
    let middle = mean(values);
    (values.iter().map(|value| (value - middle).powi(2)).sum::<f64>() / (values.len() as f64 - 1.0)).sqrt()
}

/// The share of the variance of `values` between the two groups of the cut that makes it greatest, and the two values
/// on either side of that cut. A sample from a uniform distribution, the flattest that has one mode, gives some 0.75,
/// a normal one 0.64 and two points 1.
pub fn two_groups(values: &[f64]) -> (f64, [f64; 2]) {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (count, middle) = (sorted.len() as f64, mean(&sorted));
    let total: f64 = sorted.iter().map(|value| (value - middle).powi(2)).sum();
    let (mut below, mut best) = (0.0, (0.0, [f64::NAN; 2]));
    for cut in 1..sorted.len() {
        below += sorted[cut - 1] - middle;
        // The sums of both groups' deviations from the mean are `below` and `−below`.
        let between = below * below * (1.0 / cut as f64 + 1.0 / (count - cut as f64)) / total;
        if between > best.0 {
            best = (between, [sorted[cut - 1], sorted[cut]]);
        }
    }
    best
}

/// How often `draws` samples of `count` from a uniform distribution give [`two_groups`] a share of `share` or more.
pub fn chance_of_two_groups(share: f64, count: usize, draws: usize) -> f64 {
    let mut random = Random(0x726f616473000001);
    let hits = (0..draws).filter(|_| {
        let sample: Vec<f64> = (0..count).map(|_| random.unit()).collect();
        two_groups(&sample).0 >= share
    });
    (hits.count() + 1) as f64 / (draws + 1) as f64
}

/// The chance that a value of `first` is below one of `second`, a tie counted half: 0.5 of two groups alike.
pub fn below(first: &[f64], second: &[f64]) -> f64 {
    let wins: f64 = first
        .iter()
        .flat_map(|a| {
            second.iter().map(move |b| {
                if a < b {
                    1.0
                } else if a == b {
                    0.5
                } else {
                    0.0
                }
            })
        })
        .sum();
    wins / (first.len() * second.len()) as f64
}

/// Spearman's rank correlation, the mean rank of ties.
pub fn rank_correlation(first: &[f64], second: &[f64]) -> f64 {
    let ranks = |values: &[f64]| -> Vec<f64> {
        let rank = |value: f64| {
            values
                .iter()
                .map(|&other| {
                    if other < value {
                        1.0
                    } else if other == value {
                        0.5
                    } else {
                        0.0
                    }
                })
                .sum()
        };
        values.iter().map(|&value| rank(value)).collect()
    };
    let (first, second) = (ranks(first), ranks(second));
    let (a, b) = (mean(&first), mean(&second));
    let product: f64 = first.iter().zip(&second).map(|(x, y)| (x - a) * (y - b)).sum();
    let square = |values: &[f64], middle: f64| values.iter().map(|value| (value - middle).powi(2)).sum::<f64>();
    product / (square(&first, a) * square(&second, b)).sqrt()
}

/// The chance, two-sided, that `differences`, each with its sign drawn by a coin, have a mean as far from 0 as theirs:
/// over every choice of signs up to 20 of them that are not 0, and else over `2²⁰` drawn ones.
pub fn sign_flips(differences: &[f64]) -> f64 {
    let moved: Vec<f64> = differences.iter().copied().filter(|difference| *difference != 0.0).collect();
    let seen = moved.iter().sum::<f64>().abs() - 1e-9;
    let sum = |signs: u64| -> f64 {
        moved.iter().enumerate().map(|(at, value)| if signs >> at & 1 == 1 { -value } else { *value }).sum()
    };
    if moved.len() <= 20 {
        let all = 1u64 << moved.len();
        return (0..all).filter(|&signs| sum(signs).abs() >= seen).count() as f64 / all as f64;
    }
    let (mut random, draws) = (Random(0x726f616473000002), 1 << 20);
    ((0..draws).filter(|_| sum(random.next()).abs() >= seen).count() + 1) as f64 / (draws + 1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_groups_tell_two_heaps_from_one() {
        let (share, cut) = two_groups(&[1.0, 9.0, 1.1, 9.1, 1.2, 9.2]);
        assert!(share > 0.99 && cut == [1.2, 9.0], "{share} {cut:?}");
        // Four points of one step: 5 in all, 4 between {0, 1} and {2, 3}.
        assert!((two_groups(&[0.0, 1.0, 2.0, 3.0]).0 - 0.8).abs() < 1e-12);
        let mut random = Random(5);
        let flat: Vec<f64> = (0..20_000).map(|_| random.unit()).collect();
        assert!((two_groups(&flat).0 - 0.75).abs() < 0.01);
        assert!(
            (two_groups(&random.normals(20_000, 1.0).into_iter().map(f64::from).collect::<Vec<_>>()).0
                - 2.0 / std::f64::consts::PI)
                .abs()
                < 0.01
        );
        assert!(chance_of_two_groups(0.99, 10, 2000) < 0.01 && chance_of_two_groups(0.5, 10, 2000) > 0.99);
    }

    #[test]
    fn ranks_and_signs_give_the_values_worked_out_by_hand() {
        assert_eq!(below(&[1.0, 2.0], &[3.0, 4.0]), 1.0);
        assert_eq!(below(&[1.0, 3.0], &[1.0, 2.0]), 0.375);
        assert!((rank_correlation(&[1.0, 2.0, 3.0], &[1.0, 4.0, 9.0]) - 1.0).abs() < 1e-12);
        assert!((rank_correlation(&[1.0, 2.0, 3.0], &[1.0, 3.0, 2.0]) - 0.5).abs() < 1e-12);
        // Of 2⁵ signs only the two of one kind reach a sum of 5.
        assert_eq!(sign_flips(&[1.0; 5]), 2.0 / 32.0);
        assert_eq!(sign_flips(&[1.0, -1.0, 0.0]), 1.0);
        assert_eq!(sign_flips(&[]), 1.0);
        assert!((mean(&[1.0, 3.0]) - 2.0).abs() < 1e-12 && (deviation(&[1.0, 3.0]) - 2f64.sqrt()).abs() < 1e-12);
    }
}
