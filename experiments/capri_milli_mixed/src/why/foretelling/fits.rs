//! Fitting `ln` of a time to the features of the fitting seeds, and scoring what is foretold of the testing seeds.

use crate::data::Random;

/// The penalties tried, in units of one seed's weight.
const PENALTIES: [f64; 6] = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0];
/// The draws of the bootstrap and of the dealing at random.
const DRAWS: usize = 2000;

pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The solution of `matrix · x = right`, `matrix` symmetric and positive, by elimination.
fn solved(mut matrix: Vec<Vec<f64>>, mut right: Vec<f64>) -> Vec<f64> {
    let size = right.len();
    for pivot in 0..size {
        for row in pivot + 1..size {
            let factor = matrix[row][pivot] / matrix[pivot][pivot];
            for column in pivot..size {
                matrix[row][column] -= factor * matrix[pivot][column];
            }
            right[row] -= factor * right[pivot];
        }
    }
    for pivot in (0..size).rev() {
        let known: f64 = (pivot + 1..size).map(|column| matrix[pivot][column] * right[column]).sum();
        right[pivot] = (right[pivot] - known) / matrix[pivot][pivot];
    }
    right
}

/// A ridge regression on features in units of their spread over the seeds it was fitted to.
pub struct Ridge {
    middles: Vec<f64>,
    spreads: Vec<f64>,
    pub slopes: Vec<f64>,
    level: f64,
    pub penalty: f64,
}

impl Ridge {
    pub fn new(features: &[Vec<f64>], targets: &[f64], penalty: f64) -> Self {
        let count = features[0].len();
        let column = |at: usize| features.iter().map(|row| row[at]).collect::<Vec<f64>>();
        let middles: Vec<f64> = (0..count).map(|at| mean(&column(at))).collect();
        let spreads: Vec<f64> = (0..count)
            .map(|at| mean(&column(at).iter().map(|value| (value - middles[at]).powi(2)).collect::<Vec<_>>()).sqrt())
            // A feature that does not differ over the seeds tells nothing.
            .map(|spread| if spread > 1e-12 { spread } else { f64::INFINITY })
            .collect();
        let level = mean(targets);
        let scaled: Vec<Vec<f64>> =
            features.iter().map(|row| (0..count).map(|at| (row[at] - middles[at]) / spreads[at]).collect()).collect();
        let product = |one: usize, other: usize| scaled.iter().map(|row| row[one] * row[other]).sum::<f64>();
        let matrix = (0..count)
            .map(|one| (0..count).map(|other| product(one, other) + if one == other { penalty } else { 0.0 }).collect())
            .collect();
        let right = (0..count)
            .map(|at| scaled.iter().zip(targets).map(|(row, target)| row[at] * (target - level)).sum())
            .collect();
        Ridge { slopes: solved(matrix, right), middles, spreads, level, penalty }
    }

    pub fn foretold(&self, row: &[f64]) -> f64 {
        let of = |at: usize| self.slopes[at] * (row[at] - self.middles[at]) / self.spreads[at];
        self.level + (0..row.len()).map(of).sum::<f64>()
    }
}

/// The mean square error on each seed of the ridge fitted to the others.
pub fn left_out(features: &[Vec<f64>], targets: &[f64], penalty: f64) -> f64 {
    let errors: Vec<f64> = (0..targets.len())
        .map(|out| {
            let others = |at: &usize| *at != out;
            let rows: Vec<Vec<f64>> = (0..targets.len()).filter(others).map(|at| features[at].clone()).collect();
            let aims: Vec<f64> = (0..targets.len()).filter(others).map(|at| targets[at]).collect();
            (Ridge::new(&rows, &aims, penalty).foretold(&features[out]) - targets[out]).powi(2)
        })
        .collect();
    mean(&errors)
}

/// The ridge of the penalty that errs least on the seed left out.
pub fn ridge(features: &[Vec<f64>], targets: &[f64]) -> Ridge {
    let errs = |penalty: &f64| left_out(features, targets, *penalty);
    let best = PENALTIES.into_iter().min_by(|one, other| errs(one).total_cmp(&errs(other))).unwrap();
    Ridge::new(features, targets, best)
}

/// The place of the feature whose line errs least on the seed left out.
pub fn best_single(features: &[Vec<f64>], targets: &[f64]) -> usize {
    let errs = |at: usize| left_out(&chosen(features, &[at]), targets, 1e-9);
    (0..features[0].len()).min_by(|&one, &other| errs(one).total_cmp(&errs(other))).unwrap()
}

/// The columns `at` of the features.
pub fn chosen(features: &[Vec<f64>], at: &[usize]) -> Vec<Vec<f64>> {
    features.iter().map(|row| at.iter().map(|&at| row[at]).collect()).collect()
}

/// `1 − Σ (target − foretold)² / Σ (target − level)²`.
pub fn explained(foretold: &[f64], targets: &[f64], level: f64) -> f64 {
    let errors: f64 = foretold.iter().zip(targets).map(|(one, target)| (one - target).powi(2)).sum();
    1.0 - errors / targets.iter().map(|target| (target - level).powi(2)).sum::<f64>()
}

/// The ranks of the values, equal ones sharing their mean rank.
fn ranks(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .map(|value| {
            let below = values.iter().filter(|other| *other < value).count() as f64;
            let equal = values.iter().filter(|other| *other == value).count() as f64;
            below + (equal - 1.0) / 2.0
        })
        .collect()
}

pub fn correlation(one: &[f64], other: &[f64]) -> f64 {
    let (left, right) = (mean(one), mean(other));
    let product: f64 = one.iter().zip(other).map(|(a, b)| (a - left) * (b - right)).sum();
    let square = |values: &[f64], middle: f64| values.iter().map(|value| (value - middle).powi(2)).sum::<f64>();
    product / (square(one, left) * square(other, right)).sqrt()
}

/// Spearman's rank correlation.
pub fn rank_correlation(one: &[f64], other: &[f64]) -> f64 {
    correlation(&ranks(one), &ranks(other))
}

/// What the foretold values are worth on the testing seeds.
pub struct Worth {
    pub explained: f64,
    pub ranks: f64,
    /// The middle 95% over draws of the testing seeds.
    pub interval: [f64; 2],
    /// The 95th percentile of `explained` when the foretold values are dealt to the seeds at random.
    pub chance: f64,
}

pub fn worth(foretold: &[f64], targets: &[f64], level: f64) -> Worth {
    let mut random = Random(0x666f726574656c6c);
    let sorted = |mut values: Vec<f64>| {
        values.retain(|value| value.is_finite());
        values.sort_by(f64::total_cmp);
        values
    };
    let drawn = sorted(
        (0..DRAWS)
            .map(|_| {
                let at: Vec<usize> = targets.iter().map(|_| random.below(targets.len())).collect();
                let of = |values: &[f64]| at.iter().map(|&at| values[at]).collect::<Vec<_>>();
                explained(&of(foretold), &of(targets), level)
            })
            .collect(),
    );
    let dealt = sorted(
        (0..DRAWS)
            .map(|_| {
                let mut foretold = foretold.to_vec();
                random.shuffle(&mut foretold);
                explained(&foretold, targets, level)
            })
            .collect(),
    );
    let at = |values: &[f64], share: f64| values[((values.len() - 1) as f64 * share) as usize];
    Worth {
        explained: explained(foretold, targets, level),
        ranks: rank_correlation(foretold, targets),
        interval: [at(&drawn, 0.025), at(&drawn, 0.975)],
        chance: at(&dealt, 0.95),
    }
}

/// The 95th percentile of `score` when the foretold values are dealt to the seeds at random.
pub fn dealt(foretold: &[f64], score: impl Fn(&[f64]) -> f64) -> f64 {
    let mut random = Random(0x6465616c74);
    let mut scores: Vec<f64> = (0..DRAWS)
        .map(|_| {
            let mut foretold = foretold.to_vec();
            random.shuffle(&mut foretold);
            score(&foretold)
        })
        .collect();
    scores.sort_by(f64::total_cmp);
    scores[(DRAWS - 1) * 95 / 100]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Targets that are 3 + 2 of the first of six features and a noise of a tenth of that: the foreteller finds the feature, and
    /// explains nearly all on seeds that it has not seen; of targets that are noise alone it explains nothing.
    #[test]
    fn a_line_is_found_and_noise_is_not() {
        let mut random = Random(3);
        let mut drawn = |count: usize| -> Vec<Vec<f64>> {
            (0..count).map(|_| random.normals(6, 1.0).into_iter().map(f64::from).collect()).collect()
        };
        let (fitted, tested) = (drawn(20), drawn(200));
        let line = |rows: &[Vec<f64>]| rows.iter().map(|row| 3.0 + 2.0 * row[0] + 0.2 * row[5]).collect::<Vec<f64>>();
        let known = |rows: &[Vec<f64>]| rows.iter().map(|row| row[..5].to_vec()).collect::<Vec<_>>();
        let (aims, truth) = (line(&fitted), line(&tested));
        assert_eq!(best_single(&known(&fitted), &aims), 0);
        let model = ridge(&known(&fitted), &aims);
        let foretold: Vec<f64> = known(&tested).iter().map(|row| model.foretold(row)).collect();
        let good = worth(&foretold, &truth, mean(&aims));
        assert!(good.explained > 0.9 && good.interval[0] > 0.8 && good.chance < 0.2 && good.ranks > 0.9);
        let noise = |rows: &[Vec<f64>]| rows.iter().map(|row| row[5]).collect::<Vec<f64>>();
        let model = ridge(&known(&fitted), &noise(&fitted));
        let foretold: Vec<f64> = known(&tested).iter().map(|row| model.foretold(row)).collect();
        assert!(explained(&foretold, &noise(&tested), mean(&noise(&fitted))) < 0.1);
    }

    #[test]
    fn equal_values_share_a_rank() {
        assert_eq!(ranks(&[2.0, 1.0, 2.0]), [1.5, 0.0, 1.5]);
        assert!((rank_correlation(&[1.0, 2.0, 3.0], &[1.0, 8.0, 27.0]) - 1.0).abs() < 1e-12);
    }
}
