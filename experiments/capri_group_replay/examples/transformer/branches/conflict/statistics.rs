use super::geometry::Totals;

#[derive(Clone, Copy, Debug)]
pub(super) enum Metric {
    SignedProduct,
    NegativePart,
    NormProduct,
    NegativeFraction,
    Cosine,
    RelativeConflict,
    ConflictPerRound,
    PairsPerRound,
    SignDisagreement,
}

pub(super) const METRICS: [Metric; 9] = [
    Metric::SignedProduct,
    Metric::NegativePart,
    Metric::NormProduct,
    Metric::NegativeFraction,
    Metric::Cosine,
    Metric::RelativeConflict,
    Metric::ConflictPerRound,
    Metric::PairsPerRound,
    Metric::SignDisagreement,
];

impl Metric {
    pub fn terms(self, totals: Totals, rounds: usize) -> (f64, f64) {
        match self {
            Self::SignedProduct => (totals.product, totals.count as f64),
            Self::NegativePart => (totals.conflict, totals.count as f64),
            Self::NormProduct => (totals.magnitude, totals.count as f64),
            Self::NegativeFraction => (totals.negative as f64, totals.comparable as f64),
            Self::Cosine => (totals.cosine, totals.comparable as f64),
            Self::RelativeConflict => (totals.conflict, totals.magnitude),
            Self::ConflictPerRound => (totals.conflict, rounds as f64),
            Self::PairsPerRound => (totals.count as f64, rounds as f64),
            Self::SignDisagreement => (totals.flips as f64, totals.comparable as f64),
        }
    }
}

pub(super) struct Estimate {
    pub mean: f64,
    pub error: f64,
}

// Compute a ratio of totals and its linearized contribution per seed.
// The denominator can change between the two training trajectories.
pub(super) struct Ratio {
    mean: f64,
    contributions: Vec<f64>,
}

impl Ratio {
    pub fn new(terms: impl Iterator<Item = (f64, f64)>) -> Option<Self> {
        let terms: Vec<_> = terms.collect();
        let denominator: f64 = terms.iter().map(|term| term.1).sum();
        if denominator == 0.0 {
            return None;
        }
        let mean = terms.iter().map(|term| term.0).sum::<f64>() / denominator;
        let contributions = terms
            .into_iter()
            .map(|(value, weight)| (value - mean * weight) / denominator)
            .collect();
        Some(Self {
            mean,
            contributions,
        })
    }

    pub fn estimate(&self, subtract: Option<&Self>) -> Estimate {
        let count = self.contributions.len() as f64;
        let mean = self.mean - subtract.map_or(0.0, |other| other.mean);
        let squares = self
            .contributions
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                (value - subtract.map_or(0.0, |other| other.contributions[index])).powi(2)
            })
            .sum::<f64>();
        Estimate {
            mean,
            error: (count / (count - 1.0) * squares).sqrt(),
        }
    }
}

// Pearson correlation over paired seed-level differences. Recenter before
// accumulating squares and use a leave-one-seed-out jackknife for the error.
pub(super) fn correlation(points: &[(f64, f64)]) -> Option<Estimate> {
    let count = points.len() as f64;
    if count < 4.0 {
        return None;
    }
    let first_mean = points.iter().map(|point| point.0).sum::<f64>() / count;
    let second_mean = points.iter().map(|point| point.1).sum::<f64>() / count;
    let centered: Vec<_> = points
        .iter()
        .map(|(first, second)| (first - first_mean, second - second_mean))
        .collect();
    let first_squared = centered.iter().map(|point| point.0.powi(2)).sum::<f64>();
    let second_squared = centered.iter().map(|point| point.1.powi(2)).sum::<f64>();
    let product = centered.iter().map(|point| point.0 * point.1).sum::<f64>();
    if first_squared <= 0.0 || second_squared <= 0.0 {
        return None;
    }
    let mean = product / (first_squared * second_squared).sqrt();
    let scale = count / (count - 1.0);
    let mut omitted = Vec::new();
    for (first, second) in centered {
        let left = first_squared - scale * first.powi(2);
        let right = second_squared - scale * second.powi(2);
        if left <= 0.0 || right <= 0.0 {
            return None;
        }
        omitted.push((product - scale * first * second) / (left * right).sqrt());
    }
    let average = omitted.iter().sum::<f64>() / count;
    let error = (omitted
        .iter()
        .map(|value| (value - average).powi(2))
        .sum::<f64>()
        / scale)
        .sqrt();
    Some(Estimate { mean, error })
}
