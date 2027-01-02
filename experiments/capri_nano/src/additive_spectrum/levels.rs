//! Measure the fixed and score-dependent thresholds in binary64.
//! The unlabelled forward pass supplies the baseline and the lead.
use super::{P, scores};
use crate::Outcome;
use crate::data::Row;
use crate::model::{Model, Q};
use std::path::Path;

pub(super) const HEADER: &str = concat!(
    "seed,epoch,split,rows,failures,mean_loss,baseline_mean,minimum_lead,total_excess,cutoff_mean,",
    "fixed_pass,adaptive_pass,worst_margin,largest_row_loss,largest_binary_loss"
);

struct Forecast {
    scores: [f64; P],
    winner: usize,
    next_score: f64,
    baseline: f64,
}

impl Forecast {
    fn new(logits: &[f64; Q]) -> Outcome<Self> {
        let scores = std::array::from_fn(|index| logits[index]);
        if scores.iter().any(|score| !score.is_finite()) {
            return Err("nonfinite logit".into());
        }
        let mut winner = 0;
        let mut next_score = f64::NEG_INFINITY;
        for index in 1..P {
            if scores[index] > scores[winner] {
                next_score = scores[winner];
                winner = index;
            } else {
                next_score = next_score.max(scores[index]);
            }
        }
        let (_, mass) = Model::probabilities(logits, &mut [0.0; Q]);
        let baseline = mass.ln();
        if !(baseline.is_finite() && baseline >= 0.0) {
            return Err("invalid probability mass".into());
        }
        Ok(Self { scores, winner, next_score, baseline })
    }
}

struct Levels {
    count: usize,
    failures: usize,
    baseline: f64,
    lead: f64,
    excess: f64,
    worst_margin: f64,
    maximum_loss: f64,
}

impl Levels {
    fn evaluate(rows: &[Row], predictions: &[Forecast]) -> Outcome<Self> {
        let mut result = Self {
            count: rows.len(),
            failures: 0,
            baseline: 0.0,
            lead: f64::INFINITY,
            excess: 0.0,
            worst_margin: f64::INFINITY,
            maximum_loss: 0.0,
        };
        for &[left, right, answer] in rows {
            let forecast = &predictions[left as usize * P + right as usize];
            let best = forecast.scores[forecast.winner];
            let lead = best - forecast.next_score;
            let excess = best - forecast.scores[answer as usize];
            let margin = if forecast.winner == answer as usize { lead } else { -excess };
            result.baseline += forecast.baseline;
            result.lead = result.lead.min(lead);
            result.excess += excess;
            result.maximum_loss = result.maximum_loss.max(forecast.baseline + excess);
            result.worst_margin = result.worst_margin.min(margin);
            result.failures += usize::from(margin <= 0.0);
        }
        if rows.is_empty()
            || result.baseline + result.lead < std::f64::consts::LN_2 - 1e-10
            || (result.excess < result.lead) != (result.failures == 0)
        {
            return Err("the classification and loss threshold checks disagree".into());
        }
        Ok(result)
    }

    fn show(&self, seed: u32, epoch: usize, split: &str) {
        let count = self.count as f64;
        let total = self.baseline + self.excess;
        let maximum_binary_loss = (-self.worst_margin).exp().ln_1p();
        println!(
            "{seed},{epoch},{split},{},{},{},{},{},{},{},{},{},{},{},{maximum_binary_loss}",
            self.count,
            self.failures,
            total / count,
            self.baseline / count,
            self.lead,
            self.excess,
            (self.baseline + self.lead) / count,
            total < std::f64::consts::LN_2,
            self.excess < self.lead,
            self.worst_margin,
            self.maximum_loss
        );
    }
}

pub(super) fn report(directory: &Path, seed: u32, epoch: usize) -> Outcome {
    let run = scores::load_run(directory, seed, epoch)?;
    let predictions = scores::unlabeled(&run.model, &run.w, Forecast::new)?;
    Levels::evaluate(&run.train, &predictions)?.show(seed, epoch, "training");
    Levels::evaluate(&run.heldout, &predictions)?.show(seed, epoch, "held");
    Levels::evaluate(&[run.train, run.heldout].concat(), &predictions)?.show(seed, epoch, "full");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_the_answer_leaves_the_cutoff_unchanged() -> Outcome {
        let mut logits = [0.0; Q];
        logits[0] = 2.0;
        logits[1] = 1.0;
        let predictions = [Forecast::new(&logits)?];
        let solved = Levels::evaluate(&[[0, 0, 0]], &predictions)?;
        let mistaken = Levels::evaluate(&[[0, 0, 1]], &predictions)?;
        assert_eq!(solved.lead, mistaken.lead);
        assert_eq!(solved.baseline, mistaken.baseline);
        assert_eq!(mistaken.excess, mistaken.lead);
        assert!(solved.excess < solved.lead);
        assert!(solved.baseline > std::f64::consts::LN_2);
        Ok(())
    }

    #[test]
    fn a_tie_fails_even_when_the_first_maximizer_matches_the_label() -> Outcome {
        let predictions = [Forecast::new(&[0.0; Q])?];
        let tied = Levels::evaluate(&[[0, 0, 0]], &predictions)?;
        assert_eq!(tied.failures, 1);
        assert_eq!(tied.excess, 0.0);
        assert_eq!(tied.lead, 0.0);
        Ok(())
    }
}
