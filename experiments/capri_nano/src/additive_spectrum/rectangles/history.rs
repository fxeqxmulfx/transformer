//! Compress a complete replay into maximal intervals of constant
//! winners. Even a change from one wrong class to another ends an interval.
use super::{P, estimate, scores, winner};
use crate::Outcome;
use crate::data::Row;
use crate::model::gap;
use crate::train::Run;
use std::fmt::Write;
use std::fs;
use std::path::Path;

#[derive(Default)]
pub(crate) struct WinnerHistory {
    previous: Vec<usize>,
    intervals: Vec<Interval>,
}

struct Interval {
    start: usize,
    finish: usize,
    changed: usize,
    training: usize,
    held: usize,
    violations: usize,
    minimum_lead: f64,
    closest_epoch: usize,
    errors: String,
}

impl WinnerHistory {
    pub(crate) fn capture(&mut self, run: &Run, epoch: usize) -> Outcome {
        let mut lead = f64::INFINITY;
        let predictions = scores::unlabeled(&run.model, &run.w, |logits| {
            let class = winner(logits)?;
            lead = lead.min(gap(&logits[..P], class));
            Ok(class)
        })?;
        self.record(epoch, predictions, lead, &run.train, &run.heldout)
    }

    fn record(&mut self, epoch: usize, predictions: Vec<usize>, lead: f64, training: &[Row], held: &[Row]) -> Outcome {
        if !lead.is_finite() || lead <= 0.0 || epoch != self.intervals.last().map_or(0, |interval| interval.finish + 1)
        {
            return Err(format!("invalid winner history at epoch {epoch}").into());
        }
        if self.previous == predictions {
            let interval = self.intervals.last_mut().ok_or("missing initial predictions")?;
            interval.finish = epoch;
            if lead < interval.minimum_lead {
                interval.minimum_lead = lead;
                interval.closest_epoch = epoch;
            }
            return Ok(());
        }
        let certificate = estimate::<P>(&predictions, training)?;
        let changed = predictions.iter().zip(&self.previous).filter(|(current, previous)| current != previous).count();
        // The inference above sees only training labels. The remaining labels
        // enter the cross-check and error list below.
        let mut errors = Vec::new();
        let mut held_errors = 0;
        for (position, &[left, right, answer]) in training.iter().chain(held).enumerate() {
            let predicted = predictions[left as usize * P + right as usize];
            if predicted != answer as usize {
                if errors.len() < P {
                    errors.push(format!("{left}+{right}={predicted}"));
                }
                held_errors += usize::from(position >= training.len());
            }
        }
        let count = held_errors + certificate.training_errors;
        if certificate.accepted.map_or(count < P, |(_, inferred)| inferred != count)
            || (count == 0) != (certificate.training_errors == 0 && certificate.violations == 0)
        {
            return Err(format!("rectangle reconstruction failed at epoch {epoch}").into());
        }
        self.intervals.push(Interval {
            start: epoch,
            finish: epoch,
            changed,
            training: certificate.training_errors,
            held: held_errors,
            violations: certificate.violations,
            minimum_lead: lead,
            closest_epoch: epoch,
            errors: if count < P { errors.join(" ") } else { String::new() },
        });
        self.previous = predictions;
        Ok(())
    }

    pub(crate) fn validate(&self, terminal: usize, first: Option<usize>) -> Outcome {
        let hit = self.intervals.iter().find(|interval| interval.training + interval.held == 0);
        if self.intervals.last().map(|interval| interval.finish) != Some(terminal)
            || hit.map(|interval| interval.start) != first
        {
            return Err("all-pair replay disagrees with the recorded first hit or deadline".into());
        }
        Ok(())
    }

    pub(crate) fn publish(self, directory: &Path, seed: u32) -> Outcome {
        let mut table = String::from(
            "start,finish,changed,training_errors,held_errors,violations,minimum_lead,closest_epoch,sparse_errors\n",
        );
        for interval in self.intervals {
            writeln!(
                table,
                "{},{},{},{},{},{},{},{},{}",
                interval.start,
                interval.finish,
                interval.changed,
                interval.training,
                interval.held,
                interval.violations,
                interval.minimum_lead,
                interval.closest_epoch,
                interval.errors
            )?;
        }
        let path = directory.join(format!("winner-history-{seed}.csv"));
        if path.try_exists()? {
            if fs::read_to_string(path)? != table {
                return Err("winner history differs from the saved replay".into());
            }
        } else {
            std::io::Write::write_all(&mut fs::File::create_new(path)?, table.as_bytes())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Task;

    #[test]
    fn every_change_of_winner_splits_the_interval_even_when_accuracy_is_constant() -> Outcome {
        let (training, held) = Task::Addition.split(421);
        let correct: Vec<_> = (0..P * P).map(|index| (index / P + index % P) % P).collect();
        let [left, right, answer] = held[0];
        let position = left as usize * P + right as usize;
        let mut history = WinnerHistory::default();
        for (epoch, change) in [1, 1, 2, 0, 0, 2].into_iter().enumerate() {
            let mut predictions = correct.clone();
            predictions[position] = (answer as usize + change) % P;
            history.record(epoch, predictions, 1.0 / (1 + epoch) as f64, &training, &held)?;
        }
        assert!(history.validate(5, None).is_err());
        assert!(history.validate(4, Some(3)).is_err());
        history.validate(5, Some(3))?;
        assert_eq!(history.intervals.len(), 4);
        let first = &history.intervals[0];
        assert_eq!((first.start, first.finish, first.changed, first.closest_epoch), (0, 1, 0, 1));
        assert_eq!((first.minimum_lead, first.training, first.held, first.violations), (0.5, 0, 1, 9216));
        assert_eq!(history.intervals[1].changed, 1);
        assert_ne!(first.errors, history.intervals[1].errors);
        assert_eq!(history.intervals[2].violations, 0);
        assert_eq!(history.intervals[3].errors, history.intervals[1].errors);
        assert!(history.record(7, correct.clone(), 1.0, &training, &held).is_err());
        assert!(history.record(6, correct, 0.0, &training, &held).is_err());
        Ok(())
    }
}
