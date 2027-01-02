//! Compare first training-loss crossings at different fixed rates.
//! The gradients are evaluated at the pre-update state. No part of the
//! selection looks at the held-out predictions or at a Fourier mode.
use super::solutions::{Replay, audit_seed, gradients_match, settings};
use super::{Architecture, Evaluation, P, Run, Snapshots, Task, history, selected_seeds};
use crate::model::EPS;
use crate::{Outcome, list};
use std::fs;
use std::path::Path;

#[derive(Default)]
struct PathSummary {
    rises: usize,
    uphill: f64,
    largest_rise: f64,
    direction_energy: f64,
    largest_turn: f64,
    initial_loss: f64,
    previous_loss: f64,
}

impl PathSummary {
    fn observe(&mut self, epoch: usize, loss: f64) {
        if epoch == 0 {
            self.initial_loss = loss;
        } else if loss > self.previous_loss {
            let rise = loss - self.previous_loss;
            self.rises += 1;
            self.uphill += rise;
            self.largest_rise = self.largest_rise.max(rise);
        }
        self.previous_loss = loss;
    }

    fn step(&mut self, before: &[f64], after: &[f64], width: usize) {
        for (index, (start, finish)) in before.chunks_exact(width).zip(after.chunks_exact(width)).enumerate() {
            let offset = if index < P { width as f64 * EPS } else { EPS };
            let motion = movement(start, finish, offset);
            self.direction_energy += motion;
            self.largest_turn = self.largest_turn.max(motion.sqrt());
        }
    }
}

// Both embedding rows and projection columns use unit-ball coordinates.
// The table's extra factor sqrt(width) belongs to its readout.
fn movement(before: &[f64], after: &[f64], offset: f64) -> f64 {
    let radius = |group: &[f64]| (offset + group.iter().map(|value| value * value).sum::<f64>()).sqrt();
    let start = radius(before);
    let finish = radius(after);
    before.iter().zip(after).map(|(left, right)| (right / finish - left / start).powi(2)).sum()
}

fn crossings(history: &str, length: usize, levels: &[f64]) -> Outcome<Vec<(usize, f64)>> {
    let mut records = history.lines();
    if records.next() != Some(history::GRADIENT_HEADER) {
        return Err("missing gradient header".into());
    }
    let mut pending = levels.iter().copied().peekable();
    let mut result = Vec::new();
    let mut count = 0;
    for (epoch, record) in records.enumerate() {
        let mut fields = record.split(',');
        let saved = fields.next().ok_or("missing epoch")?.parse::<usize>()?;
        let loss = fields.next().ok_or("missing loss")?.parse::<f64>()?;
        if saved != epoch || !loss.is_finite() || loss < 0.0 {
            return Err(format!("invalid loss at epoch {epoch}").into());
        }
        while let Some(level) = pending.next_if(|&level| loss < level) {
            result.push((epoch, level));
        }
        count += 1;
    }
    if count != length || pending.peek().is_some() {
        return Err("gradient history is incomplete or a requested level was never crossed before an update".into());
    }
    Ok(result)
}

fn replay(folder: &Path, seed: u32, rate: f64, levels: &[f64]) -> Outcome {
    let audit = audit_seed(folder, seed, rate, Replay::Disabled, &[], false)?;
    if !audit.checked_training {
        return Err("expected a completed KL0 check".into());
    }
    let history = fs::read_to_string(folder.join(format!("v2-{seed}-gradients.csv")))?;
    let matches = crossings(&history, audit.epoch, levels)?;
    let requested: Vec<_> = matches.iter().map(|&(epoch, _)| epoch).collect();
    let last = *requested.last().ok_or("no requested crossings")?;
    let mut snapshots = Snapshots::new(&requested, last, true)?;
    let mut run = Run::for_task(&settings(seed, rate), Task::Addition, Architecture::Tied);
    let mut evaluation = Evaluation::replay(&run);
    let mut records = history.lines().skip(1);
    let mut before = run.w.clone();
    let mut path = PathSummary::default();
    let mut reports = Vec::new();
    let mut pending = matches.into_iter().peekable();
    for epoch in 0..=last {
        snapshots.capture(epoch, &run.w)?;
        before.copy_from_slice(&run.w);
        let sizes = history::group_sizes(&before, run.model.d);
        let loss = evaluation.step(&mut run)?;
        gradients_match(records.next(), epoch, loss, &run.g, sizes)?;
        path.observe(epoch, loss);
        while let Some((_, level)) = pending.next_if(|&(time, _)| time == epoch) {
            let (minimum, maximum) = sizes;
            reports.push(format!(
                "{seed},{rate},{level},{epoch},{loss},{},{},{},{},{},{minimum},{maximum},{}",
                path.rises, path.uphill, path.largest_rise, path.direction_energy, path.largest_turn, path.initial_loss
            ));
        }
        path.step(&before, &run.w, run.model.d);
    }
    snapshots.publish(folder, seed)?;
    for line in reports {
        println!("{line}");
    }
    Ok(())
}

pub fn match_loss(arguments: &[String]) -> Outcome {
    let directories = list::<String>(arguments, "directory", "runs/addition-unit-rate-first-solution-100000");
    let directory = Path::new(&directories[0]);
    let rate = list::<f64>(arguments, "learning_rate", "1")[0];
    let levels = list::<f64>(arguments, "levels", "4,3,2,1,0.5,0.2");
    if !(rate.is_finite() && rate > 0.0 && levels.iter().all(|level| level.is_finite() && *level > 0.0))
        || levels.windows(2).any(|pair| pair[1] >= pair[0])
    {
        return Err("expected a positive rate and strictly decreasing positive levels".into());
    }
    println!(concat!(
        "seed,learning_rate,level,epoch,loss,rises,uphill,largest_rise,direction_energy,largest_turn,",
        "smallest_group_norm,largest_group_norm,initial_loss"
    ));
    for seed in selected_seeds(arguments, directory)? {
        replay(&directory.join(format!("seed-{seed}")), seed, rate, &levels)
            .map_err(|error| format!("seed {seed}: {error}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn use_the_first_strict_crossing_even_with_reversals_and_skipped_levels() -> Outcome {
        let history = format!("{}\n0,3\n1,2\n2,2.5\n3,0.8\n4,1.4\n5,0.4\n", history::GRADIENT_HEADER);
        assert_eq!(crossings(&history, 6, &[3.0, 2.0, 1.0])?, [(1, 3.0), (3, 2.0), (3, 1.0)]);
        assert!(crossings(&history, 6, &[0.4]).is_err());
        assert!(crossings(&history, 5, &[2.0]).is_err());
        Ok(())
    }

    #[test]
    fn uphill_variation_and_group_displacements_are_separate() {
        let mut path = PathSummary::default();
        for (epoch, loss) in [3.0, 4.0, 3.5, 3.5, 3.75].into_iter().enumerate() {
            path.observe(epoch, loss);
        }
        assert_eq!((path.rises, path.uphill, path.largest_rise), (2, 1.25, 1.0));
        assert_eq!(movement(&[3.0, 0.0], &[3.0, 0.0], 7.0), 0.0);
        assert_eq!(movement(&[3.0, 0.0], &[0.0, 3.0], 7.0), 1.125);
    }
}
