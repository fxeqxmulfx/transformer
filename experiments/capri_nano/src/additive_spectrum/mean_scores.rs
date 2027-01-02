//! Classify the mean score table of every overlapping window.
//! Compute temporal prefixes one input batch at a time. At a fixed
//! row, averaging the worst margin is a lower bound on the worst
//! margin after averaging because the rival can change.
use super::{P, Profile, WIDTH, scores};
use crate::data::{BATCH, Row};
use crate::model::{Q, VersionTwo};
use crate::train::Run;
use crate::{Outcome, list};
use std::path::Path;

#[derive(Clone, Copy)]
struct Prefix {
    scores: Profile,
    margin: f64,
}

impl Prefix {
    const ZERO: Self = Self { scores: [0.0; P], margin: 0.0 };

    fn add(&self, logits: &[f64; Q], answer: usize) -> Self {
        let mut worst = f64::INFINITY;
        let scores = std::array::from_fn(|offset| {
            let difference = logits[answer] - logits[(answer + offset) % P];
            if offset != 0 {
                worst = worst.min(difference);
            }
            self.scores[offset] + difference
        });
        Self { scores, margin: self.margin + worst }
    }

    fn compare(&self, after: &Self, length: usize) -> Outcome<(f64, f64)> {
        let mut minimum = f64::INFINITY;
        for (&before, &next) in self.scores[1..].iter().zip(&after.scores[1..]) {
            minimum = minimum.min(next - before);
        }
        let bound = (after.margin - self.margin) / length as f64;
        let margin = minimum / length as f64;
        if !(margin.is_finite() && bound.is_finite() && margin >= bound - 1e-8) {
            return Err("the mean margin does not bound the margin of the mean scores".into());
        }
        Ok((margin, bound))
    }
}

#[derive(Clone)]
struct ResultRow {
    margin: f64,
    bound: f64,
    training_failures: usize,
    held_failures: usize,
    bound_failures: usize,
    worst: Row,
}

impl ResultRow {
    const INITIAL: Self = Self {
        margin: f64::INFINITY,
        bound: f64::INFINITY,
        training_failures: 0,
        held_failures: 0,
        bound_failures: 0,
        worst: [0; 3],
    };

    fn record(&mut self, row: Row, training: bool, margin: f64, bound: f64) {
        if margin < self.margin {
            self.margin = margin;
            self.worst = row;
        }
        self.bound = self.bound.min(bound);
        self.training_failures += usize::from(training && margin <= 0.0);
        self.held_failures += usize::from(!training && margin <= 0.0);
        self.bound_failures += usize::from(bound <= 0.0);
    }
}

fn accumulate(run: &Run, parameters: &[Vec<f64>], lengths: &[usize]) -> Outcome<Vec<Vec<ResultRow>>> {
    let mut results: Vec<Vec<_>> =
        lengths.iter().map(|length| vec![ResultRow::INITIAL; parameters.len() + 1 - length]).collect();
    let mut rows: Vec<_> = run.train.iter().chain(&run.heldout).copied().collect();
    let total = rows.len();
    rows.resize(total.next_multiple_of(4), rows[0]);
    let mut scratch = run.model.scratch();
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut prefixes = vec![Prefix::ZERO; BATCH * (parameters.len() + 1)];
    for (batch, inputs) in rows.chunks(BATCH).enumerate() {
        let offset = batch * BATCH;
        let count = (total - offset).min(inputs.len());
        for (index, weights) in parameters.iter().enumerate() {
            version.prepare(weights, WIDTH);
            version.forward(&run.model, inputs, &mut scratch);
            let logits = scratch.z.as_chunks::<Q>().0;
            for position in 0..count {
                if !logits[position][..P].iter().all(|value| value.is_finite()) {
                    return Err("nonfinite score".into());
                }
                let location = index * BATCH + position;
                prefixes[location + BATCH] = prefixes[location].add(&logits[position], inputs[position][2] as usize);
            }
        }
        for (&length, windows) in lengths.iter().zip(&mut results) {
            for (start, result) in windows.iter_mut().enumerate() {
                for (position, &row) in inputs[..count].iter().enumerate() {
                    let location = start * BATCH + position;
                    let (margin, bound) = prefixes[location].compare(&prefixes[location + length * BATCH], length)?;
                    result.record(row, offset + position < run.train.len(), margin, bound);
                }
            }
        }
    }
    Ok(results)
}

pub(super) fn report(directory: &Path, seeds: &[u32], arguments: &[String]) -> Outcome {
    let start = list::<String>(arguments, "start", "first");
    let through = list::<String>(arguments, "through", "terminal");
    let lengths = list::<usize>(arguments, "windows", "1,4,16,64,128,256,512");
    println!(
        "seed,start,finish,states,training_failures,held_failures,minimum_margin,minimum_bound,bound_failures,left,right"
    );
    for &seed in seeds {
        let folder = directory.join(format!("seed-{seed}"));
        let first = scores::epoch(&folder, seed, &start[0])?;
        let last = scores::epoch(&folder, seed, &through[0])?;
        if first > last
            || last - first >= 4096
            || lengths.is_empty()
            || lengths.iter().any(|length| !(1..=last - first + 1).contains(length))
        {
            return Err("choose up to 4096 consecutive saved states with window lengths in that range".into());
        }
        let run = scores::load_run(&folder, seed, first)?;
        let mut parameters = vec![run.w.clone()];
        for epoch in first + 1..=last {
            parameters.push(scores::load_run(&folder, seed, epoch)?.w);
        }
        for (windows, &length) in accumulate(&run, &parameters, &lengths)?.iter().zip(&lengths) {
            for (index, row) in windows.iter().enumerate() {
                let start = first + index;
                println!(
                    "{seed},{start},{},{length},{},{},{},{},{},{},{}",
                    start + length - 1,
                    row.training_failures,
                    row.held_failures,
                    row.margin,
                    row.bound,
                    row.bound_failures,
                    row.worst[0],
                    row.worst[1]
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternate_rivals_can_make_the_average_right_when_both_endpoints_fail() -> Outcome {
        let mut scores = [-6.0; Q];
        scores[96] = 0.0;
        scores[0] = 2.0;
        scores[P] = 100.0;
        let first = Prefix::ZERO.add(&scores, 96);
        scores.swap(0, 1);
        let second = first.add(&scores, 96);
        assert_eq!(Prefix::ZERO.compare(&first, 1)?, (-2.0, -2.0));
        assert_eq!(first.compare(&second, 1)?, (-2.0, -2.0));
        assert_eq!(Prefix::ZERO.compare(&second, 2)?, (2.0, -2.0));
        Ok(())
    }

    #[test]
    fn constant_scores_agree_on_the_entire_split_with_and_without_averaging() -> Outcome {
        let run = scores::load_run(Path::new("."), 421, 0)?;
        let parameters = [run.w.clone(), run.w.clone(), run.w.clone()];
        let results = accumulate(&run, &parameters, &[1, 2, 3])?;
        let observed = scores::read(Path::new("."), 421, 0)?;
        let margin = |row: &Profile| super::super::margin(row);
        let training = observed.rows[..observed.training].iter().filter(|row| margin(row) <= 0.0).count();
        let held = observed.rows[observed.training..].iter().filter(|row| margin(row) <= 0.0).count();
        let minimum = observed.rows.iter().map(margin).fold(f64::INFINITY, f64::min);
        assert_eq!(results.iter().map(Vec::len).collect::<Vec<_>>(), [3, 2, 1]);
        for result in results.iter().flatten() {
            assert_eq!(
                (result.training_failures, result.held_failures, result.bound_failures),
                (training, held, training + held)
            );
            assert!((result.margin - minimum).abs() < 1e-10 && (result.bound - minimum).abs() < 1e-10);
        }
        Ok(())
    }
}
