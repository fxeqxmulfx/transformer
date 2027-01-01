//! Paired Fast trajectories. Check every state through the first full solution,
//! then continue training to measure whether the solution survives.
use crate::Outcome;
use crate::data::{BATCH, P, Row, Task};
use crate::discovery::coherent_fraction;
use crate::model::{Q, Scratch, VersionTwo, gap};
use crate::train::{Cfg, Run};
use std::fs;
use std::path::Path;

struct Evaluation {
    version_two: Option<VersionTwo>,
    scratch: Scratch,
}

impl Evaluation {
    fn step(&mut self, run: &mut Run) -> f64 {
        match &mut self.version_two {
            None => run.step(),
            Some(version) => run.step_with_gradient(
                |model, weights, rows, scratch, gradient| version.gradient(model, weights, rows, scratch, gradient),
                None,
            ),
        }
    }

    fn scores(&mut self, run: &Run, rows: &[Row]) -> &[f64] {
        match &mut self.version_two {
            None => run.model.forward(&run.w, rows, &mut self.scratch),
            Some(version) => version.forward(&run.model, rows, &mut self.scratch),
        }
        &self.scratch.z[..rows.len() * Q]
    }

    // One counterexample rules out a perfect state. The first 64 examples
    // usually suffice early in training. Check all survivors in the report.
    fn possible_hit(&mut self, run: &Run) -> bool {
        let rows = &run.heldout[..64];
        rows.iter()
            .zip(self.scores(run, rows).as_chunks::<Q>().0)
            .all(|(row, scores)| gap(&scores[..P], row[2] as usize) > 0.0)
    }
}

fn evaluate(rows: &[Row], scores: &[f64]) -> (usize, f64) {
    let mut correct = 0;
    let mut minimum = f64::INFINITY;
    for (row, logits) in rows.iter().zip(scores.as_chunks::<P>().0) {
        let margin = gap(logits, row[2] as usize);
        correct += usize::from(margin > 0.0);
        minimum = minimum.min(margin);
    }
    (correct, minimum)
}

fn trajectory(configuration: &Cfg, directory: &Path, task: Task, normalized: bool) -> Outcome {
    let mut run = Run::for_task(configuration, task, normalized);
    let name = if normalized { "v2" } else { "v1" };
    let mut evaluation =
        Evaluation { version_two: normalized.then(|| VersionTwo::new(&run.model)), scratch: run.model.scratch() };
    let rows = [run.train.as_slice(), run.heldout.as_slice()].concat();
    let mut padded = rows.clone();
    padded.resize(rows.len().next_multiple_of(4), rows[0]);
    let mut scores = Vec::with_capacity(rows.len() * P);
    let mut first_held = None;
    let mut first_full = None;
    for update in 0..=configuration.budget {
        if update > 0 && !evaluation.step(&mut run).is_finite() {
            return Err(format!("{name} nonfinite training loss on update {update}").into());
        }
        let scheduled = matches!(update, 285 | 300 | 465..=467)
            || (update <= 1000 && update % 50 == 0)
            || update % 250 == 0
            || update == configuration.budget;
        if !scheduled && first_full.is_some() {
            continue;
        }
        if let Some(version) = &mut evaluation.version_two {
            version.prepare(&run.w, run.model.d);
        }
        if !scheduled && !evaluation.possible_hit(&run) {
            continue;
        }
        scores.clear();
        for batch in padded.chunks(BATCH) {
            for logits in evaluation.scores(&run, batch).as_chunks::<Q>().0 {
                scores.extend_from_slice(&logits[..P]);
            }
        }
        scores.truncate(rows.len() * P);
        if !scores.iter().all(|value| value.is_finite()) {
            return Err(format!("{name} nonfinite scores after update {update}").into());
        }
        let (train_scores, held_scores) = scores.split_at(run.train.len() * P);
        let (training, training_margin) = evaluate(&run.train, train_scores);
        let (held, held_margin) = evaluate(&run.heldout, held_scores);
        let held_hit = held == run.heldout.len() && first_held.is_none();
        let full_hit = held == run.heldout.len() && training == run.train.len() && first_full.is_none();
        if held_hit {
            first_held = Some(update);
        }
        if full_hit {
            first_full = Some(update);
        }
        if scheduled || held_hit || full_hit {
            let fraction = coherent_fraction(task, &rows, &scores);
            println!(
                "{name},{},{update},{training},{held},{training_margin:.9},{held_margin:.9},{fraction:.12}",
                configuration.seed
            );
        }
        if held_hit || full_hit || update == 467 || update == configuration.budget {
            let bytes: Vec<_> = run.w.iter().flat_map(|weight| weight.to_le_bytes()).collect();
            let prefix = if task == Task::Addition { "addition-" } else { "" };
            fs::write(directory.join(format!("{prefix}{name}-{}-{update}.bin", configuration.seed)), bytes)?;
        }
    }
    eprintln!("{name} seed {} first held {first_held:?}, first full {first_full:?}", configuration.seed);
    Ok(())
}

pub fn run(seed: u32, directory: &str, task: &str) -> Outcome {
    let task = match task {
        "division" => Task::Division,
        "addition" => Task::Addition,
        _ => return Err("choose task=addition or task=division".into()),
    };
    let configuration = Cfg::fast(4, seed);
    let directory = Path::new(directory);
    fs::create_dir_all(directory)?;
    println!("version,seed,update,training_correct,held_correct,training_margin,held_margin,coherent_fraction");
    trajectory(&configuration, directory, task, false)?;
    trajectory(&configuration, directory, task, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addition_split_contains_each_ordered_pair_once() {
        let (training, held) = Task::Addition.split(421);
        assert_eq!((training.len(), held.len()), (4704, 4705));
        assert_eq!(training.len() % BATCH, 96);
        let mut visited = [[false; P]; P];
        for [left, right, answer] in training.into_iter().chain(held) {
            assert_eq!(answer, (left + right) % 97);
            let slot = &mut visited[left as usize][right as usize];
            assert!(!*slot);
            *slot = true;
        }
        assert!(visited.into_iter().flatten().all(|present| present));
    }

    #[test]
    fn alignment_recovers_perfect_scores_in_each_group() {
        for task in [Task::Addition, Task::Division] {
            let (mut rows, held) = task.split(421);
            rows.extend(held);
            let mut scores = vec![0.0; rows.len() * P];
            for (row, logits) in rows.iter().zip(scores.as_chunks_mut::<P>().0) {
                logits[row[2] as usize] = 1.0;
            }
            assert!((coherent_fraction(task, &rows, &scores) - 1.0).abs() < 1e-9);
        }
    }
}
