//! Check every state through the first full solution,
//! then continue training to measure whether the solution survives.
use crate::data::{BATCH, P, Row, Task};
use crate::discovery::coherent_fraction;
use crate::model::{Q, Scratch, VersionTwo, gap};
use crate::train::{Architecture, Cfg, Run};
use crate::{Outcome, list};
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

    // One counterexample rules out a perfect state. Check all survivors in the report.
    fn possible_hit(&mut self, run: &Run, rows: &[Row]) -> bool {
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

fn trajectory(configuration: &Cfg, directory: &Path, task: Task, architecture: Architecture) -> Outcome {
    let mut run = Run::for_task(configuration, task, architecture);
    let name = match architecture {
        Architecture::Original => "v1",
        Architecture::Tied => "v2",
        Architecture::Separate => "v2-separate",
    };
    let mut evaluation = Evaluation {
        version_two: (architecture != Architecture::Original).then(|| VersionTwo::new(&run.model, run.w.len())),
        scratch: run.model.scratch(),
    };
    let rows = [run.train.as_slice(), run.heldout.as_slice()].concat();
    let mut padded = rows.clone();
    padded.resize(rows.len().next_multiple_of(4), rows[0]);
    let mut scores = Vec::with_capacity(padded.len() * P);
    let mut probe = run.heldout[..64].to_vec();
    let shape = if (configuration.d, configuration.depth) == (32, 4) {
        String::new()
    } else {
        format!("width-{}-depth-{}-", configuration.d, configuration.depth)
    };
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
        if !scheduled && !evaluation.possible_hit(&run, &probe) {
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
        // Recheck recent errors first. Only held-out errors can rule out a
        // first held-out hit. Once it occurs, any error excludes a full hit.
        if first_full.is_none() {
            let start = if first_held.is_some() { 0 } else { run.train.len() };
            let failures = rows[start..]
                .iter()
                .zip(scores[start * P..].as_chunks::<P>().0)
                .filter(|(row, logits)| gap(&logits[..], row[2] as usize) <= 0.0);
            for (slot, (row, _)) in probe.iter_mut().zip(failures) {
                *slot = *row;
            }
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
            fs::write(directory.join(format!("{prefix}{name}-{shape}{}-{update}.bin", configuration.seed)), bytes)?;
        }
    }
    eprintln!("{name} seed {} first held {first_held:?}, first full {first_full:?}", configuration.seed);
    Ok(())
}

fn configuration(arguments: &[String]) -> Result<Cfg, String> {
    let seed = list(arguments, "seed", "421")[0];
    let depth = list(arguments, "depth", "4")[0];
    let mut settings = Cfg::fast(depth, seed);
    settings.d = list(arguments, "width", "32")[0];
    if settings.d == 0 || !settings.d.is_multiple_of(4) || depth == 0 {
        return Err("width must be a positive multiple of four and depth must be positive".into());
    }
    settings.schedule = list::<String>(arguments, "schedule", "fast").remove(0);
    if !matches!(settings.schedule.as_str(), "fast" | "constant") {
        return Err("choose schedule=fast or schedule=constant".into());
    }
    settings.peak = list(arguments, "learning_rate", &settings.peak.to_string())[0];
    settings.wde = list(arguments, "weight_decay", &settings.wde.to_string())[0];
    settings.wdf = settings.wde;
    if !settings.peak.is_finite() || settings.peak <= 0.0 || !settings.wde.is_finite() || settings.wde < 0.0 {
        return Err("expected a positive learning_rate and nonnegative weight_decay".into());
    }
    Ok(settings)
}

pub fn run(arguments: &[String]) -> Outcome {
    let configuration = configuration(arguments)?;
    let task = match list::<String>(arguments, "task", "division")[0].as_str() {
        "division" => Task::Division,
        "addition" => Task::Addition,
        _ => return Err("choose task=addition or task=division".into()),
    };
    let classifier = match list::<String>(arguments, "classifier", "tied")[0].as_str() {
        "tied" => Architecture::Tied,
        "separate" => Architecture::Separate,
        _ => return Err("choose classifier=tied or classifier=separate".into()),
    };
    let versions: &[Architecture] = match list::<String>(arguments, "version", "both")[0].as_str() {
        "v2" => &[classifier],
        "both" => &[Architecture::Original, classifier],
        _ => return Err("choose version=v2 or version=both".into()),
    };
    let directories = list::<String>(arguments, "directory", "runs/comparison");
    let directory = Path::new(&directories[0]);
    eprintln!("{configuration}");
    fs::create_dir_all(directory)?;
    println!("version,seed,update,training_correct,held_correct,training_margin,held_margin,coherent_fraction");
    for &architecture in versions {
        trajectory(&configuration, directory, task, architecture)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_rate_and_decay_apply_from_the_first_update() {
        let arguments =
            ["width=256", "depth=1", "schedule=constant", "learning_rate=0.001", "weight_decay=0.01"].map(String::from);
        let settings = configuration(&arguments).unwrap();
        assert_eq!((settings.d, settings.depth), (256, 1));
        assert!((1..=settings.budget).all(|step| settings.rate(step) == 0.001));
        let mut run = Run::for_task(&settings, Task::Addition, Architecture::Separate);
        let original = run.w.clone();
        assert_eq!(original.len(), 115_200);
        run.step_with_gradient(|_, _, _, _, _| 0.0, None);
        for (weight, initial) in run.w.iter().zip(original) {
            assert_eq!(*weight, 0.99999 * initial);
        }
    }

    #[test]
    fn default_comparison_keeps_the_fast_schedule() {
        let settings = configuration(&[]).unwrap();
        assert_eq!((settings.d, settings.depth, settings.seed), (32, 4, 421));
        assert_eq!((settings.wde, settings.wdf), (1e-4, 1e-4));
        assert!((settings.rate(1) - 0.01).abs() < f64::EPSILON);
        assert_eq!((settings.rate(10), settings.rate(20_000)), (0.1, 0.1));
    }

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
