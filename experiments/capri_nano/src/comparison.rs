//! Check every state through the first full solution. Optionally continue
//! training to measure whether the solution survives.
use crate::data::{BATCH, P, Row, Task};
use crate::discovery::coherent_fraction;
use crate::model::{Model, Q, Scratch, VersionTwo, gap};
use crate::train::{Architecture, Cfg, Optimizer, Run};
use crate::{Outcome, list};
use std::fs;
use std::path::Path;

mod formation;
mod history;
mod matching;
mod rates;
mod snapshots;
mod solution_set;
mod solutions;
mod zero_mismatch;
pub use formation::basis_growth;
use history::{History, first_failure};
pub use matching::match_loss;
pub use rates::verify_rates;
use snapshots::Snapshots;
pub(crate) use snapshots::{checkpoint_epoch, read_weights};
pub use solution_set::solution_set;
pub use solutions::verify_solutions;
pub(crate) use solutions::{selected_seeds, witness};
use zero_mismatch::Verification;
pub use zero_mismatch::audit;

#[derive(Clone, Copy, Default)]
struct Tracking {
    stop_at_solution: bool,
    history: bool,
    zero_mismatch: bool,
}

struct Evaluation {
    version_two: Option<VersionTwo>,
    partial_gradient: Option<Vec<f64>>,
    verification: Option<Verification>,
    scratch: Scratch,
}

impl Evaluation {
    fn replay(run: &Run) -> Self {
        Self {
            version_two: Some(VersionTwo::new(&run.model, run.w.len())),
            partial_gradient: Some(vec![0.0; run.w.len()]),
            verification: None,
            scratch: run.model.scratch(),
        }
    }

    fn step(&mut self, run: &mut Run) -> Result<f64, String> {
        let version = &mut self.version_two;
        let verification = &mut self.verification;
        if let Some(check) = verification {
            check.prepare(&run.w, run.model.d);
        }
        let gradient = |model: &Model, weights: &[f64], rows: &[Row], scratch: &mut Scratch, output: &mut [f64]| {
            let loss = match version {
                None => model.gradient(weights, rows, scratch, output),
                Some(normalized) => normalized.gradient(model, weights, rows, scratch, output),
            };
            if let Some(check) = verification {
                check.verify(model, rows, scratch)?;
            }
            Ok(loss)
        };
        match &mut self.partial_gradient {
            Some(partial) => run.step_full_batch(partial, gradient),
            None => run.try_step_with_gradient(gradient, None),
        }
    }

    fn scores(&mut self, run: &Run, rows: &[Row]) -> &[f64] {
        match &mut self.version_two {
            None => run.model.forward(&run.w, rows, &mut self.scratch),
            Some(version) => version.forward(&run.model, rows, &mut self.scratch),
        }
        &self.scratch.z[..rows.len() * Q]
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

fn trajectory(
    configuration: &Cfg,
    directory: &Path,
    task: Task,
    architecture: Architecture,
    full_batch: bool,
    tracking: Tracking,
) -> Outcome {
    let mut run = Run::for_task(configuration, task, architecture);
    let name = match architecture {
        Architecture::Original => "v1",
        Architecture::Tied => "v2",
        Architecture::Separate => "v2-separate",
    };
    let mut evaluation = Evaluation {
        version_two: (architecture != Architecture::Original).then(|| VersionTwo::new(&run.model, run.w.len())),
        partial_gradient: full_batch.then(|| vec![0.0; run.w.len()]),
        verification: tracking.zero_mismatch.then(|| Verification::new(&run)),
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
    let mut peak_gradient = 0.0;
    let mut peak_update = 0;
    let mut history = tracking.history.then(|| History::new(directory, name, configuration.seed)).transpose()?;
    for update in 0..=configuration.budget {
        if update > 0 {
            let sizes = history.as_ref().map(|_| history::group_sizes(&run.w, configuration.d));
            let loss = evaluation.step(&mut run).map_err(|error| format!("update {update}: {error}"))?;
            if !loss.is_finite() {
                return Err(format!("{name} nonfinite training loss on update {update}").into());
            }
            // The optimizer leaves the gradient of the mean loss in run.g.
            for value in &run.g {
                if !value.is_finite() {
                    return Err(format!("{name} nonfinite gradient on update {update}").into());
                }
                if value.abs() > peak_gradient {
                    peak_gradient = value.abs();
                    peak_update = update;
                }
            }
            if let (Some(writer), Some(sizes)) = (&mut history, sizes) {
                writer.gradient(update - 1, loss, &run.g, sizes)?;
            }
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
        if !scheduled && let Some((row, logits)) = first_failure::<Q>(&probe, evaluation.scores(&run, &probe)) {
            if let Some(writer) = &mut history {
                writer.failure(update, row, logits)?;
            }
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
            if let Some(writer) = &mut history {
                let (row, logits) = first_failure::<P>(&rows[start..], &scores[start * P..])
                    .ok_or("missing failed row before the first solution")?;
                writer.failure(update, row, logits)?;
            }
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
            let batch = if full_batch { "full-" } else { "" };
            let optimizer = match configuration.optimizer {
                Optimizer::AdamWithWeightDecay => "",
                Optimizer::Amsgrad => "amsgrad-",
                Optimizer::StochasticGradientDescent => "sgd-",
            };
            fs::write(
                directory.join(format!("{prefix}{name}-{optimizer}{batch}{shape}{}-{update}.bin", configuration.seed)),
                bytes,
            )?;
        }
        if tracking.stop_at_solution && full_hit {
            break;
        }
    }
    if let Some(writer) = history {
        writer.finish()?;
    }
    if let Some(check) = evaluation.verification {
        eprintln!("KL0 passed on {} training rows before {} updates", check.checked_rows, run.t);
    }
    eprintln!("{name} seed {} first held {first_held:?}, first full {first_full:?}", configuration.seed);
    eprintln!("{name} peak gradient infinity norm {peak_gradient:.12} on update {peak_update}");
    Ok(())
}

fn configuration(arguments: &[String]) -> Result<Cfg, String> {
    if arguments.iter().any(|argument| argument.starts_with("residual=") && argument != "residual=true") {
        return Err("Nano v2 always uses residual connections. See commit 4646c2f1f for the archived ablation.".into());
    }
    let seed = list(arguments, "seed", "421")[0];
    let depth = list(arguments, "depth", "4")[0];
    let mut settings = Cfg::fast(depth, seed);
    settings.budget = list(arguments, "budget", &settings.budget.to_string())[0];
    if settings.budget == 0 {
        return Err("budget must be positive".into());
    }
    settings.optimizer = match list::<String>(arguments, "optimizer", "adamw")[0].as_str() {
        "adamw" => Optimizer::AdamWithWeightDecay,
        "amsgrad" => Optimizer::Amsgrad,
        "sgd" => Optimizer::StochasticGradientDescent,
        _ => return Err("choose optimizer=adamw, optimizer=amsgrad or optimizer=sgd".into()),
    };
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

fn task_and_classifier(arguments: &[String], default_task: &str) -> Result<(Task, Architecture), String> {
    let task = match list::<String>(arguments, "task", default_task)[0].as_str() {
        "division" => Task::Division,
        "addition" => Task::Addition,
        _ => return Err("choose task=addition or task=division".into()),
    };
    let classifier = match list::<String>(arguments, "classifier", "tied")[0].as_str() {
        "tied" => Architecture::Tied,
        "separate" => Architecture::Separate,
        _ => return Err("choose classifier=tied or classifier=separate".into()),
    };
    Ok((task, classifier))
}

pub fn run(arguments: &[String]) -> Outcome {
    let configuration = configuration(arguments)?;
    let full_batch = match list::<String>(arguments, "batch", "minibatch")[0].as_str() {
        "minibatch" => false,
        "full" => true,
        _ => return Err("choose batch=minibatch or batch=full".into()),
    };
    let stop_at_solution = match list::<String>(arguments, "stop", "budget")[0].as_str() {
        "budget" => false,
        "solution" => true,
        _ => return Err("choose stop=budget or stop=solution".into()),
    };
    let history = list::<bool>(arguments, "history", "false")[0];
    let zero_mismatch = arguments.iter().any(|argument| argument == "--kl0") || list(arguments, "kl0", "false")[0];
    let tracking = Tracking { stop_at_solution, history, zero_mismatch };
    let (task, classifier) = task_and_classifier(arguments, "division")?;
    let default_version = if zero_mismatch { "v2" } else { "both" };
    let versions: &[Architecture] = match list::<String>(arguments, "version", default_version)[0].as_str() {
        "v2" => &[classifier],
        "both" if zero_mismatch => return Err("KL0 checks Nano v2, choose version=v2".into()),
        "both" => &[Architecture::Original, classifier],
        _ => return Err("choose version=v2 or version=both".into()),
    };
    let directories = list::<String>(arguments, "directory", "runs/comparison");
    let directory = Path::new(&directories[0]);
    let optimizer = match configuration.optimizer {
        Optimizer::AdamWithWeightDecay => "amsgrad=false",
        Optimizer::Amsgrad => "amsgrad=true",
        Optimizer::StochasticGradientDescent => "optimizer=sgd",
    };
    eprintln!("{configuration} {optimizer} full_batch={full_batch} stop_at_solution={stop_at_solution} residual=true");
    fs::create_dir_all(directory)?;
    println!("version,seed,update,training_correct,held_correct,training_margin,held_margin,coherent_fraction");
    for &architecture in versions {
        trajectory(&configuration, directory, task, architecture, full_batch, tracking)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_capped_run_records_the_initial_state_and_the_unsolved_endpoint() -> Outcome {
        let arguments = ["schedule=constant", "optimizer=sgd", "weight_decay=0", "budget=2"].map(String::from);
        let settings = configuration(&arguments)?;
        assert_eq!(settings.budget, 2);
        assert!(configuration(&[String::from("budget=0")]).is_err());
        let directory = std::env::temp_dir().join(format!("capri-nano-history-{}", std::process::id()));
        fs::create_dir(&directory)?;
        let mut tracking = Tracking { stop_at_solution: true, history: true, zero_mismatch: true };
        trajectory(&settings, &directory, Task::Addition, Architecture::Tied, true, tracking)?;
        let epochs = |suffix| -> std::io::Result<Vec<usize>> {
            let contents = fs::read_to_string(directory.join(format!("v2-421-{suffix}.csv")))?;
            Ok(contents.lines().skip(1).map(|line| line.split(',').next().unwrap().parse().unwrap()).collect())
        };
        assert_eq!(epochs("failures")?, [0, 1, 2]);
        assert_eq!(epochs("gradients")?, [0, 1]);
        let path = directory.join("addition-v2-sgd-full-421-2.bin");
        let recorded = fs::read(&path)?;
        let mut replay = Run::for_task(&settings, Task::Addition, Architecture::Tied);
        let mut snapshots = Snapshots::new(&[1, 2], 2, true)?;
        snapshots.winners = Some(crate::additive_spectrum::WinnerHistory::default());
        assert_eq!(
            solutions::verify_prefix(
                &mut replay,
                &directory,
                421,
                2,
                None,
                solutions::Replay::Enclosed,
                &mut snapshots
            )?,
            3
        );
        snapshots.publish(&directory, 421)?;
        let winners = fs::read_to_string(directory.join("winner-history-421.csv"))?;
        assert_eq!(winners.lines().count(), 4);
        assert!(winners.lines().next_back().unwrap().starts_with("2,2,"));
        assert!(!directory.join("replay-421-2.bin").exists());
        let mut first_step = Run::for_task(&settings, Task::Addition, Architecture::Tied);
        let mut version = VersionTwo::new(&first_step.model, first_step.w.len());
        let mut partial = vec![0.0; first_step.g.len()];
        first_step.step_full_batch(&mut partial, |model, weights, rows, scratch, output| {
            Ok(version.gradient(model, weights, rows, scratch, output))
        })?;
        assert_eq!(
            read_weights(&directory, 421, 1)?,
            first_step.w.iter().flat_map(|weight| weight.to_le_bytes()).collect::<Vec<_>>()
        );
        assert_eq!(replay.t, 2);
        assert_eq!(replay.w.iter().flat_map(|weight| weight.to_le_bytes()).collect::<Vec<_>>(), recorded);
        let gradients = directory.join("v2-421-gradients.csv");
        let original = fs::read_to_string(&gradients)?;
        fs::write(&gradients, original.replacen("\n0,", "\n9,", 1))?;
        let mut replay = Run::for_task(&settings, Task::Addition, Architecture::Tied);
        assert!(
            solutions::verify_prefix(
                &mut replay,
                &directory,
                421,
                2,
                None,
                solutions::Replay::Scalar,
                &mut Snapshots::default()
            )
            .is_err()
        );
        fs::write(&gradients, original)?;
        tracking.history = false;
        tracking.zero_mismatch = false;
        trajectory(&settings, &directory, Task::Addition, Architecture::Tied, true, tracking)?;
        assert_eq!(fs::read(&path)?, recorded);
        fs::remove_dir_all(directory)?;
        Ok(())
    }

    #[test]
    fn residual_connections_cannot_be_disabled() {
        assert!(configuration(&[String::from("residual=true")]).is_ok());
        assert!(configuration(&[String::from("residual=false")]).is_err());
    }

    #[test]
    fn full_batch_averages_every_training_row_before_adamw_and_gradient_descent() {
        let settings = configuration(&[String::from("schedule=constant")]).unwrap();
        let mut run = Run::for_task(&settings, Task::Addition, Architecture::Tied);
        let initial = run.w.clone();
        let mut evaluation = Evaluation {
            version_two: Some(VersionTwo::new(&run.model, initial.len())),
            partial_gradient: Some(vec![0.0; initial.len()]),
            verification: None,
            scratch: run.model.scratch(),
        };
        let loss = evaluation.step(&mut run).unwrap();
        assert_eq!(run.t, 1);

        let arguments = ["optimizer=sgd", "weight_decay=0", "schedule=constant"].map(String::from);
        let mut descent = Run::for_task(&configuration(&arguments).unwrap(), Task::Addition, Architecture::Tied);
        assert_eq!(descent.w, initial);
        assert_eq!(evaluation.step(&mut descent).unwrap(), loss);
        assert_eq!(descent.t, 1);
        assert!(descent.m.is_empty() && descent.v.is_empty());
        assert_eq!(descent.g, run.g);

        // Equal-sized groups of four give a separate check of the 512 + ... + 96 reduction.
        let mut reference = VersionTwo::new(&run.model, initial.len());
        let mut scratch = run.model.scratch();
        let mut partial = vec![0.0; initial.len()];
        let mut gradient = vec![0.0; initial.len()];
        let mut total_loss = 0.0;
        for rows in run.train.chunks(4) {
            total_loss += reference.gradient(&run.model, &initial, rows, &mut scratch, &mut partial);
            for (total, contribution) in gradient.iter_mut().zip(&partial) {
                *total += contribution;
            }
        }
        assert!((loss - total_loss / 4704.0).abs() < 1e-10);
        for (index, total) in gradient.iter().enumerate() {
            let mean = total / 4704.0;
            assert!((run.g[index] - mean).abs() < 1e-11);
            assert!((descent.w[index] - (initial[index] - 0.1 * mean)).abs() < 1e-11);
            assert!((run.m[index] - 0.1 * mean).abs() < 1e-11);
            assert!((run.v[index] - 0.02 * mean * mean).abs() < 1e-11);
            let expected = 0.99999 * initial[index] - 0.1 * mean / (mean.abs() + 1e-8);
            assert!((run.w[index] - expected).abs() < 1e-9);
        }

        // A second update would reveal any carry-over from the first gradient.
        let before = descent.w.clone();
        evaluation.step(&mut descent).unwrap();
        for ((weight, previous), change) in descent.w.iter().zip(before).zip(&descent.g) {
            assert_eq!(*weight, previous - 0.1 * change);
        }
    }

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
        assert_eq!(settings.budget, 20_000);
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
