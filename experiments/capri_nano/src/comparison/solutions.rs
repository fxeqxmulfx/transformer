//! Audit a capped addition run. Optionally replay every recorded error
//! from the seed, evaluating that pair with the independent scalar model.
use super::*;
use crate::model::{EPS, scalar::reference};
use std::io::{BufRead, BufReader};

const DEADLINE: usize = 100_000;
const SCORE_TOLERANCE: f64 = 1e-8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Replay {
    Disabled,
    Scalar,
    Enclosed,
}

fn settings(seed: u32, learning_rate: f64) -> Cfg {
    let mut configuration = Cfg::fast(4, seed);
    configuration.budget = DEADLINE;
    configuration.schedule = String::from("constant");
    configuration.peak = learning_rate;
    configuration.optimizer = Optimizer::StochasticGradientDescent;
    configuration.wde = 0.0;
    configuration.wdf = 0.0;
    configuration
}

pub(crate) fn witness(line: &str, epoch: usize) -> Outcome<(Row, usize, f64, f64)> {
    let fields: Vec<_> = line.split(',').collect();
    let [index, left, right, answer, rival, score, competing] = fields[..] else {
        return Err(format!("malformed witness at epoch {epoch}").into());
    };
    let row: Row = [left.parse()?, right.parse()?, answer.parse()?];
    let [left, right, answer] = row;
    let rival = rival.parse::<usize>()?;
    let (score, competing) = (score.parse::<f64>()?, competing.parse::<f64>()?);
    if index.parse::<usize>()? != epoch
        || left >= P as u32
        || right >= P as u32
        || answer != (left + right) % P as u32
        || rival >= P
        || rival == answer as usize
        || !score.is_finite()
        || !competing.is_finite()
        || score > competing
    {
        return Err(format!("invalid witness at epoch {epoch}").into());
    }
    Ok((row, rival, score, competing))
}

fn gradients_match(recorded: Option<&str>, epoch: usize, loss: f64, gradient: &[f64], sizes: (f64, f64)) -> Outcome {
    let calculated = history::gradient_record(epoch, loss, gradient, sizes);
    if recorded != Some(calculated.as_str()) {
        return Err(format!("gradient history differs at epoch {epoch}").into());
    }
    Ok(())
}

pub(super) fn verify_prefix(
    run: &mut Run,
    directory: &Path,
    seed: u32,
    terminal: usize,
    first: Option<usize>,
    mode: Replay,
    snapshots: &mut Snapshots,
) -> Outcome<usize> {
    let replay = mode != Replay::Disabled;
    let mut smallest = None::<(i128, usize)>;
    let mut evaluation = replay.then(|| Evaluation {
        version_two: Some(VersionTwo::new(&run.model, run.w.len())),
        partial_gradient: Some(vec![0.0; run.w.len()]),
        verification: None,
        scratch: run.model.scratch(),
    });
    let mut failures = BufReader::new(fs::File::open(directory.join(format!("v2-{seed}-failures.csv")))?).lines();
    if failures.next().transpose()?.as_deref() != Some("epoch,left,right,answer,rival,answer_score,rival_score") {
        return Err("missing witness header".into());
    }
    let gradients =
        if replay { fs::read_to_string(directory.join(format!("v2-{seed}-gradients.csv")))? } else { String::new() };
    let mut gradients = gradients.lines();
    if replay && gradients.next() != Some(history::GRADIENT_HEADER) {
        return Err("missing gradient header".into());
    }
    let count = first.unwrap_or(terminal + 1);
    for epoch in 0..=terminal {
        snapshots.capture(epoch, &run.w)?;
        if let Some(winners) = &mut snapshots.winners {
            winners.capture(run, epoch)?;
        }
        if epoch < count {
            let line = failures.next().ok_or_else(|| format!("missing witness at epoch {epoch}"))??;
            let (row, rival, score, competing) = witness(&line, epoch)?;
            if replay {
                let logits = reference::<32>(&run.w, 4, row, EPS);
                let answer = logits[row[2] as usize];
                if !(answer <= logits[rival]
                    && (answer - score).abs() <= SCORE_TOLERANCE
                    && (logits[rival] - competing).abs() <= SCORE_TOLERANCE)
                {
                    return Err(format!("scalar disagreement on {row:?} at epoch {epoch}").into());
                }
                if mode == Replay::Enclosed {
                    let lower = crate::smoothness::witness_lower(&run.w, row, rival)?;
                    if smallest.is_none_or(|(previous, _)| lower < previous) {
                        smallest = Some((lower, epoch));
                    }
                }
            }
        }
        if first == Some(epoch) && epoch < terminal {
            load_checkpoint(run, directory, seed, epoch, replay)?;
            zero_mismatch::verify_table(run)?;
            for rows in [&run.train, &run.heldout] {
                if scalar_score(&run.w, rows)?.0 != rows.len() {
                    return Err("first-hit checkpoint contains a scalar error".into());
                }
            }
        }
        if epoch < terminal
            && let Some(evaluation) = &mut evaluation
        {
            let sizes = history::group_sizes(&run.w, run.model.d);
            let loss = evaluation.step(run)?;
            gradients_match(gradients.next(), epoch, loss, &run.g, sizes)?;
        }
    }
    if failures.next().is_some() {
        return Err("extra witness after the first hit or deadline".into());
    }
    if let Some(winners) = &snapshots.winners {
        winners.validate(terminal, first)?;
    }
    if gradients.next().is_some() {
        return Err("extra gradient after the final update".into());
    }
    if let Some((lower, epoch)) = smallest {
        if lower <= 0 {
            return Err(format!("unresolved witness box at epoch {epoch}, lower bound {lower}/2^96").into());
        }
        eprintln!(
            "seed {seed} verified {count} witness boxes of radius 2^-52, minimum lower bound {lower}/2^96 at epoch {epoch}"
        );
    }
    Ok(count)
}

fn scalar_score(weights: &[f64], rows: &[Row]) -> Outcome<(usize, f64)> {
    let mut correct = 0;
    let mut minimum = f64::INFINITY;
    for &row in rows {
        let logits = reference::<32>(weights, 4, row, EPS);
        if !logits.iter().all(|score| score.is_finite()) {
            return Err("nonfinite scalar score".into());
        }
        let margin = gap(&logits, row[2] as usize);
        correct += usize::from(margin > 0.0);
        minimum = minimum.min(margin);
    }
    Ok((correct, minimum))
}

fn load_checkpoint(run: &mut Run, directory: &Path, seed: u32, epoch: usize, replay: bool) -> Outcome {
    let bytes = fs::read(directory.join(format!("addition-v2-sgd-full-{seed}-{epoch}.bin")))?;
    if bytes.len() != run.w.len() * 8 {
        return Err("wrong checkpoint length".into());
    }
    for (weight, &stored) in run.w.iter_mut().zip(bytes.as_chunks::<8>().0) {
        if replay && weight.to_le_bytes() != stored {
            return Err(format!("the replayed weights differ at epoch {epoch}").into());
        }
        *weight = f64::from_le_bytes(stored);
        if !weight.is_finite() {
            return Err("nonfinite checkpoint".into());
        }
    }
    Ok(())
}

fn first_solution(log: &str, seed: u32, learning_rate: f64, terminal: usize, solved: bool) -> Outcome<Option<usize>> {
    let expected = format!(
        "d=32 depth=4 seed={seed} budget={DEADLINE} schedule=constant peak={learning_rate} momentum=0 wd=0 wde=0 optimizer=sgd full_batch=true stop_at_solution="
    );
    let stopped = match log.lines().next().and_then(|line| line.strip_prefix(&expected)) {
        Some("true residual=true") => true,
        Some("false residual=true") => false,
        _ => return Err("wrong training configuration".into()),
    };
    let label = format!("v2 seed {seed} first held ");
    let mut records = log.lines().filter_map(|line| line.strip_prefix(&label));
    let (_, result) =
        records.next().and_then(|line| line.split_once(", first full ")).ok_or("missing first solution")?;
    let first = match result {
        "None" => None,
        _ => Some(
            result
                .strip_prefix("Some(")
                .and_then(|number| number.strip_suffix(')'))
                .ok_or("malformed first solution")?
                .parse::<usize>()?,
        ),
    };
    if records.next().is_some()
        || terminal > DEADLINE
        || terminal != if stopped { first.unwrap_or(DEADLINE) } else { DEADLINE }
        || first.is_some_and(|epoch| epoch > terminal)
        || (first == Some(terminal) && !solved)
        || (first.is_none() && solved)
    {
        return Err("incomplete or inconsistent run".into());
    }
    Ok(first)
}

pub(super) struct Audit {
    pub(super) first: Option<usize>,
    pub(super) checked_training: bool,
    epoch: usize,
    solved: bool,
    count: usize,
    training: usize,
    held: usize,
    minimum: f64,
}

fn checked_training(log: &str, rows: usize, epoch: usize) -> bool {
    let expected = format!("KL0 passed on {} training rows before {epoch} updates", rows * epoch);
    log.lines().filter(|line| line.starts_with("KL0 ")).eq([expected.as_str()])
}

pub(super) fn audit_seed(
    directory: &Path,
    seed: u32,
    learning_rate: f64,
    mode: Replay,
    requested: &[usize],
    winner_history: bool,
) -> Outcome<Audit> {
    let replay = mode != Replay::Disabled;
    let mut run = Run::for_task(&settings(seed, learning_rate), Task::Addition, Architecture::Tied);
    let log = fs::read_to_string(directory.join("training.log"))?;
    let scores = fs::read_to_string(directory.join("scores.csv"))?;
    let fields: Vec<_> = scores.lines().next_back().ok_or("missing scores")?.split(',').collect();
    let ["v2", saved_seed, epoch, training, held, training_margin, held_margin, _] = fields[..] else {
        return Err("expected Nano v2 scores".into());
    };
    let epoch = epoch.parse::<usize>()?;
    let training = training.parse::<usize>()?;
    let held = held.parse::<usize>()?;
    let solved = training == run.train.len() && held == run.heldout.len();
    if saved_seed.parse::<u32>()? != seed {
        return Err("incorrect seed in terminal scores".into());
    }
    let first = first_solution(&log, seed, learning_rate, epoch, solved)?;
    let mut snapshots = Snapshots::new(requested, epoch, replay)?;
    snapshots.winners = winner_history.then(crate::additive_spectrum::WinnerHistory::default);
    let count = verify_prefix(&mut run, directory, seed, epoch, first, mode, &mut snapshots)?;
    load_checkpoint(&mut run, directory, seed, epoch, replay)?;
    zero_mismatch::verify_table(&run)?;
    let mut minimum = f64::INFINITY;
    for (rows, expected, recorded) in [(&run.train, training, training_margin), (&run.heldout, held, held_margin)] {
        let (correct, margin) = scalar_score(&run.w, rows)?;
        let reported = recorded.parse::<f64>()?;
        if correct != expected || !reported.is_finite() || (margin - reported).abs() > SCORE_TOLERANCE {
            return Err(format!("terminal scalar score disagrees, got {correct} and {margin}").into());
        }
        minimum = minimum.min(margin);
    }
    snapshots.publish(directory, seed)?;
    let checked_training = checked_training(&log, run.train.len(), epoch);
    Ok(Audit { first, checked_training, epoch, solved, count, training, held, minimum })
}

pub fn verify_solutions(arguments: &[String]) -> Outcome {
    let learning_rate = list::<f64>(arguments, "learning_rate", "0.1")[0];
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err("expected a positive learning_rate".into());
    }
    let directories = list::<String>(arguments, "directory", "runs/addition-first-solution-100000");
    let directory = Path::new(&directories[0]);
    let seeds = selected_seeds(arguments, directory)?;
    let replay = list::<bool>(arguments, "replay", "false")[0];
    let enclosed = list::<bool>(arguments, "enclose_witnesses", "false")[0];
    let winner_history = list::<bool>(arguments, "winner_history", "false")[0];
    if winner_history && !replay {
        return Err("winner_history=true requires replay=true".into());
    }
    let mode = match (replay, enclosed) {
        (false, false) => Replay::Disabled,
        (true, false) => Replay::Scalar,
        (true, true) => Replay::Enclosed,
        (false, true) => return Err("enclose_witnesses=true requires replay=true".into()),
    };
    let requested = if arguments.iter().any(|argument| argument.starts_with("snapshot_epochs=")) {
        list::<usize>(arguments, "snapshot_epochs", "0")
    } else {
        Vec::new()
    };
    println!(
        "seed,terminal_epoch,solved,witnesses,training_correct,held_correct,minimum_margin,replayed,first_solution"
    );
    for seed in seeds {
        let Audit { first, epoch, solved, count, training, held, minimum, .. } =
            audit_seed(&directory.join(format!("seed-{seed}")), seed, learning_rate, mode, &requested, winner_history)
                .map_err(|error| format!("seed {seed}: {error}"))?;
        let solution = first.map(|number| number.to_string()).unwrap_or_default();
        println!("{seed},{epoch},{solved},{count},{training},{held},{minimum},{replay},{solution}");
    }
    Ok(())
}

pub(crate) fn selected_seeds(arguments: &[String], directory: &Path) -> Outcome<Vec<u32>> {
    let seeds: Vec<u32> = if arguments.iter().any(|argument| argument.starts_with("seeds=")) {
        list(arguments, "seeds", "421")
    } else {
        let mut seeds = Vec::new();
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            if let Some(number) = entry.file_name().to_string_lossy().strip_prefix("seed-") {
                seeds.push(number.parse()?);
            }
        }
        seeds.sort_unstable();
        seeds
    };
    if seeds.is_empty() {
        return Err("no runs selected".into());
    }
    Ok(seeds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_comparison_requires_one_matching_row_count() {
        let record = "KL0 passed on 9408 training rows before 2 updates";
        assert!(checked_training(record, 4704, 2));
        assert!(!checked_training(record, 4704, 3));
        assert!(!checked_training(record, 4703, 2));
        assert!(!checked_training("", 4704, 2));
        assert!(!checked_training(&format!("{record}\n{record}"), 4704, 2));
    }

    #[test]
    fn the_first_solution_and_final_score_can_differ_only_on_a_continued_run() {
        let record = |stopped: bool, hit: &str| {
            format!(
                "d=32 depth=4 seed=421 budget=100000 schedule=constant peak=1 momentum=0 wd=0 wde=0 optimizer=sgd full_batch=true stop_at_solution={stopped} residual=true\nv2 seed 421 first held Some(1205), first full {hit}"
            )
        };
        let continued = record(false, "Some(1205)");
        assert_eq!(first_solution(&continued, 421, 1.0, DEADLINE, false).unwrap(), Some(1205));
        assert!(first_solution(&continued, 421, 1.0, 1205, true).is_err());
        let stopped = record(true, "Some(1205)");
        assert_eq!(first_solution(&stopped, 421, 1.0, 1205, true).unwrap(), Some(1205));
        assert!(first_solution(&stopped, 421, 1.0, DEADLINE, true).is_err());
        assert!(first_solution(&stopped, 421, 1.0, 1205, false).is_err());
        assert!(first_solution(&record(false, "Some(100001)"), 421, 1.0, DEADLINE, false).is_err());
        assert_eq!(first_solution(&record(false, "None"), 421, 1.0, DEADLINE, false).unwrap(), None);
        assert!(first_solution(&record(true, "None"), 421, 1.0, DEADLINE, true).is_err());
    }

    #[test]
    fn gradient_replay_rejects_a_one_bit_change_in_the_record() {
        let values = [3.0, 4.0, 0.0, 1.0];
        let sizes = history::group_sizes(&values, 2);
        assert_eq!(sizes, (1.0, 5.0));
        let expected = Some("5,0.25,5,1,5");
        assert!(gradients_match(expected, 5, 0.25, &values[..2], sizes).is_ok());
        assert!(gradients_match(expected, 5, 0.25_f64.next_up(), &values[..2], sizes).is_err());
        assert!(gradients_match(expected, 5, 0.25, &[3.0, 4.0_f64.next_up()], sizes).is_err());
        assert!(gradients_match(None, 5, 0.25, &values[..2], sizes).is_err());
    }

    #[test]
    fn unit_rate_replay_uses_the_unchanged_seed_and_full_budget() {
        let original = settings(421, 0.1);
        let selected = settings(421, 1.0);
        assert_eq!(selected.budget, 100_000);
        assert_eq!(selected.rate(1), 1.0);
        assert_eq!(selected.rate(100_000), 1.0);
        let earlier = Run::for_task(&original, Task::Addition, Architecture::Tied);
        let later = Run::for_task(&selected, Task::Addition, Architecture::Tied);
        assert_eq!(later.w, earlier.w);
        assert_eq!(later.train, earlier.train);
        assert_eq!(later.heldout, earlier.heldout);
    }

    #[test]
    fn witnesses_must_be_ordered_finite_and_actually_fail() {
        assert!(witness("1,96,4,3,9,1.0,1.0", 1).is_ok());
        for record in [
            "2,96,4,3,9,1.0,1.0",
            "1,96,4,4,9,1.0,1.0",
            "1,96,4,3,3,1.0,1.0",
            "1,96,4,3,97,1.0,1.0",
            "1,96,4,3,9,NaN,1.0",
            "1,96,4,3,9,1.0,inf",
            "1,96,4,3,9,1.0,0.9",
        ] {
            assert!(witness(record, 1).is_err(), "{record}");
        }
    }
}
