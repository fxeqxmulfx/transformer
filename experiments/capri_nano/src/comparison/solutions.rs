//! Audit a capped addition run. Optionally replay every recorded error
//! from the seed, evaluating that pair with the independent scalar model.
use super::*;
use crate::model::{EPS, scalar::reference};
use std::io::{BufRead, BufReader};

const DEADLINE: usize = 100_000;
const SCORE_TOLERANCE: f64 = 1e-8;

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

fn witness(line: &str, epoch: usize) -> Outcome<(Row, usize, f64, f64)> {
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

fn verify_prefix(run: &mut Run, path: &Path, epoch: usize, solved: bool, replay: bool) -> Outcome<usize> {
    let mut evaluation = replay.then(|| Evaluation {
        version_two: Some(VersionTwo::new(&run.model, run.w.len())),
        partial_gradient: Some(vec![0.0; run.w.len()]),
        verification: None,
        scratch: run.model.scratch(),
    });
    let mut lines = BufReader::new(fs::File::open(path)?).lines();
    if lines.next().transpose()?.as_deref() != Some("epoch,left,right,answer,rival,answer_score,rival_score") {
        return Err("missing witness header".into());
    }
    let count = epoch + usize::from(!solved);
    for index in 0..count {
        let line = lines.next().ok_or_else(|| format!("missing witness at epoch {index}"))??;
        let (row, rival, score, competing) = witness(&line, index)?;
        if let Some(evaluation) = &mut evaluation {
            let logits = reference::<32>(&run.w, 4, row, EPS);
            let answer = logits[row[2] as usize];
            if !(answer <= logits[rival]
                && (answer - score).abs() <= SCORE_TOLERANCE
                && (logits[rival] - competing).abs() <= SCORE_TOLERANCE)
            {
                return Err(format!("scalar disagreement on {row:?} at epoch {index}").into());
            }
            if index < epoch {
                evaluation.step(run)?;
            }
        }
    }
    if lines.next().is_some() {
        return Err("extra witness after the terminal state".into());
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

fn audit_seed(directory: &Path, seed: u32, learning_rate: f64, replay: bool) -> Outcome {
    let mut run = Run::for_task(&settings(seed, learning_rate), Task::Addition, Architecture::Tied);
    let log = fs::read_to_string(directory.join("training.log"))?;
    let expected = format!(
        "d=32 depth=4 seed={seed} budget={DEADLINE} schedule=constant peak={learning_rate} momentum=0 wd=0 wde=0 optimizer=sgd full_batch=true stop_at_solution=true residual=true"
    );
    if log.lines().next() != Some(expected.as_str()) {
        return Err("wrong training configuration".into());
    }
    let scores = fs::read_to_string(directory.join("scores.csv"))?;
    let fields: Vec<_> = scores.lines().next_back().ok_or("missing scores")?.split(',').collect();
    let ["v2", saved_seed, epoch, training, held, training_margin, held_margin, _] = fields[..] else {
        return Err("expected Nano v2 scores".into());
    };
    let epoch = epoch.parse::<usize>()?;
    let training = training.parse::<usize>()?;
    let held = held.parse::<usize>()?;
    let solved = training == run.train.len() && held == run.heldout.len();
    let hit = solved.then_some(epoch);
    if saved_seed.parse::<u32>()? != seed
        || epoch > DEADLINE
        || (!solved && epoch != DEADLINE)
        || !log.lines().any(|line| {
            line.starts_with(&format!("v2 seed {seed} first held ")) && line.ends_with(&format!("first full {hit:?}"))
        })
    {
        return Err("incomplete or inconsistent run".into());
    }
    let failures = directory.join(format!("v2-{seed}-failures.csv"));
    let count = verify_prefix(&mut run, &failures, epoch, solved, replay)?;
    let bytes = fs::read(directory.join(format!("addition-v2-sgd-full-{seed}-{epoch}.bin")))?;
    if bytes.len() != run.w.len() * 8 {
        return Err("wrong checkpoint length".into());
    }
    for (weight, &stored) in run.w.iter_mut().zip(bytes.as_chunks::<8>().0) {
        if replay && weight.to_le_bytes() != stored {
            return Err("the replayed weights differ from the checkpoint".into());
        }
        *weight = f64::from_le_bytes(stored);
        if !weight.is_finite() {
            return Err("nonfinite checkpoint".into());
        }
    }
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
    println!("{seed},{epoch},{solved},{count},{training},{held},{minimum},{replay}");
    Ok(())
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
    println!("seed,terminal_epoch,solved,witnesses,training_correct,held_correct,minimum_margin,replayed");
    for seed in seeds {
        audit_seed(&directory.join(format!("seed-{seed}")), seed, learning_rate, replay)
            .map_err(|error| format!("seed {seed}: {error}"))?;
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
