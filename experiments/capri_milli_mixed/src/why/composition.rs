//! Measure independent generalization on both operations through the full schedule.
//! See experiments/capri_milli_convergence/tracks/composition.md.

mod planting;
mod split;
mod trace;

use crate::data::{self, Row};
use crate::model::Shape;
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, asked};
use kernite_cuda::Cuda;
use split::{LABELS, Split, geometry, naming};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

const SCHEDULE: usize = 441_047;
const SAVE_INTERVAL: usize = 10_000;

pub fn run(arguments: &[String]) -> Result<()> {
    match arguments {
        [command, directory, seed, task, stop] if command == "trace" || command == "pairs" => {
            trace::run(Path::new(directory), seed.parse()?, task, stop.parse()?, command == "pairs")
        }
        [command, directory, seed, task, update] if command == "diagnose" => {
            diagnose(Path::new(directory), seed.parse()?, task, update.parse()?)
        }
        [command, seed, task] if command == "geometry" => {
            let names = naming(seed.parse()?, task)?;
            let [entropy, maximum, concentration] = geometry(&names);
            println!("{seed}\t{task}\t{entropy:.9}\t{maximum:.9}\t{concentration:.9}");
            Ok(())
        }
        [command, directory, seed, task, stop] if command == "train" => {
            train(Path::new(directory), seed.parse()?, task, stop.parse()?)
        }
        _ => Err(concat!(
            "usage: why composition geometry SEED TASK | train DIRECTORY SEED TASK STOP",
            " | diagnose DIRECTORY SEED TASK UPDATE | trace DIRECTORY SEED TASK STOP | pairs DIRECTORY SEED TASK STOP"
        )
        .into()),
    }
}

fn score(model: &mut Recipe, rows: &[Row]) -> Result<(usize, f64)> {
    let (tokens, targets): (Vec<_>, Vec<_>) = rows.iter().map(|&row| asked(row, false)).unzip();
    let (loss, correct) = model.score(&tokens, &targets)?;
    if !loss.is_finite() || rows.is_empty() || correct > rows.len() {
        return Err("invalid evaluation".into());
    }
    Ok((correct, loss / rows.len() as f64))
}

fn report(model: &mut Recipe, split: &Split, update: usize, limit: usize) -> Result<String> {
    let mut line = update.to_string();
    for rows in &split.groups {
        let rows = &rows[..rows.len().min(limit)];
        let (correct, loss) = score(model, rows)?;
        line.push_str(&format!("\t{correct}\t{}\t{loss:.8}", rows.len()));
    }
    Ok(line)
}

fn replace(directory: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let temporary = directory.join(format!("{name}.temporary"));
    fs::write(&temporary, bytes)?;
    Ok(fs::rename(temporary, directory.join(name))?)
}

/// Save all three FP32 arrays together. The report file can lead this checkpoint after an interruption.
fn save(directory: &Path, model: &Recipe, update: usize) -> Result<()> {
    let weights = model.weights()?;
    let (first, second) = model.moments()?;
    let mut bytes = (update as u64).to_le_bytes().to_vec();
    for values in [&weights, &first, &second] {
        bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    }
    replace(directory, &format!("weights-{update}.f32"), &bytes[8..8 + 4 * weights.len()])?;
    replace(directory, "checkpoint.bin", &bytes)
}

fn restore(directory: &Path, model: &mut Recipe, shape: Shape) -> Result<usize> {
    let path = directory.join("checkpoint.bin");
    if !path.try_exists()? {
        return Ok(0);
    }
    let bytes = fs::read(path)?;
    let count = shape.parameters();
    if bytes.len() != 8 + 12 * count {
        return Err("unexpected checkpoint size".into());
    }
    let update = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    if update != SCHEDULE && (update > SCHEDULE || !update.is_multiple_of(EVERY)) {
        return Err("unexpected checkpoint update".into());
    }
    let values: Vec<_> = bytes[8..].as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
    model.resume(&values[..count], &values[count..2 * count], &values[2 * count..])?;
    Ok(update)
}

fn history(directory: &Path, update: usize) -> Result<String> {
    let mut history = String::from("update");
    for label in LABELS {
        history.push_str(&format!("\t{label}_correct\t{label}_count\t{label}_loss"));
    }
    history.push('\n');
    if update > 0 {
        let saved = fs::read_to_string(directory.join("samples.tsv"))?;
        let mut lines = saved.lines().skip(1);
        for expected in (EVERY..=update).step_by(EVERY).chain((update == SCHEDULE).then_some(update)) {
            let line = lines.next().ok_or("missing report")?;
            if line.split('\t').next().unwrap().parse::<usize>()? != expected {
                return Err("unexpected report update".into());
            }
            history.push_str(line);
            history.push('\n');
        }
    }
    Ok(history)
}

fn train(directory: &Path, seed: u32, task: &str, stop: usize) -> Result<()> {
    if stop == 0 || stop > SCHEDULE || (stop != SCHEDULE && !stop.is_multiple_of(EVERY)) {
        return Err("STOP must be a positive multiple of 250 below 441047 or the endpoint 441047".into());
    }
    let seed_number = u64::from(seed);
    let names = naming(seed_number, task)?;
    let shape = Shape::new(128, 4, 128, 4).check()?;
    let run = Run {
        seed: seed_number,
        batch: 2048,
        updates: SCHEDULE,
        longer: 0,
        warmup: None,
        rate: 0.01,
        decay: 0.01,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: seed_number,
        from: 0,
        trainer: Trainer::Fused,
    };
    let description = format!(
        "composition 1\nseed {seed}\ntask {task}\nshape {shape:?}\nnames {names:?}\ngeometry {:?}\n",
        geometry(&names)
    );
    fs::create_dir_all(directory)?;
    let lock = fs::File::create(directory.join("training.lock"))?;
    lock.try_lock()?;
    let settings = directory.join("settings.txt");
    if settings.try_exists()? {
        if fs::read_to_string(settings)? != description {
            return Err("settings differ from the saved run".into());
        }
    } else {
        if directory.join("checkpoint.bin").try_exists()? {
            return Err("missing checkpoint settings".into());
        }
        replace(directory, "settings.txt", description.as_bytes())?;
    }
    let split = Split::new(seed_number, &names)?;
    let training = &split.groups[0];
    let cuda = Cuda::new()?;
    let mut weights = data::initial(seed, shape);
    let frequencies = planting::apply(&mut weights, shape.width, seed_number, task);
    if !frequencies.is_empty() {
        replace(directory, "frequencies.txt", frequencies.join(" ").as_bytes())?;
    }
    let mut model = Recipe::new(&cuda, shape, &weights, run.batch, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
    let mut done = restore(directory, &mut model, shape)?;
    if done > stop {
        return Err("checkpoint beyond requested stop".into());
    }
    let mut reports = history(directory, done)?;
    replace(directory, "samples.tsv", reports.as_bytes())?;
    let mut samples = fs::OpenOptions::new().append(true).open(directory.join("samples.tsv"))?;
    let start = Instant::now();
    println!("{description}starting at {done}, stopping at {stop}");
    while done < stop {
        let count = EVERY.min(stop - done);
        let (tokens, targets, scalars) =
            run.windows(training.len(), |index| asked(training[index], false), done, count);
        model.load(&tokens, &targets, &scalars)?;
        (0..count).try_for_each(|index| model.update(index))?;
        done += count;
        if !model.train_loss()?.is_finite() {
            return Err(format!("nonfinite training loss at {done}").into());
        }
        let line = report(&mut model, &split, done, SAMPLE)?;
        writeln!(samples, "{line}")?;
        if done.is_multiple_of(SAVE_INTERVAL) || done == stop {
            samples.sync_data()?;
            save(directory, &model, done)?;
            println!("{line}\t{:.1} seconds", start.elapsed().as_secs_f64());
        }
    }
    reports.truncate(reports.find('\n').unwrap() + 1);
    let final_line = report(&mut model, &split, done, usize::MAX)?;
    reports.push_str(&final_line);
    reports.push('\n');
    replace(directory, &format!("full-{done}.tsv"), reports.as_bytes())?;
    println!("full\t{final_line}");
    Ok(())
}

/// Replay frozen weights and distinguish a missed renaming from other mistakes.
/// Ties go to the first candidate, matching the scoring kernel.
fn diagnose(directory: &Path, seed: u64, task: &str, update: usize) -> Result<()> {
    let settings = fs::read_to_string(directory.join("settings.txt"))?;
    let names = naming(seed, task)?;
    if !settings.starts_with(&format!("composition 1\nseed {seed}\ntask {task}\n"))
        || !settings.contains(&format!("names {names:?}\n"))
    {
        return Err("the task or seed differs from the saved model".into());
    }
    let shape = Shape::new(128, 4, 128, 4).check()?;
    let weights: Vec<f32> =
        crate::analysis::weights_of(directory, update, shape)?.into_iter().map(|weight| weight as f32).collect();
    let cuda = Cuda::new()?;
    let mut model = Recipe::new(&cuda, shape, &weights, 2048, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
    let logarithm = naming(seed, "shuffle-0")?;
    let inverses = data::inverses();
    let split = Split::new(seed, &names)?;
    let evaluation = fs::read_to_string(directory.join(format!("full-{update}.tsv")))?;
    let totals: Vec<_> = evaluation.lines().nth(1).ok_or("missing scores")?.split('\t').collect();
    if totals.len() != 1 + 3 * LABELS.len() || totals[0].parse::<usize>()? != update {
        return Err("incomplete scores or wrong update".into());
    }
    println!("task\tgroup\tchanged\tcount\tcorrect\tunpermuted_errors");
    for group in 1..=4 {
        let mut counts = [[0usize; 3]; 2];
        for rows in split.groups[group].chunks(SCORE_WINDOWS) {
            let windows: Vec<_> = rows.iter().map(|&row| asked(row, false).0).collect();
            let logits = model.last_logits(&windows)?;
            for (&[numerator, denominator, shift, answer], scores) in
                rows.iter().zip(logits.chunks_exact(crate::model::P))
            {
                let quotient = numerator * inverses[denominator as usize] % crate::model::P as u32;
                let previous = (logarithm[quotient as usize] + shift as usize) % crate::model::P;
                let winner = (0..scores.len())
                    .reduce(|best, next| if scores[next] > scores[best] { next } else { best })
                    .unwrap();
                let correct = winner == answer as usize;
                let row = &mut counts[usize::from(previous != answer as usize)];
                row[0] += 1;
                row[1] += usize::from(correct);
                row[2] += usize::from(!correct && winner == previous);
            }
        }
        if counts[0][1] + counts[1][1] != totals[1 + 3 * group].parse::<usize>()?
            || counts[0][0] + counts[1][0] != totals[2 + 3 * group].parse::<usize>()?
        {
            return Err(format!("{} differs from checkpoint evaluation", LABELS[group]).into());
        }
        for (changed, [total, correct, previous]) in counts.into_iter().enumerate() {
            println!("{task}\t{}\t{changed}\t{total}\t{correct}\t{previous}", LABELS[group]);
        }
    }
    Ok(())
}
