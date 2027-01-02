//! Three-token modular division with the same v7 planner, controllers and
//! optimizer as N-Hop. Only sequence layout and the objective change.
#[path = "../checkpoint.rs"]
mod checkpoint;
#[path = "../device.rs"]
mod device;
#[path = "../lookup.rs"]
pub mod lookup;
#[path = "../model.rs"]
pub mod model;
#[path = "../ordered.rs"]
pub mod ordered;
#[cfg(test)]
#[path = "../reference.rs"]
mod reference;
#[cfg(test)]
#[path = "../division/tests.rs"]
mod tests;

mod dimensions {
    pub const POSITIONS: usize = 3;
    pub const VOCABULARY: usize = 97;
    pub const WINDOWS: usize = 2048;
    pub const SAMPLES: usize = WINDOWS;
    pub const ROWS: usize = POSITIONS * WINDOWS;
}

use capri_milli_mixed::{
    Result,
    data::{Divide, Row, drawn},
    schedule::{scalars, wsd},
};
use cudarc::driver::CudaGraph;
use device::{Command, Device};
use dimensions::{ROWS, SAMPLES, VOCABULARY, WINDOWS};
use model::{ARCHITECTURE, INPUT, LOGITS, ORIGINAL, Variant};
use std::{fs, path::Path, time::Instant};

const UPDATES: usize = 441_047;
const ENDPOINT: usize = 160_000;
const SAMPLE: usize = 16_384;
const REPORT: usize = 250;
const DEFAULT_DECAY: f64 = 0.1;

fn pack(rows: &[Row], select: impl Fn(usize) -> usize) -> Vec<f32> {
    let mut batch = vec![0.; ROWS + 2 * SAMPLES];
    for window in 0..WINDOWS {
        let [numerator, denominator, shift, answer] = rows[select(window)];
        batch[3 * window..3 * window + 3].copy_from_slice(&[numerator as f32, denominator as f32, shift as f32]);
        batch[ROWS + SAMPLES + window] = answer as f32;
    }
    batch
}

fn training_batch(training: &[Row], seed: u64, update: usize, decay: f64) -> Vec<f32> {
    let mut batch = pack(training, |window| drawn(seed, (update - 1) as u64, WINDOWS, window, training.len()));
    batch.extend(scalars(update, wsd(update, UPDATES), 0.001, decay));
    batch
}

fn scores_address(commands: &[Command]) -> usize {
    commands
        .iter()
        .find_map(|command| match command {
            Command::Kernel { name, addresses, .. } if name.contains("division_loss") => Some(addresses[0]),
            _ => None,
        })
        .unwrap()
}

struct Evaluation {
    graph: CudaGraph,
    scores: usize,
}

impl Evaluation {
    fn new(device: &Device, variant: Variant, passes: usize) -> Self {
        let plan = model::plan(variant, passes, false);
        Self { graph: device.capture(&plan), scores: scores_address(&plan) }
    }

    fn score(&self, device: &mut Device, rows: &[Row]) -> Result<(usize, f64)> {
        let mut correct = 0;
        let mut loss = 0.;
        for part in rows.chunks(WINDOWS) {
            let batch = pack(part, |index| index % part.len());
            device.upload(INPUT, &batch);
            self.graph.launch()?;
            let scores = device.download(self.scores, part.len() * VOCABULARY);
            let losses = device.download(LOGITS, part.len());
            for ((choices, row), value) in scores.as_chunks::<VOCABULARY>().0.iter().zip(part).zip(losses) {
                if !value.is_finite() || !choices.iter().all(|entry| entry.is_finite()) {
                    return Err("nonfinite division evaluation".into());
                }
                let best =
                    (1..VOCABULARY).fold(0, |best, index| if choices[index] > choices[best] { index } else { best });
                correct += usize::from(best == row[3] as usize);
                loss += f64::from(value);
            }
        }
        Ok((correct, loss / rows.len() as f64))
    }
}

fn ordered_training(variant: Variant, passes: usize) -> Vec<Command> {
    model::record(variant, passes, true, true).0
}

// Replay a training forward pass without updating the weights. Permute
// windows in inference to check all 97 logits independently of batch slot.
fn audit(device: &mut Device, variant: Variant, passes: usize, rows: &[Row]) -> Result<()> {
    let mut plan = ordered_training(variant, passes);
    let scores = scores_address(&plan);
    let end = plan
        .iter()
        .position(|command| matches!(command,Command::Kernel{name,..} if name.contains("division_loss")))
        .unwrap();
    plan.truncate(end + 1);
    device.upload(INPUT, &pack(rows, |index| index));
    device.execute(&plan);
    let expected = device.download(scores, WINDOWS * VOCABULARY);
    let inference = model::plan(variant, passes, false);
    device.upload(INPUT, &pack(rows, |index| (index + 1) % WINDOWS));
    device.execute(&inference);
    let actual = device.download(scores_address(&inference), expected.len());
    for (index, value) in actual.iter().enumerate() {
        if !value.is_finite() || value.to_bits() != expected[(index + VOCABULARY) % expected.len()].to_bits() {
            return Err(format!("training and inference differ at score {index}").into());
        }
    }
    Ok(())
}

fn train(
    device: &mut Device,
    variant: Variant,
    seed: u64,
    directory: &Path,
    data: &Divide,
    stop: usize,
    decay: f64,
) -> Result<()> {
    let path = directory.join("resume.bin");
    let count = variant.parameters();
    let (completed, _, state) = if path.try_exists()? {
        checkpoint::read_checkpoint(&path, 3 * count)?
    } else {
        let mut initial = variant.initial(seed);
        initial.resize(3 * count, 0.);
        (0, 0, initial)
    };
    if completed > stop || stop > UPDATES || stop == 0 {
        return Err("expected saved update <= stop <= 441047 and stop > 0".into());
    }
    device.upload(0, &state);
    if completed == stop {
        return Ok(());
    }
    device.upload(INPUT, &training_batch(&data.seen, seed, 1, decay));
    device.execute(&ordered_training(variant, 5));
    device.wait();
    device.upload(0, &state);
    audit(device, variant, 5, &data.hidden)?;
    let graphs: Vec<_> = (1..=5).map(|passes| device.capture(&ordered_training(variant, passes))).collect();
    let validation = Evaluation::new(device, variant, 5);
    let start = Instant::now();
    for update in completed + 1..=stop {
        let batch = training_batch(&data.seen, seed, update, decay);
        device.upload(INPUT, &batch);
        graphs[lookup::passes(seed, update) - 1].launch()?;
        if update % REPORT == 0 || update == stop {
            let (correct, loss) = validation.score(device, &data.hidden[..SAMPLE])?;
            println!(
                "step {} {seed} {update} hidden {correct}/{SAMPLE} loss {loss:.6} seconds {:.2}",
                variant.name(),
                start.elapsed().as_secs_f64()
            );
        }
        if update % 5000 == 0 || update == stop {
            checkpoint::checkpoint(device, &path, 3 * count, update, 0);
        }
    }
    checkpoint::checkpoint(device, &directory.join(format!("weights-{stop}.bin")), count, stop, 0);
    Ok(())
}

fn evaluate(
    device: &mut Device,
    variant: Variant,
    seed: u64,
    directory: &Path,
    data: &Divide,
    step: usize,
    passes: usize,
) -> Result<()> {
    let (saved, _, weights) =
        checkpoint::read_checkpoint(&directory.join(format!("weights-{step}.bin")), variant.parameters())?;
    if saved != step {
        return Err("wrong checkpoint step".into());
    }
    device.upload(0, &weights);
    audit(device, variant, passes, &data.hidden)?;
    let evaluation = Evaluation::new(device, variant, passes);
    let others = &data.held[..data.held.len() - data.hidden.len()];
    let mut results = String::from("model,seed,update,passes,split,correct,total,accuracy_percent,loss\n");
    for (name, rows) in [("seen", &data.seen[..]), ("held", others), ("hidden", &data.hidden[..])] {
        let (correct, loss) = evaluation.score(device, rows)?;
        results.push_str(&format!(
            "{},{seed},{step},{passes},{name},{correct},{},{:.6},{loss:.8}\n",
            variant.name(),
            rows.len(),
            100. * correct as f64 / rows.len() as f64
        ));
    }
    checkpoint::replace(&directory.join(format!("scores-{step}-{passes}.csv")), results.as_bytes());
    print!("{results}");
    Ok(())
}

fn decay_option(options: &[String]) -> Result<(&[String], f64)> {
    if let [remaining @ .., flag, value] = options
        && flag == "--decay"
    {
        let decay = value.parse::<f64>()?;
        if !decay.is_finite() || decay < 0. {
            return Err("expected finite nonnegative decay".into());
        }
        return Ok((remaining, decay));
    }
    Ok((options, DEFAULT_DECAY))
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [command, version, seed, directory, options @ ..] = arguments.as_slice() else {
        return Err(
            "usage: division train|evaluate v7|v8|v8-norm-e|original|projections SEED DIRECTORY [UPDATE [PASSES]] [--decay VALUE]"
                .into(),
        );
    };
    let variant = match version.as_str() {
        "v7" => ARCHITECTURE,
        "v8" => Variant::BoundedControls,
        "v8-norm-e" => Variant::StabilizedProjections,
        "original" => ORIGINAL,
        "projections" => Variant::NormalizedProjections,
        _ => return Err("choose v7, v8, v8-norm-e (columns only), projections (v7) or original (B3)".into()),
    };
    let seed = seed.parse::<u32>()? as u64;
    let directory = Path::new(directory);
    let (options, decay) = decay_option(options)?;
    let mut identity = format!(
        "division modulo 97\nmodel {}\nseed {seed}\nupdates {UPDATES}\nwindows {WINDOWS}\nparameters {}\n",
        variant.name(),
        variant.parameters()
    );
    // Original manifests implicitly use decay 0.1. Keep them byte-compatible.
    if decay != DEFAULT_DECAY {
        identity.push_str(&format!("decay {decay}\n"));
    }
    let manifest = directory.join("division.txt");
    let update = options.first().map(|value| value.parse()).transpose()?.unwrap_or(ENDPOINT);
    let passes = options.get(1).map(|value| value.parse()).transpose()?.unwrap_or(5);
    if options.len() > 2
        || !(1..=model::MAXIMUM_PASSES).contains(&passes)
        || !matches!(command.as_str(), "train" | "evaluate")
        || (command == "train" && options.len() > 1)
    {
        return Err("expected train [UPDATE] or evaluate [UPDATE [PASSES]]".into());
    }
    if command == "train" && !manifest.try_exists()? {
        fs::create_dir_all(directory)?;
        if fs::read_dir(directory)?.next().is_some() {
            return Err("expected empty division directory".into());
        }
        checkpoint::replace(&manifest, identity.as_bytes());
    }
    if fs::read_to_string(manifest)? != identity {
        return Err("unexpected division training identity".into());
    }
    let data = Divide::hiding(seed, 500);
    let mut device = Device::new(false);
    if command == "train" {
        train(&mut device, variant, seed, directory, &data, update, decay)?;
    }
    evaluate(&mut device, variant, seed, directory, &data, update, passes)
}
