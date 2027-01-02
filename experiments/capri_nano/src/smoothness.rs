//! Replay Nano v2 full-gradient solutions in raw parameter coordinates.
use crate::data::{BATCH, Task};
use crate::model::{Scratch, VersionTwo};
use crate::train::{Architecture, Cfg, Run};
use crate::{Outcome, list};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

mod blocks;
mod enclosure;
pub(crate) use enclosure::witness_lower;
mod lyapunov;
mod secants;
mod spectrum;
#[cfg(test)]
mod stationary;

const PARAMETERS: usize = 7200;
const EPOCHS: usize = 6200;
const RATE: f64 = 0.1;
const RECORD_BYTES: usize = (1 + 2 * PARAMETERS) * 8;

struct State {
    loss: f64,
    weights: Vec<f64>,
    gradient: Vec<f64>,
    norm: f64,
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn read_state(trace: &mut File, epoch: usize) -> std::io::Result<State> {
    trace.seek(SeekFrom::Start((epoch * RECORD_BYTES) as u64))?;
    let mut record = vec![0; RECORD_BYTES];
    trace.read_exact(&mut record)?;
    let mut values = record.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes);
    let loss = values.next().unwrap();
    let weights = values.by_ref().take(PARAMETERS).collect();
    let gradient: Vec<_> = values.collect();
    let norm = norm(&gradient);
    Ok(State { loss, weights, gradient, norm })
}

struct Objective {
    run: Run,
    version: VersionTwo,
    scratch: Scratch,
    partial: Vec<f64>,
}

impl Objective {
    fn new() -> Self {
        Self::for_seed(421)
    }

    fn for_seed(seed: u32) -> Self {
        let run = Run::for_task(&Cfg::fast(4, seed), Task::Addition, Architecture::Tied);
        assert_eq!(run.w.len(), PARAMETERS);
        let version = VersionTwo::new(&run.model, PARAMETERS);
        let scratch = run.model.scratch();
        Self { run, version, scratch, partial: vec![0.0; PARAMETERS] }
    }

    /// Use the same row order, unaveraged chunks and final reciprocal as the optimizer.
    fn evaluate(&mut self, weights: &[f64]) -> (f64, Vec<f64>) {
        let mut total = vec![0.0; PARAMETERS];
        let mut loss = 0.0;
        for rows in self.run.train.chunks(BATCH) {
            self.partial.fill(0.0);
            loss += self.version.gradient(&self.run.model, weights, rows, &mut self.scratch, &mut self.partial);
            for (sum, change) in total.iter_mut().zip(&self.partial) {
                *sum += change;
            }
        }
        let scale = (self.run.train.len() as f64).recip();
        for change in &mut total {
            *change *= scale;
        }
        (loss * scale, total)
    }
}

/// Each little-endian binary64 record contains loss, weights and the corresponding mean gradient.
fn replay(directory: &Path) -> Outcome {
    fs::create_dir_all(directory)?;
    let mut objective = Objective::new();
    let mut weights = objective.run.w.clone();
    let mut trace = BufWriter::with_capacity(1 << 20, File::create(directory.join("trajectory.bin"))?);
    let mut previous: Option<Vec<f64>> = None;
    println!("epoch,loss,gradient_norm,previous_secant");
    for epoch in 0..=EPOCHS {
        let (loss, gradient) = objective.evaluate(&weights);
        if !loss.is_finite() || !gradient.iter().all(|change| change.is_finite()) {
            return Err(format!("nonfinite trajectory at epoch {epoch}").into());
        }
        let secant = previous
            .as_ref()
            .map(|before| {
                let difference =
                    before.iter().zip(&gradient).map(|(first, second)| (first - second).powi(2)).sum::<f64>();
                (difference.sqrt() / (RATE * norm(before))).to_string()
            })
            .unwrap_or_default();
        println!("{epoch},{loss},{},{secant}", norm(&gradient));
        trace.write_all(&loss.to_le_bytes())?;
        for value in weights.iter().chain(&gradient) {
            trace.write_all(&value.to_le_bytes())?;
        }
        if epoch < EPOCHS {
            for (weight, change) in weights.iter_mut().zip(&gradient) {
                *weight -= RATE * change;
            }
        }
        previous = Some(gradient);
    }
    trace.flush()?;
    Ok(())
}

pub fn run(arguments: &[String]) -> Outcome {
    let directories = list::<String>(arguments, "directory", "runs/addition-gradient-smoothness-seed-421");
    let directory = Path::new(&directories[0]);
    match list::<String>(arguments, "action", "replay")[0].as_str() {
        "blocks" => blocks::report(directory, arguments),
        "convexity" => enclosure::convexity::report(directory, arguments),
        "curvature" => enclosure::curvature::report(directory, arguments),
        "endpoint-bounds" => enclosure::endpoint_bounds::report(directory, arguments),
        "chords" => enclosure::endpoint_bounds::chords::report(directory, arguments),
        "enclosure" => enclosure::report(directory, arguments),
        "extended" => enclosure::extended_report(directory, arguments),
        "gaps" => enclosure::gaps::report(directory, arguments),
        "loss-levels" => enclosure::loss_levels::report(directory, arguments),
        "margin-step" => enclosure::margin_step::report(directory, arguments),
        "mean-forward" => enclosure::mean_forward(directory, arguments),
        "rounding" => blocks::rounding::report(directory, arguments),
        "windows" => blocks::windows::report(directory, arguments),
        "window-reserve" => enclosure::window_reserve::report(directory, arguments),
        "replay" => replay(directory),
        "lyapunov" => lyapunov::report(directory),
        "secants" => secants::report(directory),
        "spectrum" => spectrum::report(directory, arguments),
        other => Err(format!("unknown smoothness action {other}").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the seed-421 trajectory and the original gradient descent checkpoints"]
    fn recorded_weights_and_gradients_match_the_original_run() {
        let mut trace = File::open("runs/addition-gradient-smoothness-seed-421/trajectory.bin").unwrap();
        assert_eq!(trace.metadata().unwrap().len(), ((EPOCHS + 1) * RECORD_BYTES) as u64);
        let mut objective = Objective::new();
        let directory = "runs/addition-without-weight-decay-sgd-full-batch-residual-seed-421";
        for epoch in [467, EPOCHS] {
            let state = read_state(&mut trace, epoch).unwrap();
            let saved = fs::read(format!("{directory}/addition-v2-sgd-full-421-{epoch}.bin")).unwrap();
            let bytes: Vec<_> = state.weights.iter().flat_map(|value| value.to_le_bytes()).collect();
            assert_eq!(bytes, saved);
            assert_eq!(objective.evaluate(&state.weights), (state.loss, state.gradient));
        }
    }
}
