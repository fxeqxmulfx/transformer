//! Freeze the original tied readout and put each centered score at
//! offset class − (left + right). Order rows as training then held out.
use super::{Profile, WIDTH};
use crate::Outcome;
use crate::data::{BATCH, P, Task};
use crate::model::{EPS, Q, VersionTwo};
use crate::train::{Architecture, Cfg, Run};
use std::fs;
use std::path::Path;

pub(super) struct Scores {
    pub(super) rows: Vec<Profile>,
    pub(super) training: usize,
    pub(super) readout: [Profile; WIDTH],
}

pub(super) fn epoch(directory: &Path, seed: u32, selected: &str) -> Outcome<usize> {
    match selected {
        "terminal" => {
            let scores = fs::read_to_string(directory.join("scores.csv"))?;
            let line = scores.lines().next_back().ok_or("no recorded scores")?;
            let mut fields = line.split(',');
            if fields.next() != Some("v2") || fields.next().ok_or("missing seed")?.parse::<u32>()? != seed {
                return Err("expected Nano v2 scores for the requested seed".into());
            }
            Ok(fields.next().ok_or("missing epoch")?.parse()?)
        }
        "first" => {
            let log = fs::read_to_string(directory.join("training.log"))?;
            let result = log
                .lines()
                .find_map(|line| line.split_once(", first full Some("))
                .and_then(|(_, result)| result.strip_suffix(')'))
                .ok_or("missing first solution")?;
            Ok(result.parse()?)
        }
        other => Ok(other.parse()?),
    }
}

fn readout(weights: &[f64]) -> [Profile; WIDTH] {
    let mut columns = [[0.0; P]; WIDTH];
    for (class, row) in weights[..P * WIDTH].as_chunks::<WIDTH>().0.iter().enumerate() {
        let square: f64 = row.iter().map(|value| value * value).sum();
        let inverse = (EPS + square / WIDTH as f64).sqrt().recip();
        for (column, value) in columns.iter_mut().zip(row) {
            column[class] = value * inverse;
        }
    }
    columns
}

pub(super) fn load_run(directory: &Path, seed: u32, epoch: usize) -> Outcome<Run> {
    let mut run = Run::for_task(&Cfg::fast(4, seed), Task::Addition, Architecture::Tied);
    if epoch > 0 {
        let bytes = crate::comparison::read_weights(directory, seed, epoch)?;
        if bytes.len() != 8 * run.w.len() {
            return Err("expected width 32, four blocks and a tied classifier".into());
        }
        for (weight, &stored) in run.w.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *weight = f64::from_le_bytes(stored);
            if !weight.is_finite() {
                return Err("nonfinite checkpoint".into());
            }
        }
    }
    Ok(run)
}

pub(super) fn read(directory: &Path, seed: u32, epoch: usize) -> Outcome<Scores> {
    let run = load_run(directory, seed, epoch)?;
    let training = run.train.len();
    let mut pairs = [run.train, run.heldout].concat();
    let count = pairs.len();
    pairs.resize(count.next_multiple_of(4), pairs[0]);
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut scratch = run.model.scratch();
    version.prepare(&run.w, WIDTH);
    let mut rows = Vec::with_capacity(count);
    for batch in pairs.chunks(BATCH) {
        version.forward(&run.model, batch, &mut scratch);
        for (pair, logits) in batch.iter().zip(scratch.z.as_chunks::<Q>().0) {
            if rows.len() == count {
                break;
            }
            let mean = logits[..P].iter().sum::<f64>() / P as f64;
            let answer = (pair[0] + pair[1]) as usize % P;
            if !mean.is_finite() || answer != pair[2] as usize {
                return Err("invalid addition scores".into());
            }
            rows.push(std::array::from_fn(|offset| logits[(answer + offset) % P] - mean));
        }
    }
    Ok(Scores { rows, training, readout: readout(&run.w) })
}
