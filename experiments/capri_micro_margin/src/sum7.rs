//! Fit a single sum, the entire table, or a split with unseen unordered operand pairs.
use crate::{AdamW, Example, Result, Shape, gradient, initial, model, random};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const P: usize = 7;
const SHAPE: Shape = Shape { vocab: P, ..crate::SHAPE };
const STEPS: usize = 500;
const WARMUP: usize = 20;

/// Assign the four unordered pairs for each answer to four different folds.
/// Mirrors share a fold, and the assignment is fixed across initialization seeds.
fn folds() -> [[usize; P]; P] {
    let mut folds = [[usize::MAX; P]; P];
    let mut state = 101;
    for y in 0..P {
        let mut pairs: Vec<_> =
            (0..P).flat_map(|a| (a..P).map(move |b| (a, b))).filter(|&(a, b)| (a + b) % P == y).collect();
        for i in (1..pairs.len()).rev() {
            pairs.swap(i, (random::next(&mut state) % (i as u64 + 1)) as usize);
        }
        for (f, (a, b)) in pairs.into_iter().enumerate() {
            folds[a][b] = f;
            folds[b][a] = f;
        }
    }
    folds
}

fn fit(seed: u64, train: &[Example]) -> Vec<f64> {
    let mut weights = initial(SHAPE, seed);
    let mut adam = AdamW::new(weights.len());
    for step in 1..=STEPS {
        let (loss, grad) = gradient(SHAPE, &weights, train, 1);
        assert!(loss.is_finite(), "nonfinite addition loss");
        let rate = crate::learning_rate(step, WARMUP, STEPS, 0.03);
        adam.update(&mut weights, &grad, rate, 0.01);
    }
    weights
}

pub fn run(out: &Path) -> Result<()> {
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)?;
    let mut predictions = BufWriter::new(File::create(out.join("predictions.csv"))?);
    let mut summary = BufWriter::new(File::create(out.join("summary.csv"))?);
    writeln!(predictions, "seed,run,partition,a,b,expected,predicted,margin")?;
    writeln!(summary, "seed,run,train_correct,train_n,held_correct,held_n")?;
    let folds = folds();
    let table: Vec<Example> = (0..P).flat_map(|a| (0..P).map(move |b| (a, b, (a + b) % P))).collect();
    for seed in [11, 17, 23] {
        for run in ["single", "full", "missing_5_4", "fold0", "fold1", "fold2", "fold3"] {
            let fold = run.strip_prefix("fold").map(str::parse::<usize>).transpose()?;
            let included = |a: usize, b: usize| match run {
                "single" => (a, b) == (5, 4),
                "full" => true,
                "missing_5_4" => (a.min(b), a.max(b)) != (4, 5),
                _ => Some(folds[a][b]) != fold,
            };
            let train: Vec<_> = table.iter().copied().filter(|&(a, b, _)| included(a, b)).collect();
            let weights = fit(seed, &train);
            let rows = model::rows(SHAPE, &weights);
            let mut train_correct = 0;
            let mut held_correct = 0;
            for &(a, b, y) in &table {
                let scores = model::logits(SHAPE, &weights, &rows, a, b);
                assert!(scores.iter().all(|x| x.is_finite()));
                let pred = (0..P).max_by(|&i, &j| scores[i].total_cmp(&scores[j])).unwrap();
                let other = (0..P).filter(|&i| i != y).map(|i| scores[i]).fold(f64::NEG_INFINITY, f64::max);
                let margin = scores[y] - other;
                let is_train = included(a, b);
                if margin > 0.0 {
                    if is_train {
                        train_correct += 1;
                    } else {
                        held_correct += 1;
                    }
                }
                let partition = if is_train { "train" } else { "held" };
                writeln!(predictions, "{seed},{run},{partition},{a},{b},{y},{pred},{margin:.12}")?;
            }
            let (n, m) = (train.len(), table.len() - train.len());
            writeln!(summary, "{seed},{run},{train_correct},{n},{held_correct},{m}")?;
            println!("seed={seed} {run} train={train_correct}/{n} held={held_correct}/{m}");
        }
    }
    predictions.flush()?;
    summary.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_pair_and_its_mirror_are_held_out_together_once() {
        let folds = folds();
        let mut counts = [[0; P]; 4];
        for a in 0..P {
            for b in a..P {
                assert_eq!(folds[a][b], folds[b][a]);
                counts[folds[a][b]][(a + b) % P] += 1;
            }
        }
        assert_eq!(counts, [[1; P]; 4]);
    }
}
