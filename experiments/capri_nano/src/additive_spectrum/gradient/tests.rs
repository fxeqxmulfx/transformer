use super::*;
use crate::data::Task;
use crate::model::{EPS, scalar::reference};
use crate::train::{Architecture, Cfg};

fn example() -> Run {
    Run::for_task(&Cfg::fast(4, 421), Task::Addition, Architecture::Tied)
}

#[test]
fn arbitrary_logit_pullback_matches_a_scalar_directional_difference() {
    let mut run = example();
    run.train.truncate(16);
    let mut version = VersionTwo::new(&run.model, run.w.len());
    version.prepare(&run.w, run.model.d);
    let profile = Wave::new(32).cosine;
    let gradient = pullback(&run, &mut version, &profile, None);
    let length = norm(&gradient);
    let evaluate = |step: f64| {
        let weights: Vec<_> =
            run.w.iter().zip(&gradient).map(|(weight, change)| weight + step * change / length).collect();
        let mut sum = 0.0;
        for &row in &run.train {
            let logits = reference::<32>(&weights, 4, row, EPS);
            for (offset, value) in profile.iter().enumerate() {
                sum += logits[(row[2] as usize + offset) % P] * value;
            }
        }
        sum / run.train.len() as f64
    };
    let step = 1e-5;
    let slope = (evaluate(step) - evaluate(-step)) / (2.0 * step);
    assert!((slope - length).abs() < length * 1e-8, "{slope} versus {length}");
}

#[test]
fn the_training_decompositions_reconstruct_the_seeded_gradient_without_held_labels() -> Outcome {
    let mut run = example();
    let original = measure(&run)?;
    assert!((original.loss - 24.908592687216423).abs() < 1e-10);
    assert!((original.length - 5.34004220592855).abs() < 1e-10);
    assert!(original.competition.maximum > 1.0);
    assert!(original.flat.lower > 0.0 && original.aligned.lower > 0.0);
    for row in &mut run.heldout {
        row[2] = (row[2] + 1) % P as u32;
    }
    let changed = measure(&run)?;
    assert_eq!(original.derivatives, changed.derivatives);
    assert_eq!(original.length, changed.length);
    assert_eq!(original.flat.lower, changed.flat.lower);
    assert_eq!(original.aligned.lower, changed.aligned.lower);
    Ok(())
}
