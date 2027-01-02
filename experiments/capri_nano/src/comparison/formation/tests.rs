use super::*;
use std::f64::consts::TAU;

#[test]
fn separate_cyclic_planes_from_ellipses_and_mixed_frequencies() -> Outcome {
    let fourier = Fourier::new();
    let example = |minor: f64, extra: f64| {
        let table: Table = std::array::from_fn(|index| {
            let phase = index as f64 * TAU / P as f64;
            let mut row = [0.0; WIDTH];
            row[0] = 4.0 + (3.0 * phase).cos() + extra * (7.0 * phase).sin();
            row[1] = minor * (3.0 * phase).sin() + extra * (7.0 * phase).cos();
            row
        });
        Symmetry::measure(&table, &fourier.transform(&table))
    };
    let circle = example(1.0, 0.0)?;
    assert_eq!(circle.order[0] + 1, 3);
    assert!((circle.invariant - 1.0).abs() < 1e-12);
    assert!((circle.energy - 1.0).abs() < 1e-12);
    let ellipse = example(0.0, 0.0)?;
    assert!((ellipse.anisotropy - 0.5).abs() < 1e-12);
    assert!(ellipse.mixing.abs() < 1e-12);
    let mixed = example(1.0, 1.0)?;
    assert!(mixed.anisotropy.abs() < 1e-12);
    assert!((mixed.mixing - 0.5).abs() < 1e-12);
    Ok(())
}

#[test]
fn differentiate_the_two_uses_independently_and_check_the_finite_step() -> Outcome {
    let rate = 1.0;
    let mut run = Run::for_task(&settings(421, rate), Task::Addition, Architecture::Tied);
    let count = P * WIDTH;
    let mut separate = run.w.clone();
    separate.extend_from_slice(&run.w[..count]);
    let mut independent = VersionTwo::new(&run.model, separate.len());
    let mut scratch = run.model.scratch();
    let mut total = vec![0.0; separate.len()];
    let mut gradient = total.clone();
    for rows in run.train.chunks(crate::data::BATCH) {
        gradient.fill(0.0);
        independent.gradient(&run.model, &separate, rows, &mut scratch, &mut gradient);
        for (sum, slope) in total.iter_mut().zip(&gradient) {
            *sum += slope / run.train.len() as f64;
        }
    }
    let fourier = Fourier::new();
    let before = State::new(&run.w, &fourier);
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut partial = vec![0.0; run.w.len()];
    let change = training_step(&mut run, &mut version, &mut partial)?;
    for (actual, expected) in
        [(change.input.as_flattened(), &total[..count]), (change.classifier.as_flattened(), &total[run.w.len()..])]
    {
        assert!(actual.iter().zip(expected).all(|(left, right)| (left - right).abs() < 1e-12));
    }
    let after = State::new(&run.w, &fourier);
    let mut totals = vec![Growth::default(); before.coordinates.len()];
    before.attribute(&after, rate, &change, &fourier, &mut totals)?;
    let powers: Vec<_> = before.coordinates.iter().map(Coordinates::energy).collect();
    assert_eq!(after.summarize(0, 1, &powers, &totals)?.len(), (P - 1) / 2);
    assert!(totals.iter().any(|record| record.falling == 1));
    assert!(totals.iter().any(|record| record.falling == 0));
    Ok(())
}
