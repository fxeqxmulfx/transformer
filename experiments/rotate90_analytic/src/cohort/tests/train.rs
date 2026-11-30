//! The training kernel against the single-model engine and against plain Rust FP64.
use super::*;
use crate::cohort::plain::{Adam, Plain};

/// An engine that has made `steps` updates and then a backward pass on the next batch.
fn backward(mask: u16, steps: u32) -> Result<(Engine, Vec<f32>, Vec<Row>)> {
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let mut engine = Engine::new(Arm::Grid(Placement(mask)), 11)?;
    let mut batch = Vec::new();
    for step in 1..=steps + 1 {
        batch = sampler.next().iter().map(|&i| split.train[i]).collect();
        engine.forward(&batch)?;
        engine.backward(batch.len())?;
        if step <= steps {
            engine.update(step, AdamW::ABMOD32_FAST)?;
        }
    }
    let params = engine.params.read()?;
    Ok((engine, params, batch))
}

/// The first place where two lists differ in bits.
fn differ(got: &[f32], want: &[f32]) -> Option<usize> {
    assert_eq!(got.len(), want.len());
    (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_train_rows_match_the_single_model_engine() -> Result<()> {
    let masks = [
        0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 12, 28, 48, 31, 27, 448, 511,
    ];
    // The tenth batch of an epoch has 48 rows.
    for steps in [0, 3, 9] {
        let mut engines = Vec::new();
        let mut params = Vec::new();
        let mut batch = Vec::new();
        for &mask in &masks {
            let (engine, weights, rows) = backward(mask, steps)?;
            params.extend(weights);
            engines.push(engine);
            batch = rows;
        }
        let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
        let mut cohort = Cohort::new(&placements)?;
        cohort.params.write(&params)?;
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        let launch = batches.at(0);
        let n = batch.len();
        cohort.unit()?;
        cohort.train(launch)?;
        let inputs = cohort.rows.inputs.read()?;
        let hidden = cohort.rows.hidden.read()?;
        let dlogits = cohort.rows.dlogits.read()?;
        let dpre = cohort.rows.dpre.read()?;
        let draw = cohort.rows.draw.read()?;
        for (slot, &mask) in masks.iter().enumerate() {
            let want = engines[slot].rows(n)?;
            let rows = |all: &[f32], stride: usize, width: usize| -> Vec<f32> {
                let first = slot * gpu::TRAIN_ROWS * stride;
                (0..n)
                    .flat_map(|row| all[first + row * stride..][..width].to_vec())
                    .collect()
            };
            for (name, got, want, width) in [
                ("input", rows(&inputs, 32, 32), want.input, 32),
                ("hidden", rows(&hidden, 32, 32), want.hidden, 32),
                (
                    "dlogits",
                    rows(&dlogits, gpu::CLASS_ROW, P),
                    want.dlogits,
                    P,
                ),
                ("dpre", rows(&dpre, 32, 32), want.dpre, 32),
                ("draw", rows(&draw, 32, 32), want.draw, 32),
            ] {
                if let Some(at) = differ(&got, &want) {
                    let wrong = (0..got.len())
                        .filter(|&i| got[i].to_bits() != want[i].to_bits())
                        .count();
                    panic!(
                        "steps {steps} mask {mask} {name}: {wrong} of {} differ, first row {} column {}: {} and {}",
                        got.len(),
                        at / width,
                        at % width,
                        got[at],
                        want[at]
                    );
                }
            }
        }
        println!("steps {steps}: {n} rows of {} masks agree", masks.len());
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA; prints timings"]
fn gpu_train_time() -> Result<()> {
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
    for (first, slots) in [(0, 128), (384, 128)] {
        let placements: Vec<_> = (0..slots).map(|m| Placement(first + m as u16)).collect();
        let mut cohort = Cohort::new(&placements)?;
        let initial = crate::data::initial(11, 32, 1);
        let params: Vec<f32> = (0..slots).flat_map(|_| initial.iter().copied()).collect();
        cohort.params.write(&params)?;
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        let launch = batches.at(0);
        cohort.unit()?;
        cohort.train(launch)?;
        let start = cohort.cuda.timed_event()?;
        let stop = cohort.cuda.timed_event()?;
        start.record()?;
        for _ in 0..20 {
            cohort.train(launch)?;
        }
        stop.record()?;
        stop.sync()?;
        let us = 1e6 * stop.duration_since(&start)?.as_secs_f64() / 20.0;
        println!(
            "masks {first}..+{slots}: {us:.1} us, {:.3} us per model",
            us / slots as f64
        );
    }
    Ok(())
}

/// The five equations of `check`: one has equal operands, and two words are also targets.
const EQUATIONS: [Row; 5] = [[0, 1, 0], [7, 7, 1], [14, 2, 7], [3, 5, 20], [96, 1, 96]];

/// The FP64 gradient against central differences of the FP64 loss in `check`, which is written
/// separately. Every switch is on in some mask and off in another.
#[test]
fn plain_gradient_matches_central_differences() {
    let initial: Vec<f64> = crate::data::initial(11, 32, 1)
        .into_iter()
        .map(f64::from)
        .collect();
    for mask in (0..Placement::COUNT).filter(|m| m % 7 == 0 || m.is_power_of_two()) {
        let placement = Placement(mask);
        let gradient = Plain::new(placement, initial.clone()).gradient(&EQUATIONS);
        let loss = |p: &[f64]| -> f64 {
            let rows = EQUATIONS.iter().map(|row| {
                let z = crate::check::grid_scores(placement, p, row);
                let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                max - z[row[2] as usize] + z.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
            });
            rows.sum::<f64>() / EQUATIONS.len() as f64
        };
        let direct = Plain::new(placement, initial.clone()).loss(&EQUATIONS);
        assert!((direct - loss(&initial)).abs() < 1e-12);
        let mut p = initial.clone();
        for i in (0..p.len()).step_by(59) {
            let step = 1e-6;
            p[i] = initial[i] + step;
            let plus = loss(&p);
            p[i] = initial[i] - step;
            let minus = loss(&p);
            p[i] = initial[i];
            let difference = (plus - minus) / (2.0 * step);
            let error = (difference - gradient[i]).abs();
            assert!(
                error < 1e-8 + 1e-6 * gradient[i].abs(),
                "mask {mask} parameter {i}: {difference} and {}",
                gradient[i]
            );
        }
    }
}

/// The FP64 AdamW against a hand-computed second step.
#[test]
fn plain_adamw_matches_the_definition() {
    let mut adam = Adam::new(1);
    let mut p = [2.0];
    adam.update(&mut p, &[0.5], 1, 0.1, 0.01);
    let first =
        2.0 * (1.0 - 0.01 * 0.01) - 0.01 * (0.05 / 0.1) / ((0.02_f64 * 0.25 / 0.02).sqrt() + 1e-8);
    assert!((p[0] - first).abs() < 1e-12);
    adam.update(&mut p, &[-1.0], 2, 0.1, 0.01);
    let m = 0.9 * 0.05 - 0.1;
    let v: f64 = 0.98 * 0.005 + 0.02;
    let rate = 0.02;
    let second = first * (1.0 - rate * 0.01)
        - rate / (1.0 - 0.81) * m / ((v / (1.0 - 0.98 * 0.98)).sqrt() + 1e-8);
    assert!((p[0] - second).abs() < 1e-12);
}

/// The largest error and the largest magnitude of some values.
pub(super) fn spans(got: &[f32], want: &[f64]) -> (f64, f64) {
    let error = |(g, w): (&f32, &f64)| (f64::from(*g) - w).abs();
    let size = want.iter().fold(0.0_f64, |size, v| size.max(v.abs()));
    (got.iter().zip(want).map(error).fold(0.0, f64::max), size)
}

/// Every row of the training kernel against plain Rust FP64.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_train_rows_match_plain_rust_f64() -> Result<()> {
    let masks = [
        0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 12, 28, 48, 31, 27, 448, 511,
    ];
    for steps in [0, 9, 40] {
        let mut params = Vec::new();
        let mut batch = Vec::new();
        for &mask in &masks {
            let (_, weights, rows) = backward(mask, steps)?;
            params.push(weights);
            batch = rows;
        }
        let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
        let mut cohort = Cohort::new(&placements)?;
        cohort.params.write(&params.concat())?;
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        let launch = batches.at(0);
        let n = batch.len();
        cohort.unit()?;
        cohort.train(launch)?;
        let inputs = cohort.rows.inputs.read()?;
        let hidden = cohort.rows.hidden.read()?;
        let dlogits = cohort.rows.dlogits.read()?;
        let dpre = cohort.rows.dpre.read()?;
        let draw = cohort.rows.draw.read()?;
        let mut worst = [0.0_f64; 5];
        for (slot, &mask) in masks.iter().enumerate() {
            let p = params[slot].iter().map(|&v| f64::from(v)).collect();
            let plain = Plain::new(Placement(mask), p);
            let mut spread = [(0.0_f64, 0.0_f64); 5];
            for (r, row) in batch.iter().enumerate() {
                let want = plain.pass(row, n);
                let at = slot * gpu::TRAIN_ROWS + r;
                let row = |all: &[f32]| all[32 * at..][..32].to_vec();
                let rows = [
                    spans(&row(&inputs), &want.input),
                    spans(&row(&hidden), &want.hidden),
                    spans(&dlogits[gpu::CLASS_ROW * at..][..P], &want.dlogits),
                    spans(&row(&dpre), &want.dpre),
                    spans(&row(&draw), &want.draw),
                ];
                for (all, (error, size)) in spread.iter_mut().zip(rows) {
                    *all = (all.0.max(error), all.1.max(size));
                }
            }
            for (worst, (error, size)) in worst.iter_mut().zip(spread) {
                *worst = worst.max(error / size);
            }
        }
        println!(
            "steps {steps}: largest errors of input, hidden, dlogits, dpre, draw {}",
            worst.map(|v| format!("{v:.1e}")).join(", ")
        );
        assert!(worst.iter().all(|&error| error < 3e-6), "{worst:?}");
    }
    Ok(())
}

/// Masks with every switch both on and off, and every path of the embedding's gradient.
const MASKS: [u16; 21] = [
    0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 12, 28, 48, 31, 27, 129, 130, 131, 448, 511,
];

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_gradients_match_the_single_model_engine() -> Result<()> {
    for steps in [0, 3, 9] {
        let mut engines = Vec::new();
        let mut params = Vec::new();
        let mut batch = Vec::new();
        for &mask in &MASKS {
            let (engine, weights, rows) = backward(mask, steps)?;
            params.extend(weights);
            engines.push(engine);
            batch = rows;
        }
        let placements: Vec<_> = MASKS.iter().map(|&m| Placement(m)).collect();
        let mut cohort = Cohort::new(&placements)?;
        cohort.params.write(&params)?;
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        let launch = batches.at(0);
        cohort.unit()?;
        cohort.train(launch)?;
        cohort.update::<true>(launch, &Scalars::new(1, AdamW::ABMOD32_FAST))?;
        let gradients = cohort.gradients.read()?;
        for (slot, &mask) in MASKS.iter().enumerate() {
            let want = engines[slot].gradients.read()?;
            let got = &gradients[slot * gpu::PARAMETERS..][..gpu::PARAMETERS];
            if let Some(at) = differ(got, &want) {
                let wrong = (0..got.len())
                    .filter(|&i| got[i].to_bits() != want[i].to_bits())
                    .count();
                panic!(
                    "steps {steps} mask {mask}: {wrong} of {} differ, first at {at}: {} and {}",
                    got.len(),
                    got[at],
                    want[at]
                );
            }
        }
        println!(
            "steps {steps}: {} gradients of {} masks agree",
            gpu::PARAMETERS,
            MASKS.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_updates_match_the_single_model_engine() -> Result<()> {
    let steps = 12;
    let split = Split::new(11);
    // Weights after each update by the single-model engine, for every mask.
    let mut expected = Vec::new();
    for &mask in &MASKS {
        let mut sampler = Sampler::new(11);
        let mut engine = Engine::new(Arm::Grid(Placement(mask)), 11)?;
        let mut history = Vec::new();
        for step in 1..=steps {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            engine.forward(&batch)?;
            engine.backward(batch.len())?;
            engine.update(step, AdamW::ABMOD32_FAST)?;
            history.push(engine.params.read()?);
        }
        expected.push(history);
    }
    let placements: Vec<_> = MASKS.iter().map(|&m| Placement(m)).collect();
    let mut cohort = Cohort::new(&placements)?;
    let initial = crate::data::initial(11, 32, 1);
    let params: Vec<f32> = MASKS.iter().flat_map(|_| initial.iter().copied()).collect();
    cohort.params.write(&params)?;
    cohort.unit()?;
    let mut sampler = Sampler::new(11);
    for step in 1..=steps {
        let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        let launch = batches.at(0);
        cohort.train(launch)?;
        cohort.update::<false>(launch, &Scalars::new(step, AdamW::ABMOD32_FAST))?;
        let params = cohort.params.read()?;
        for (slot, &mask) in MASKS.iter().enumerate() {
            let got = &params[slot * gpu::PARAMETERS..][..gpu::PARAMETERS];
            let want = &expected[slot][step as usize - 1];
            if let Some(at) = differ(got, want) {
                panic!(
                    "mask {mask} step {step} parameter {at}: {} and {}",
                    got[at], want[at]
                );
            }
        }
    }
    println!("{steps} updates of {} masks agree", MASKS.len());
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_gradients_match_plain_rust_f64() -> Result<()> {
    for steps in [0, 9, 40] {
        let mut params = Vec::new();
        let mut batch = Vec::new();
        for &mask in &MASKS {
            let (_, weights, rows) = backward(mask, steps)?;
            params.push(weights);
            batch = rows;
        }
        let placements: Vec<_> = MASKS.iter().map(|&m| Placement(m)).collect();
        let mut cohort = Cohort::new(&placements)?;
        cohort.params.write(&params.concat())?;
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        let launch = batches.at(0);
        cohort.unit()?;
        cohort.train(launch)?;
        cohort.update::<true>(launch, &Scalars::new(1, AdamW::ABMOD32_FAST))?;
        let gradients = cohort.gradients.read()?;
        let mut worst = 0.0_f64;
        for (slot, &mask) in MASKS.iter().enumerate() {
            let p = params[slot].iter().map(|&v| f64::from(v)).collect();
            let want = Plain::new(Placement(mask), p).gradient(&batch);
            let got = &gradients[slot * gpu::PARAMETERS..][..gpu::PARAMETERS];
            let (error, size) = spans(got, &want);
            worst = worst.max(error / size);
        }
        println!("steps {steps}: largest error of a gradient, of the largest value {worst:.1e}");
        assert!(worst < 3e-6);
    }
    Ok(())
}

/// Training in plain Rust FP64 beside the GPU from the same weights.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_updates_match_plain_rust_f64() -> Result<()> {
    let steps = 12;
    let split = Split::new(11);
    let placements: Vec<_> = MASKS.iter().map(|&m| Placement(m)).collect();
    let mut cohort = Cohort::new(&placements)?;
    let initial = crate::data::initial(11, 32, 1);
    let params: Vec<f32> = MASKS.iter().flat_map(|_| initial.iter().copied()).collect();
    cohort.params.write(&params)?;
    cohort.unit()?;
    let exact: Vec<f64> = initial.iter().map(|&v| f64::from(v)).collect();
    let mut plain: Vec<_> = MASKS
        .iter()
        .map(|_| (exact.clone(), Adam::new(exact.len())))
        .collect();
    let mut sampler = Sampler::new(11);
    for step in 1..=steps {
        let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        let launch = batches.at(0);
        cohort.train(launch)?;
        cohort.update::<false>(launch, &Scalars::new(step, AdamW::ABMOD32_FAST))?;
        let params = cohort.params.read()?;
        let mut worst = (0.0_f64, 0.0_f64, 0);
        let mut mean = 0.0;
        for (slot, ((p, adam), &mask)) in plain.iter_mut().zip(&MASKS).enumerate() {
            let gradient = Plain::new(Placement(mask), p.clone()).gradient(&batch);
            adam.update(p, &gradient, step, 0.1, 0.0001);
            let got = &params[slot * gpu::PARAMETERS..][..gpu::PARAMETERS];
            let (error, size) = spans(got, p);
            let squares: f64 = got
                .iter()
                .zip(p.iter())
                .map(|(g, w)| (f64::from(*g) - w).powi(2))
                .sum();
            mean += squares.sqrt() / (p.len() as f64).sqrt();
            if error / size > worst.0 {
                worst = (error / size, error, mask);
            }
        }
        println!(
            "step {step}: largest parameter error {:.1e} of the largest value ({:.1e}, mask {}), mean rms {:.1e}",
            worst.0,
            worst.1,
            worst.2,
            mean / MASKS.len() as f64
        );
        // Adam divides by the gradient's own size, so a tiny gradient is a tiny denominator.
        assert!(worst.0 < 1e-4 && mean / (MASKS.len() as f64) < 1e-6);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA; prints timings"]
fn gpu_update_time() -> Result<()> {
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
    let scalars = Scalars::new(1, AdamW::ABMOD32_FAST);
    for (first, slots) in [(0, 128), (384, 128), (0, 512)] {
        let placements: Vec<_> = (0..slots).map(|m| Placement(first + m as u16)).collect();
        let mut cohort = Cohort::new(&placements)?;
        let initial = crate::data::initial(11, 32, 1);
        let params: Vec<f32> = (0..slots).flat_map(|_| initial.iter().copied()).collect();
        cohort.params.write(&params)?;
        cohort.moments.zero()?;
        cohort.variances.zero()?;
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        let launch = batches.at(0);
        cohort.unit()?;
        cohort.train(launch)?;
        cohort.update::<false>(launch, &scalars)?;
        let times = [(); 2].map(|()| cohort.cuda.timed_event());
        let [start, stop] = times;
        let (start, stop) = (start?, stop?);
        start.record()?;
        for _ in 0..20 {
            cohort.update::<false>(launch, &scalars)?;
        }
        stop.record()?;
        stop.sync()?;
        let us = 1e6 * stop.duration_since(&start)?.as_secs_f64() / 20.0;
        println!(
            "update, masks {first}..+{slots}: {us:.1} us, {:.3} us per model",
            us / slots as f64
        );
        start.record()?;
        for _ in 0..20 {
            cohort.train(launch)?;
            cohort.update::<false>(launch, &scalars)?;
        }
        stop.record()?;
        stop.sync()?;
        let us = 1e6 * stop.duration_since(&start)?.as_secs_f64() / 20.0;
        println!(
            "train and update, masks {first}..+{slots}: {us:.1} us, {:.3} us per model",
            us / slots as f64
        );
    }
    Ok(())
}
