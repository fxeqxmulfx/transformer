//! The kernel that closes an update against the same steps in plain Rust FP64.
use super::*;
use crate::data::BATCH;
use crate::random::Random;

const SLOTS: usize = 6;

/// What a slot has done so far.
#[derive(Clone, Default)]
struct Slot {
    done: bool,
    peak: Option<u32>,
    best: Vec<f32>,
    log: Vec<(u32, f64)>,
}

/// The sum of the losses in FP64, as the single-model engine adds them.
fn total(losses: &[f32]) -> f64 {
    let mut total = 0.0;
    for batch in losses.chunks(BATCH) {
        total += batch.iter().map(|&v| f64::from(v)).sum::<f64>();
    }
    total
}

impl Slot {
    fn close(&mut self, hits: u32, losses: &[f32], params: &[f32]) {
        if self.done {
            return;
        }
        let total = total(losses);
        self.log.push((hits, total));
        if self.peak.is_none_or(|peak| hits > peak) {
            self.peak = Some(hits);
            self.best = params.to_vec();
        }
        self.done = !total.is_finite() || hits == HALF as u32;
    }
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_finish_matches_plain_rust_f64() -> Result<()> {
    let full = HALF as u32;
    // Right answers of each slot after each update. Slot 1 answers all at the last update,
    // slots 2 and 3 meet a loss that is not finite, and slot 4 is done before the first.
    let hits = [
        [5, 0, 3, 2, 9, 4000],
        [5, 0, 4, 1, 9, 4655],
        [7, 1, 9, 2, 9, 4655],
        [6, full, 9, 9, 9, 4600],
    ];
    let mut cohort = Cohort::new(&[Placement(0); SLOTS])?;
    let mut live = vec![0; SLOTS];
    live[4] = gpu::DONE;
    cohort.live.write(&live)?;
    cohort.best.zero()?;
    cohort.hits.zero()?;
    let mut rng = Random(0x66696e697368);
    let mut slots = vec![Slot::default(); SLOTS];
    slots[4].done = true;
    let mut order_matters = false;
    for (column, hits) in hits.iter().enumerate() {
        let mut losses = Vec::new();
        for slot in 0..SLOTS {
            // Magnitudes from 1e-5 to 1e5, so that the order of the sum shows in its bits.
            let mut rows: Vec<f32> = rng.normals(HALF, 4.0).iter().map(|v| v.exp()).collect();
            if (slot, column) == (2, 1) {
                rows[700] = f32::NAN;
            }
            if (slot, column) == (3, 2) {
                rows[4000] = f32::INFINITY;
            }
            let backwards: f64 = rows.iter().rev().map(|&v| f64::from(v)).sum();
            order_matters |= backwards.to_bits() != total(&rows).to_bits();
            losses.extend(rows);
            losses.resize((slot + 1) * PADDED, f32::NAN);
        }
        let params = rng.normals(SLOTS * gpu::PARAMETERS, 1.0);
        cohort.losses.write(&losses)?;
        cohort.params.write(&params)?;
        cohort.hits.write(hits)?;
        cohort.finish(HALF, column as u32)?;
        for (slot, state) in slots.iter_mut().enumerate() {
            let rows = &losses[slot * PADDED..][..HALF];
            let weights = &params[slot * gpu::PARAMETERS..][..gpu::PARAMETERS];
            state.close(hits[slot], rows, weights);
        }
        let left = cohort.hits.read()?;
        for (slot, state) in slots.iter().enumerate() {
            // A finished slot keeps its count, as nothing reads it.
            let zero = state.log.len() == column + 1;
            assert_eq!(left[slot], if zero { 0 } else { hits[slot] }, "slot {slot}");
        }
    }
    assert!(order_matters);
    let (totals, counts) = (cohort.totals.read()?, cohort.counts.read()?);
    let (best, live) = (cohort.best.read()?, cohort.live.read()?);
    for (slot, state) in slots.iter().enumerate() {
        for (column, &(count, total)) in state.log.iter().enumerate() {
            let at = slot * CHUNK as usize + column;
            assert_eq!(counts[at], count, "slot {slot}");
            if total.is_nan() {
                assert!(totals[at].is_nan());
            } else {
                assert_eq!(totals[at].to_bits(), total.to_bits(), "slot {slot}");
            }
        }
        assert_eq!(live[slot] & gpu::DONE != 0, state.done, "slot {slot}");
        if !state.best.is_empty() {
            let got = &best[slot * gpu::PARAMETERS..][..gpu::PARAMETERS];
            assert!(got == state.best, "slot {slot}");
        }
    }
    let lengths: Vec<_> = slots.iter().map(|slot| slot.log.len()).collect();
    assert_eq!(lengths, [4, 4, 2, 3, 0, 4]);
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA; prints timings"]
fn gpu_update_phases_time() -> Result<()> {
    let masks: Vec<_> = (0..128).map(Placement).collect();
    let mut trainer = Trainer::new(11, 40, masks.len(), crate::AdamW::ABMOD32_FAST)?;
    trainer.begin(&masks)?;
    trainer.advance(1, 40)?;
    let cohort = &trainer.cohort;
    let batch = trainer.batches.at(0);
    let scalars = &trainer.scalars[20];
    let time = |name: &str, launch: &dyn Fn() -> Result<()>| -> Result<()> {
        let (start, stop) = (cohort.cuda.timed_event()?, cohort.cuda.timed_event()?);
        launch()?;
        start.record()?;
        for _ in 0..20 {
            launch()?;
        }
        stop.record()?;
        stop.sync()?;
        let us = 1e6 * stop.duration_since(&start)?.as_secs_f64() / 20.0;
        println!(
            "{name}: {us:.1} us, {:.3} us per model",
            us / masks.len() as f64
        );
        Ok(())
    };
    time("train", &|| cohort.train(batch))?;
    time("update", &|| cohort.update::<false>(batch, scalars))?;
    time("score", &|| {
        cohort.score(&cohort.live, &trainer.heldout, HALF)
    })?;
    time("finish", &|| cohort.finish(HALF, 0))?;
    Ok(())
}
