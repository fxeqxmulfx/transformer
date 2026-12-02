//! Count short-batch positions after the original 2,000-update schedule.
#[allow(dead_code)]
#[path = "../src/data.rs"]
mod data;
include!(env!("ROTATE90_SAMPLER_MODULE"));

use data::{BATCH, HALF, Sampler};

fn main() {
    const SEED: u32 = 17;
    const COMPLETED_UPDATES: usize = 2000;
    const CHECKPOINT_EPOCHS: [usize; 4] = [1, 10, 97, 970];

    let batches = HALF.div_ceil(BATCH);
    let short_length = HALF - (batches - 1) * BATCH;
    assert_eq!(COMPLETED_UPDATES % batches, 0);
    let mut sampler = Sampler::new(SEED);
    for _ in 0..COMPLETED_UPDATES {
        sampler.next();
    }

    let mut counts = vec![0_u64; HALF];
    println!("epochs,missing,max_count,squared_counts,squared_discrepancy");
    for epoch in 1..=CHECKPOINT_EPOCHS[CHECKPOINT_EPOCHS.len() - 1] {
        for _ in 1..batches {
            assert_eq!(sampler.next().len(), BATCH);
        }
        let short_batch = sampler.next();
        assert_eq!(short_batch.len(), short_length);
        for &position in short_batch {
            counts[position] += 1;
        }

        if CHECKPOINT_EPOCHS.contains(&epoch) {
            let occurrences: u64 = counts.iter().sum();
            assert_eq!(occurrences, (epoch * short_length) as u64);
            let squared_counts: u64 = counts.iter().map(|&count| count * count).sum();
            let missing = counts.iter().filter(|&&count| count == 0).count();
            let max_count = counts.iter().copied().max().unwrap();
            let denominator = occurrences * occurrences;
            let numerator = HALF as u64 * squared_counts - denominator;
            println!("{epoch},{missing},{max_count},{squared_counts},{numerator}/{denominator}");
        }
    }
}
