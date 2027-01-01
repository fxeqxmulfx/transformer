//! Seed selection for fixed-step addition and random searches for the Fast profile.

use crate::data::{P, Random, Task, initial_stream};
use crate::train::*;
use crate::{Outcome, list, on_engine};
use std::time::Instant;

/// Sum the 16 nonnegative radial numerators used by the first width-32
/// embedding row. A prefix reaching the incumbent cannot improve it.
fn radial_sum(seed: u32, cutoff: u32) -> u32 {
    let mut stream = initial_stream(seed);
    let mut total = 0;
    for _ in 0..16 {
        total += (stream.next() >> 40) as u32;
        stream.next();
        if total >= cutoff {
            break;
        }
    }
    total
}

/// For the exact Box–Muller row, -log(1-u) ≥ u gives
/// squared norm ≥ radial_sum / (16 × 2^24) at initial variance 1/32.
pub fn initial_radius(arguments: &[String]) -> Outcome {
    let first = list::<u32>(arguments, "from", "0")[0];
    let last = list::<u32>(arguments, "to", "4294967295")[0];
    if first > last {
        return Err("choose a nonempty seed range".into());
    }
    let mut minimum = u32::MAX;
    let mut witness = first;
    for seed in first..=last {
        let candidate = radial_sum(seed, minimum);
        if candidate < minimum {
            minimum = candidate;
            witness = seed;
        }
    }
    println!("seeds,minimum_radial_numerator,seed,denominator");
    println!("{},{minimum},{witness},{}", u64::from(last) + 1 - u64::from(first), 16 << 24);
    Ok(())
}

/// Select difficult addition splits using only training frequencies. The
/// original seed still sets both the shuffle and the initial parameters.
pub fn rare_splits(arguments: &[String]) -> Outcome {
    let first = list(arguments, "from", "0")[0];
    let last = list(arguments, "to", "65535")[0];
    let count = list::<usize>(arguments, "count", "8")[0];
    if first > last || count == 0 {
        return Err("choose a nonempty seed range and a positive count".into());
    }
    let mut smallest = std::collections::BinaryHeap::new();
    for seed in first..=last {
        let (training, held) = Task::Addition.split(seed);
        let mut frequencies = [[0_u16; P]; 3];
        for row in training {
            for (counts, index) in frequencies.iter_mut().zip(row) {
                counts[index as usize] += 1;
            }
        }
        let mut minimum = (u16::MAX, [0; 3], [0; 3]);
        for row in held {
            let counts = std::array::from_fn(|position| frequencies[position][row[position] as usize]);
            minimum = minimum.min((counts.iter().sum(), row, counts));
        }
        let (total, row, counts) = minimum;
        smallest.push((total, seed, row, counts));
        if smallest.len() > count {
            smallest.pop();
        }
    }
    println!("seed,total,left,right,answer,left_count,right_count,answer_count");
    for (total, seed, [left, right, answer], [left_count, right_count, answer_count]) in smallest.into_sorted_vec() {
        println!("{seed},{total},{left},{right},{answer},{left_count},{right_count},{answer_count}");
    }
    Ok(())
}

pub fn search(args: &[String]) -> Outcome {
    let seconds: u64 = list(args, "seconds", "300")[0];
    let salt: u64 = list(args, "salt", "1")[0];
    let most: usize = list(args, "weights", "20000")[0];
    let eps: Vec<f64> = list(args, "eps", "1e-8");
    let ds: Vec<usize> = list(args, "d", "16,20,24,28,32,40,48,64");
    let depths: Vec<usize> = list(args, "depth", "1,2,3,4,6");
    let budgets: Vec<usize> = list(args, "budget", "300,400,500,600");
    let peaks: Vec<f64> = list(args, "peak", "0.05,0.06,0.08,0.1,0.13,0.17,0.22");
    let start = Instant::now();
    on_engine(u64::MAX, move |i| {
        if start.elapsed().as_secs() >= seconds {
            return false;
        }
        let mut rng = Random(salt.wrapping_mul(0x9e3779b97f4a7c15) ^ (i << 20));
        fn pick<T: Copy>(v: &[T], rng: &mut Random) -> T {
            v[(rng.next() % v.len() as u64) as usize]
        }
        let (d, depth) = (pick(&ds, &mut rng), pick(&depths, &mut rng));
        if 97 * d + depth * d * d > most {
            return true;
        }
        let seed = 1 + (rng.next() % 1000) as u32;
        let c = Cfg {
            d,
            depth,
            split: seed,
            seed,
            budget: pick(&budgets, &mut rng),
            schedule: ["wsd", "cosine", "flat-cosine"][(rng.next() % 3) as usize].to_string(),
            optimizer: Optimizer::AdamWithWeightDecay,
            peak: pick(&peaks, &mut rng),
            b1: pick(&[0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9], &mut rng),
            b2: pick(&[0.9, 0.95, 0.98, 0.99, 0.995], &mut rng),
            eps: pick(&eps, &mut rng),
            wde: pick(&[0.0, 1e-4, 1e-3, 1e-2, 0.03, 0.1], &mut rng),
            wdf: pick(&[0.0, 1e-4, 1e-3, 1e-2, 0.03, 0.1], &mut rng),
        };
        let mut r = Run::new(&c);
        if let Some(t) = r.first_perfect(|t, loss| 2 * t != c.budget || loss < 4.0) {
            let cost = 1e-6 * (t * t) as f64 * (r.model.size() + 1000) as f64;
            println!("{cost:.0} first={t} weights={} {c} margin={:.3}", r.model.size(), r.margin());
        }
        true
    })
}

/// Search W32 Fast AdamW seeds, stopping at the first perfect held-out score.
pub fn fast(args: &[String]) -> Outcome {
    let (from, to): (u32, u32) = (list(args, "from", "1")[0], list(args, "to", "1000")[0]);
    let depths: Vec<usize> = list(args, "depth", "2,3,4");
    let cap: usize = list(args, "cap", "700")[0];
    let n = depths.len() as u64;
    on_engine(u64::from(to - from) * n, move |i| {
        let (seed, depth) = (from + (i / n) as u32, depths[(i % n) as usize]);
        let c = Cfg::fast(depth, seed);
        let mut r = Run::new(&c);
        if let Some(t) = r.first_perfect(|t, loss| t < cap && (4 * t != 3 * cap || loss < 2.5)) {
            let cost = 1e-6 * (t * t) as f64 * (r.model.size() + 1000) as f64;
            println!("{cost:.0} first={t} weights={} {c} margin={:.4}", r.model.size(), r.margin());
        }
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial_with_variance;

    #[test]
    fn radial_prefix_preserves_the_minimum_and_bounds_the_actual_row() {
        let mut best = u32::MAX;
        for seed in (0..1024).chain([u32::MAX, 1_084_097_949]) {
            let full = radial_sum(seed, u32::MAX);
            assert_eq!(radial_sum(seed, best).min(best), full.min(best));
            best = best.min(full);
            let row = initial_with_variance(seed, 32, 1.0 / 32.0);
            let mean = f64::from(full) / f64::from(16 << 24);
            assert!(row.iter().map(|weight| weight * weight).sum::<f64>() >= -(-mean).ln_1p());
        }
        assert_eq!(best, 27_951_410);
    }
}
