//! Random search for the cheapest run that reaches a perfect held-out score.

use crate::data::Random;
use crate::train::*;
use crate::{Outcome, list, on_engine};
use std::time::Instant;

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

/// Seeds of the bare `capri-mini` command: W32, Fast AdamW, stopped at the first perfect held-out score.
pub fn fast(args: &[String]) -> Outcome {
    let (from, to): (u32, u32) = (list(args, "from", "1")[0], list(args, "to", "1000")[0]);
    let depths: Vec<usize> = list(args, "depth", "2,3,4");
    let cap: usize = list(args, "cap", "700")[0];
    let n = depths.len() as u64;
    on_engine(u64::from(to - from) * n, move |i| {
        let (seed, depth) = (from + (i / n) as u32, depths[(i % n) as usize]);
        let c = Cfg {
            d: 32,
            depth,
            split: seed,
            seed,
            budget: 20000,
            schedule: "fast".into(),
            peak: 0.1,
            b1: 0.9,
            b2: 0.98,
            eps: 1e-8,
            wde: 1e-4,
            wdf: 1e-4,
        };
        let mut r = Run::new(&c);
        if let Some(t) = r.first_perfect(|t, loss| t < cap && (4 * t != 3 * cap || loss < 2.5)) {
            let cost = 1e-6 * (t * t) as f64 * (r.model.size() + 1000) as f64;
            println!("{cost:.0} first={t} weights={} {c} margin={:.4}", r.model.size(), r.margin());
        }
        true
    })
}
