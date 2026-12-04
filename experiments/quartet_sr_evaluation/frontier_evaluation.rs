//! Single-thread paired accuracy and complete decoded-encoding latency.
use super::{
    Grids, Moments, Rng, dot,
    frontier::{candidates, encode},
};
use std::{hint::black_box, time::Instant};
#[path = "frontier_records.rs"]
mod records;

#[derive(Clone, Copy, Default)]
struct Observation {
    us: f64,
    loss: f64,
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_unstable_by(f64::total_cmp);
    let n = times.len();
    (times[n / 2] + times[(n - 1) / 2]) / 2.
}

fn summary(method: &[Observation], ids: &[usize]) -> (f64, Moments) {
    let mut loss = Moments::default();
    let mut times = Vec::with_capacity(ids.len());
    for &i in ids {
        loss.add(method[i].loss);
        times.push(method[i].us);
    }
    (median(&mut times), loss)
}

fn dominates(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0 <= b.0 && a.1 <= b.1 && (a.0 < b.0 || a.1 < b.1)
}

pub fn run() {
    let args: Vec<_> = std::env::args().skip(2).collect();
    assert!(
        (4..=6).contains(&args.len()),
        "--frontier PAIRS ROWS SEED SUITE [RECORD_DIR [INDEX/COUNT|report]]"
    );
    let report = args.get(5).is_some_and(|s| s == "report");
    let (shard, workers) = match args.get(5).map(String::as_str) {
        Some(mode) if !report => {
            let (i, n) = mode
                .split_once('/')
                .expect("expected zero-based shard/count");
            (i.parse::<usize>().unwrap(), n.parse::<usize>().unwrap())
        }
        _ => (0, 1),
    };
    assert!(shard < workers);
    let directory = args.get(4).map(|d| records::directory(d, &args));
    let pairs: usize = args[0].parse().unwrap();
    let n: usize = args[1].parse().unwrap();
    let seed: u64 = args[2].parse().unwrap();
    assert!(
        pairs >= 2
            && n > 0
            && matches!(
                args[3].as_str(),
                "fixed" | "quick" | "full" | "extended" | "lanes"
            )
    );
    let methods = candidates(&args[3]);
    let grids = Grids::new();
    let mut inputs = Rng(seed);
    let mut coins = Rng(seed ^ 0x984ea541ab8093a3);
    let mut order_rng = Rng(seed ^ 0xa721839e534fb786);
    let mut observations = vec![Vec::with_capacity(pairs); methods.len()];
    for t in 0..=pairs {
        let rows: Vec<_> = (0..2 * n).map(|_| inputs.gaussian()).collect();
        let target: Vec<_> = rows[..n]
            .iter()
            .flat_map(|r| rows[n..].iter().map(move |c| dot(r, c)))
            .collect();
        let row_seed = coins.next_word();
        let mut order: Vec<_> = (0..methods.len()).collect();
        for k in (1..order.len()).rev() {
            order.swap(k, order_rng.next_word() as usize % (k + 1));
        }
        if (t > 0 && (t - 1) % workers != shard) || (t == 0 && report) {
            continue;
        }
        let mut record = directory
            .as_ref()
            .filter(|_| t != 0)
            .map(|dir| records::Record::open(dir, t, methods.len(), report));
        for m in order {
            if let Some(saved) = record.as_ref().and_then(|r| r.values[m]) {
                observations[m].push(saved);
                continue;
            }
            assert!(
                !report,
                "missing matrix pair {t}, method {}",
                methods[m].name()
            );
            let start = Instant::now();
            let draw = black_box(encode(methods[m], black_box(&rows), row_seed, &grids));
            let us = start.elapsed().as_secs_f64() * 1e6;
            if t == 0 {
                continue;
            }
            let est = draw[..n]
                .iter()
                .flat_map(|r| draw[n..].iter().map(move |c| dot(r, c)));
            let loss =
                est.zip(&target).map(|(e, y)| (e - y).powi(2)).sum::<f64>() / target.len() as f64;
            assert!(
                loss.is_finite() && us.is_finite() && us > 0.,
                "invalid measurement for {}",
                methods[m].name()
            );
            let measured = Observation { us, loss };
            if let Some(checkpoint) = record.as_mut() {
                checkpoint.save(m, measured);
            }
            observations[m].push(measured);
        }
    }
    if workers > 1 {
        println!("Completed shard {shard}/{workers}");
        return;
    }
    let ids: Vec<_> = (0..pairs).collect();
    let summaries: Vec<_> = observations.iter().map(|m| summary(m, &ids)).collect();
    let xy: Vec<_> = summaries.iter().map(|(t, m)| (*t, m.mean)).collect();
    const REPS: usize = 400;
    let mut included = vec![0; methods.len()];
    for _ in 0..REPS {
        let sample: Vec<_> = ids
            .iter()
            .map(|_| order_rng.next_word() as usize % pairs)
            .collect();
        let points: Vec<_> = observations
            .iter()
            .map(|m| {
                let (t, l) = summary(m, &sample);
                (t, l.mean)
            })
            .collect();
        for (m, &point) in points.iter().enumerate() {
            if !points.iter().any(|&q| dominates(q, point)) {
                included[m] += 1;
            }
        }
    }
    let mut order: Vec<_> = (0..methods.len()).collect();
    order.sort_by(|&a, &b| xy[a].0.total_cmp(&xy[b].0));
    println!(
        "# {pairs} Gaussian matrix pairs, {n} x 128 x {n}, seed {seed}, single-thread, decoded rows"
    );
    println!("method,median_us,product_mse,se,front,bootstrap_front_fraction");
    for m in order {
        println!(
            "{},{:.3},{:.8},{:.8},{},{:.3}",
            methods[m].name(),
            xy[m].0,
            xy[m].1,
            summaries[m].1.se(),
            !xy.iter().any(|&p| dominates(p, xy[m])),
            included[m] as f64 / REPS as f64
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_rule_requires_a_strict_improvement_and_handles_equal_cost() {
        assert!(!dominates((2., 3.), (2., 3.)));
        assert!(dominates((2., 2.), (2., 3.)));
        assert!(dominates((1., 3.), (2., 3.)));
        assert!(!dominates((2., 2.), (1., 3.)));
    }

    #[test]
    fn all_modes_reproduce_zero_tensors() {
        let grids = Grids::new();
        let rows = [[0.; super::super::N]; 2];
        for method in candidates("lanes") {
            assert_eq!(encode(method, &rows, 71, &grids), rows);
        }
    }
}
