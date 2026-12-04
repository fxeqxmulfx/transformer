//! Paired comparison of static and adaptive backward encoders on identical inputs.
use super::coupling::Row;
use super::regroup_evaluation::{Case, compare, simulate};
use super::{Grids, Moments, coupling, coupling_evaluation::pools, dot, sequential};
use std::time::Instant;

struct Measured {
    risk: f64,
    sampled: f64,
    fit_ms: f64,
}
struct Trial {
    coord: f64,
    old: Measured,
    eight: Measured,
    sixteen: Measured,
}

fn sample_mse(a: &[Row], b: &[Row], x: &[Row], z: &[Row]) -> f64 {
    let mut error = 0.;
    for (v, r) in a.iter().zip(x) {
        for (w, c) in b.iter().zip(z) {
            error += (dot(v, w) - dot(r, c)).powi(2);
        }
    }
    error / (x.len() * z.len()) as f64
}

fn adaptive<const S: usize>(panels: &[[Row; S]], x: &[Row], z: &[Row], case: &Case) -> Measured {
    let start = Instant::now();
    let draw = sequential::round(panels, z, &case.slots);
    let fit_ms = start.elapsed().as_secs_f64() * 1000.;
    // The cross term vanishes after the independent right pools and right
    // slots are integrated conditional on the left draw. Integrate the left
    // slots in the first term and the right slots in the second.
    let mut risk = 0.;
    for (i, pa) in draw.left_panels.iter().enumerate() {
        for (j, pb) in draw.right_panels.iter().enumerate() {
            let target = dot(&x[i], &z[j]);
            let left_product = dot(&draw.left[i], &z[j]);
            risk += pa
                .iter()
                .map(|v| (dot(v, &z[j]) - target).powi(2))
                .sum::<f64>();
            risk += pb
                .iter()
                .map(|w| (dot(&draw.left[i], w) - left_product).powi(2))
                .sum::<f64>();
        }
    }
    Measured {
        risk: risk / (S * x.len() * z.len()) as f64,
        sampled: sample_mse(&draw.left, &draw.right, x, z),
        fit_ms,
    }
}

fn trial(case: &Case, grids: &Grids) -> Trial {
    let base = compare(case, grids);
    let split = case.rows.len() / 2;
    let (x, z) = base.selected_rows.split_at(split);
    let p8 = pools::<8>(case, &base, grids);
    let p16 = pools::<16>(case, &base, grids);
    let static_draw = || {
        let (left, right) = p8.split_at(split);
        let start = Instant::now();
        let (a, b) = coupling::balance(left, right);
        let fit_ms = start.elapsed().as_secs_f64() * 1000.;
        let draw = coupling::finish_product(&p8, &a, &b, &case.slots);
        let center_mse = sample_mse(&draw.means[..split], &draw.means[split..], x, z);
        Measured {
            risk: center_mse + draw.selected_variance / (x.len() * z.len()) as f64,
            sampled: sample_mse(&draw.rows[..split], &draw.rows[split..], x, z),
            fit_ms,
        }
    };
    // Alternate execution order across trials for the stage-only timing.
    let (old, eight, sixteen) = if case.coins[0][0] < 0.5 {
        (
            static_draw(),
            adaptive(&p8, x, z, case),
            adaptive(&p16, x, z, case),
        )
    } else {
        let s = adaptive(&p16, x, z, case);
        let e = adaptive(&p8, x, z, case);
        (static_draw(), e, s)
    };
    Trial {
        coord: base.scores[3].coordinate,
        old,
        eight,
        sixteen,
    }
}

pub fn run() {
    let (results, rows, seed) = simulate(trial);
    let mut values = [Moments::default(); 9];
    let mut timings: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
    println!(
        "{} Gaussian matrix pairs; {} x 128 x {}; seed {}",
        results.len(),
        rows,
        rows,
        seed
    );
    for t in results {
        let data = [
            t.coord,
            t.old.risk,
            t.eight.risk,
            t.sixteen.risk,
            t.old.risk - t.eight.risk,
            t.old.risk - t.sixteen.risk,
            t.old.sampled,
            t.eight.sampled,
            t.sixteen.sampled,
        ];
        for (acc, x) in values.iter_mut().zip(data) {
            acc.add(x);
        }
        for (times, x) in timings
            .iter_mut()
            .zip([t.old.fit_ms, t.eight.fit_ms, t.sixteen.fit_ms])
        {
            times.push(x);
        }
    }
    for (name, v) in [
        "coordinate MSE, all",
        "static 8 product MSE",
        "sequential 8 product MSE",
        "sequential 16 product MSE",
        "static minus sequential 8",
        "static minus sequential 16",
        "static 8 sampled MSE",
        "sequential 8 sampled MSE",
        "sequential 16 sampled MSE",
    ]
    .iter()
    .zip(values)
    {
        println!("{name:32} {:.7} ({:.7})", v.mean, v.se());
    }
    for (name, mut times) in ["static 8", "sequential 8", "sequential 16"]
        .iter()
        .zip(timings)
    {
        times.sort_by(f64::total_cmp);
        let n = times.len();
        println!(
            "{name:32} median fit ms {:.4}",
            (times[n / 2] + times[(n - 1) / 2]) / 2.
        );
    }
}
