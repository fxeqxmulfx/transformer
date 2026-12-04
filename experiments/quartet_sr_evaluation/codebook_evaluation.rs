//! Compare the full-codebook solve and its lower bound with the earlier
//! repair. Pre-generate inputs in baseline order for paired comparisons.
use super::{Estimate, G, Grids, Moments, N, Rng, SEED, codebook, dot, evaluate};
use std::array;

const CAPS: [f64; 14] = [
    448., 256., 96., 104., 112., 120., 128., 136., 144., 152., 160., 168., 176., 184.,
];

#[derive(Default)]
struct Diagnostics {
    fallback_groups: usize,
    max_residual: f64,
    max_gap: f64,
    atoms: usize,
    solved_groups: usize,
    previous_fallbacks: usize,
    free_bound: f64,
    two_cap_mse: f64,
}

struct Candidate {
    estimate: Estimate,
    lower_bound: f64,
    free_bounds: [f64; G],
    atoms: usize,
    solved_groups: usize,
}

fn upward_curve<'a>(grids: &'a Grids, raw: &[f64; 16]) -> &'a super::mixture_grid::Curve {
    let peak = raw.iter().map(|v| v.abs()).fold(0., f64::max);
    let first = grids.scales.partition_point(|s| 6. * s < peak).max(1);
    grids.curve(first, first, 1)
}

/// Draw several candidates from the same block law, using the same numerical
/// fallback as the tensor-scale search.
pub(super) fn draws<const K: usize>(
    grids: &Grids,
    raw: &[f64; 16],
    coins: [f64; K],
) -> [[f64; 16]; K] {
    if let Some(plan) = codebook::solve(raw, &grids.scales, false) {
        coins.map(|u| plan.sample(u))
    } else {
        let curve = upward_curve(grids, raw);
        coins.map(|u| array::from_fn(|j| curve.cell(raw[j].abs()).sample(u, raw[j] < 0.)))
    }
}

fn at_cap(
    grids: &Grids,
    y: &[f64; N],
    coins: &[f64; G],
    maximum: f64,
    cap: f64,
    refine_bound: bool,
    diag: &mut Diagnostics,
) -> Candidate {
    let t = maximum / (6. * cap);
    let mut out = Candidate {
        estimate: Estimate::default(),
        lower_bound: 0.,
        free_bounds: [0.; G],
        atoms: 0,
        solved_groups: 0,
    };
    for (g, group) in y.chunks_exact(16).enumerate() {
        let raw = array::from_fn(|j| group[j] / maximum * (6. * cap));
        match codebook::solve(&raw, &grids.scales, refine_bound) {
            Some(plan) => {
                out.estimate.mse += plan.coordinate_mse * t * t / G as f64;
                out.lower_bound += plan.lower_bound * t * t / G as f64;
                out.free_bounds[g] = plan.free_scale_bound * t * t;
                diag.max_residual = diag.max_residual.max(plan.residual * t);
                out.atoms += plan.atoms.len();
                out.solved_groups += 1;
                let draw = plan.sample(coins[g]);
                for (j, v) in draw.iter().enumerate() {
                    out.estimate.draw[16 * g + j] = v * t;
                }
            }
            None => {
                // Always feasible, with the trivial lower bound zero for this group.
                diag.fallback_groups += 1;
                let mag = raw.map(f64::abs);
                let curve = upward_curve(grids, &raw);
                out.estimate.mse += curve.group_mse(&mag) * t * t / G as f64;
                for j in 0..16 {
                    out.estimate.draw[16 * g + j] =
                        t * curve.cell(mag[j]).sample(coins[g], raw[j] < 0.);
                }
            }
        }
    }
    out
}

struct Case {
    x: [f64; N],
    z: [f64; N],
    u: [f64; G],
    v: [f64; G],
}
struct Scores {
    mse: [f64; 3],
    product: [f64; 3],
    diag: Diagnostics,
}

fn operand(grids: &Grids, y: &[f64; N], coins: &[f64; G], diag: &mut Diagnostics) -> [Estimate; 3] {
    let [eden, _, _, _, previous] = evaluate(grids, y, coins);
    let maximum = y.iter().map(|v| v.abs()).fold(0., f64::max);
    if maximum == 0. {
        return [eden, previous, Estimate::default()];
    }
    let a = at_cap(grids, y, coins, maximum, CAPS[0], false, diag);
    let b = at_cap(grids, y, coins, maximum, CAPS[1], true, diag);
    let mut bound = a.lower_bound.min(b.lower_bound);
    let mut free_bounds: [f64; G] = array::from_fn(|g| a.free_bounds[g].max(b.free_bounds[g]));
    let mut best = if a.estimate.mse <= b.estimate.mse {
        a
    } else {
        b
    };
    diag.two_cap_mse += best.estimate.mse / 2.;
    for &cap in &CAPS[2..] {
        let candidate = at_cap(grids, y, coins, maximum, cap, false, diag);
        bound = bound.min(candidate.lower_bound);
        for g in 0..G {
            free_bounds[g] = free_bounds[g].max(candidate.free_bounds[g]);
        }
        if candidate.estimate.mse < best.estimate.mse {
            best = candidate;
        }
    }
    diag.free_bound += free_bounds.iter().sum::<f64>() / (2 * G) as f64;
    let chosen = if previous.mse < best.estimate.mse {
        diag.previous_fallbacks += 1;
        Estimate {
            mse: previous.mse,
            draw: previous.draw,
        }
    } else {
        diag.atoms += best.atoms;
        diag.solved_groups += best.solved_groups;
        best.estimate
    };
    diag.max_gap = diag.max_gap.max((chosen.mse - bound).abs());
    [eden, previous, chosen]
}

/// Select one full-codebook tensor scale across all rows of this operand.
pub(super) fn matrix_rows(
    grids: &Grids,
    rows: &[[f64; N]],
    coins: &[[f64; G]],
    maximum: f64,
) -> (f64, Vec<Estimate>) {
    if maximum == 0. {
        return (CAPS[0], rows.iter().map(|_| Estimate::default()).collect());
    }
    let mut best_loss = f64::INFINITY;
    let mut best = Vec::new();
    let mut best_cap = CAPS[0];
    let mut diag = Diagnostics::default();
    for cap in CAPS {
        let candidates: Vec<_> = rows
            .iter()
            .zip(coins)
            .map(|(row, u)| at_cap(grids, row, u, maximum, cap, false, &mut diag).estimate)
            .collect();
        let loss = candidates.iter().map(|e| e.mse).sum();
        if loss < best_loss {
            best_loss = loss;
            best = candidates;
            best_cap = cap;
        }
    }
    (best_cap, best)
}

fn score(grids: &Grids, c: &Case) -> Scores {
    let mut diag = Diagnostics::default();
    let a = operand(grids, &c.x, &c.u, &mut diag);
    let b = operand(grids, &c.z, &c.v, &mut diag);
    let target = dot(&c.x, &c.z);
    Scores {
        mse: array::from_fn(|i| (a[i].mse + b[i].mse) / 2.),
        product: array::from_fn(|i| (dot(&a[i].draw, &b[i].draw) - target).powi(2)),
        diag,
    }
}

pub fn run() {
    let mut args = std::env::args().skip(2);
    let samples: usize = args
        .next()
        .map_or(1024, |v| v.parse().expect("number of Gaussian pairs"));
    let threads: usize = args.next().map_or(8, |v| v.parse().expect("thread count"));
    assert!(samples >= 2 && threads > 0 && args.next().is_none());
    let grids = Grids::new();
    let mut inputs = Rng(SEED);
    let mut coins = Rng(SEED ^ 0x485da976ec377cb1);
    let cases: Vec<_> = (0..samples)
        .map(|_| Case {
            x: inputs.gaussian(),
            z: inputs.gaussian(),
            u: array::from_fn(|_| coins.uniform()),
            v: array::from_fn(|_| coins.uniform()),
        })
        .collect();
    let all = std::thread::scope(|scope| {
        let jobs: Vec<_> = cases
            .chunks(samples.div_ceil(threads))
            .map(|chunk| {
                let grids = &grids;
                scope.spawn(move || chunk.iter().map(|c| score(grids, c)).collect::<Vec<_>>())
            })
            .collect();
        jobs.into_iter()
            .flat_map(|job| job.join().expect("evaluation worker"))
            .collect::<Vec<_>>()
    });
    let mut continuous = Moments::default();
    let mut floor_minus_eden = Moments::default();
    let mut two_cap = Moments::default();
    let mut mse = [Moments::default(); 5];
    let mut product = [Moments::default(); 5];
    let mut diag = Diagnostics::default();
    for s in all {
        for (m, x) in mse.iter_mut().zip(
            s.mse
                .into_iter()
                .chain([s.mse[1] - s.mse[2], s.mse[0] - s.mse[2]]),
        ) {
            m.add(x);
        }
        for (m, x) in product.iter_mut().zip(
            s.product
                .into_iter()
                .chain([s.product[1] - s.product[2], s.product[0] - s.product[2]]),
        ) {
            m.add(x);
        }
        diag.fallback_groups += s.diag.fallback_groups;
        diag.max_gap = diag.max_gap.max(s.diag.max_gap);
        diag.max_residual = diag.max_residual.max(s.diag.max_residual);
        diag.atoms += s.diag.atoms;
        diag.solved_groups += s.diag.solved_groups;
        diag.previous_fallbacks += s.diag.previous_fallbacks;
        continuous.add(s.diag.free_bound);
        floor_minus_eden.add(s.diag.free_bound - s.mse[0]);
        two_cap.add(s.diag.two_cap_mse);
    }
    println!("Gaussian pairs {samples}, dimension {N}, seed {SEED}");
    println!("method   coordinate-MSE(SE)   dot-MSE(SE)");
    for (i, name) in [
        "MS-EDEN",
        "two-scale",
        "full codebook",
        "two-scale minus full",
        "MS-EDEN minus full",
    ]
    .iter()
    .enumerate()
    {
        println!(
            "{name:22} {:.7} ({:.7})   {:.5} ({:.5})",
            mse[i].mean,
            mse[i].se(),
            product[i].mean,
            product[i].se()
        );
    }
    println!(
        "two-cap MSE {:.7} ({:.7}); free-scale lower bound {:.7} ({:.7}); bound minus MS-EDEN {:.7} ({:.7}); previous-policy fallbacks {}",
        two_cap.mean,
        two_cap.se(),
        continuous.mean,
        continuous.se(),
        floor_minus_eden.mean,
        floor_minus_eden.se(),
        diag.previous_fallbacks
    );
    println!(
        "solver fallbacks {} / {}; max coordinate mean residual {:.3e}; max chunk MSE gap {:.3e}; atoms/solved selected group {:.2}",
        diag.fallback_groups,
        samples * 2 * CAPS.len() * G,
        diag.max_residual,
        diag.max_gap,
        diag.atoms as f64 / diag.solved_groups.max(1) as f64
    );
}
