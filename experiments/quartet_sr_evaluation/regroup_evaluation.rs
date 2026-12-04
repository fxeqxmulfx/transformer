//! Matched evaluation of a single shared contraction order per matrix product.
use super::{
    Estimate, G, Grids, Moments, N, Rng, SEED, codebook_evaluation, dot, ms_eden, regroup,
};
use std::array;

struct Case {
    rows: Vec<[f64; N]>,
    coins: Vec<[f64; G]>,
}

#[derive(Clone, Copy, Default)]
struct Score {
    coordinate: f64,
    product: f64,
}

fn measure(estimates: &[Estimate], inputs: &[[f64; N]]) -> Score {
    let k = inputs.len() / 2;
    let coordinate = estimates.iter().map(|e| e.mse).sum::<f64>() / (2 * k) as f64;
    let mut product = 0.;
    for i in 0..k {
        for j in k..2 * k {
            product +=
                (dot(&estimates[i].draw, &estimates[j].draw) - dot(&inputs[i], &inputs[j])).powi(2);
        }
    }
    Score {
        coordinate,
        product: product / (k * k) as f64,
    }
}

fn score(case: &Case, grids: &Grids) -> ([Score; 5], bool) {
    let k = case.rows.len() / 2;
    let peaks: Vec<_> = case
        .rows
        .chunks_exact(k)
        .map(|side| side.iter().flatten().map(|v| v.abs()).fold(0., f64::max))
        .collect();
    let rows: Vec<_> = case
        .rows
        .iter()
        .enumerate()
        .map(|(i, y)| regroup::RowCosts::new(y, peaks[i / k], grids))
        .collect();
    let layout = regroup::choose(&rows);
    let permuted: Vec<_> = case
        .rows
        .iter()
        .map(|y| layout.order.map(|j| y[j]))
        .collect();
    let full = |data: &[[f64; N]]| {
        data.chunks_exact(k)
            .enumerate()
            .flat_map(|(side, r)| {
                codebook_evaluation::matrix_rows(
                    grids,
                    r,
                    &case.coins[side * k..(side + 1) * k],
                    peaks[side],
                )
            })
            .collect::<Vec<_>>()
    };
    let eden = |data: &[[f64; N]]| {
        data.iter()
            .enumerate()
            .map(|(i, row)| {
                if peaks[i / k] == 0. {
                    Estimate::default()
                } else {
                    ms_eden(grids, row, peaks[i / k], &case.coins[i])
                }
            })
            .collect::<Vec<_>>()
    };
    let original = full(&case.rows);
    let reordered = full(&permuted);
    // Decide using integrated rounding losses alone, before evaluating any product.
    let total_loss = |values: &[Estimate]| values.iter().map(|e| e.mse).sum::<f64>();
    let retained = total_loss(&original) <= total_loss(&reordered);
    let best = if retained { &original } else { &reordered };
    let single: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| r.encode(&layout.order, &layout.scales[i], &case.coins[i], grids))
        .collect();
    (
        [
            measure(&eden(&case.rows), &case.rows),
            measure(&original, &case.rows),
            measure(&single, &case.rows),
            measure(best, &case.rows),
            measure(&eden(&permuted), &case.rows),
        ],
        retained,
    )
}

pub fn run() {
    let mut args = std::env::args().skip(2);
    let mut arg = |default| {
        args.next()
            .map_or(default, |v| v.parse::<usize>().expect("positive integer"))
    };
    let samples = arg(256);
    let rows = arg(1);
    let threads = arg(8);
    let seed = args.next().map_or(SEED, |v| v.parse().expect("seed"));
    assert!(args.next().is_none() && samples >= 2 && rows > 0 && threads > 0);
    let grids = Grids::new();
    let mut inputs = Rng(seed);
    let mut coins = Rng(seed ^ 0x485da976ec377cb1);
    let cases: Vec<_> = (0..samples)
        .map(|_| Case {
            rows: (0..2 * rows).map(|_| inputs.gaussian()).collect(),
            coins: (0..2 * rows)
                .map(|_| array::from_fn(|_| coins.uniform()))
                .collect(),
        })
        .collect();
    let scores = std::thread::scope(|scope| {
        let jobs: Vec<_> = cases
            .chunks(samples.div_ceil(threads))
            .map(|chunk| {
                let grids = &grids;
                scope.spawn(move || chunk.iter().map(|c| score(c, grids)).collect::<Vec<_>>())
            })
            .collect();
        jobs.into_iter()
            .flat_map(|j| j.join().expect("benchmark worker"))
            .collect::<Vec<_>>()
    });
    let mut coord = [Moments::default(); 9];
    let mut prod = [Moments::default(); 9];
    let mut retained = 0;
    for (score, identity) in scores {
        retained += usize::from(identity);
        let diff = |a: usize, b: usize| Score {
            coordinate: score[a].coordinate - score[b].coordinate,
            product: score[a].product - score[b].product,
        };
        for (i, s) in score
            .into_iter()
            .chain([diff(1, 3), diff(0, 3), diff(1, 2), diff(4, 3)])
            .enumerate()
        {
            coord[i].add(s.coordinate);
            prod[i].add(s.product);
        }
    }
    println!(
        "{samples} independent Gaussian products, {rows} x {N} x {rows}, seed {seed}, identity retained {retained}"
    );
    println!("method                      coordinate MSE (SE)      product entry MSE (SE)");
    for (i, name) in [
        "original MS-EDEN",
        "fixed full codebook",
        "regrouped single scale",
        "best full codebook",
        "regrouped MS-EDEN",
        "fixed minus best",
        "MS-EDEN minus best",
        "fixed minus regrouped single",
        "regrouped MS-EDEN minus best",
    ]
    .iter()
    .enumerate()
    {
        println!(
            "{name:28} {:.7} ({:.7})     {:.5} ({:.5})",
            coord[i].mean,
            coord[i].se(),
            prod[i].mean,
            prod[i].se()
        );
    }
}
