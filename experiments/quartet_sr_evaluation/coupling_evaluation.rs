//! Conditional and sampled product loss with the previous block laws.
use super::{
    Grids, Moments, coupling, dot,
    regroup_evaluation::{Case, Comparison, compare, simulate},
};

struct Trial {
    scores: [f64; 7],
    retained: bool,
}

pub(super) fn pools<const S: usize>(
    case: &Case,
    base: &Comparison,
    grids: &Grids,
) -> Vec<[coupling::Row; S]> {
    let n = case.rows.len() / 2;
    base.selected_rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            coupling::pool(
                grids,
                r,
                base.peaks[i / n],
                base.caps[i / n],
                &case.coins[i],
            )
        })
        .collect()
}

fn trial(case: &Case, grids: &Grids) -> Trial {
    let base = compare(case, grids);
    let n = case.rows.len() / 2;
    let panels = pools(case, &base, grids);
    let output = coupling::round_product(&panels, n, &case.slots);
    let mut center_error = 0.;
    for i in 0..n {
        for j in n..2 * n {
            center_error += (dot(&output.means[i], &output.means[j])
                - dot(&case.rows[i], &case.rows[j]))
            .powi(2);
        }
    }
    let mut sample_error = 0.;
    for i in 0..n {
        for j in n..2 * n {
            sample_error +=
                (dot(&output.rows[i], &output.rows[j]) - dot(&case.rows[i], &case.rows[j])).powi(2);
        }
    }
    let entries = (n * n) as f64;
    let old = (center_error + output.independent_variance) / entries;
    let new = (center_error + output.selected_variance) / entries;
    Trial {
        scores: [
            base.scores[3].coordinate,
            old,
            new,
            old - new,
            sample_error / entries,
            base.scores[3].product,
            base.scores[if base.retained { 0 } else { 4 }].product,
        ],
        retained: output.independent,
    }
}

pub fn run() {
    let (trials, rows, seed) = simulate(trial);
    let n = trials.len();
    let mut sums = [Moments::default(); 7];
    let mut retained = 0;
    for trial in trials {
        for (m, x) in sums.iter_mut().zip(trial.scores) {
            m.add(x);
        }
        retained += usize::from(trial.retained);
    }
    println!(
        "{n} independent Gaussian matrix pairs, {rows} x 128 x {rows}, seed {seed}, {} slots, independent fallbacks {retained}",
        coupling::K
    );
    for (name, m) in [
        "coordinate MSE (both)",
        "independent product MSE (integrated slots)",
        "coupled product MSE (integrated slots)",
        "paired reduction (integrated slots)",
        "coupled product MSE (one draw)",
        "previous product MSE (one draw)",
        "same-layout MS-EDEN product MSE (one draw)",
    ]
    .iter()
    .zip(sums)
    {
        println!("{name:43} {:.7} ({:.7})", m.mean, m.se());
    }
}
