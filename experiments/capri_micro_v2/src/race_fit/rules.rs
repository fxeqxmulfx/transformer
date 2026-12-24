//! What joins the waves early: networks from a start and from the same start with the sign of 24 random waves changed, trained on the
//! processor with a part of the activation's even half taken out, or with one variance of AdamW for each matrix.

use super::learn::{estimate, product, standardized};
use super::plant::{changed, column, start};
use super::*;
use crate::race_causes::host::{PLAIN as WHOLE_RULE, Rule};

/// The epochs at which the two networks are compared.
const MARKS: [usize; 3] = [3, 8, 20];

const RULES: [(&str, Rule); 5] = [
    ("as it is", WHOLE_RULE),
    ("half of the even half", Rule { even: 0.5, ..WHOLE_RULE }),
    ("a quarter of the even half", Rule { even: 0.25, ..WHOLE_RULE }),
    ("no even half", Rule { even: 0.0, ..WHOLE_RULE }),
    ("one variance a matrix", Rule { one_variance: true, ..WHOLE_RULE }),
];

/// `ln size` of the waves at `MARKS`, trained as the arm `Whole`.
fn sizes(arm: Arm, seed: u32, rule: Rule) -> Vec<Vec<f64>> {
    let mut host = Host::new(shape(), start(arm, seed)).with_rule(rule);
    let (cells, mut sampler) = arm.cells(seed);
    let mut out = Vec::new();
    for epoch in 1..=MARKS[MARKS.len() - 1] {
        for _ in 0..UPDATES {
            let batch: Vec<Row> = sampler.next().iter().map(|&place| cells[place]).collect();
            host.update(&batch, PLAIN);
        }
        if MARKS.contains(&epoch) {
            out.push(column(&host.state().params, "size").iter().map(|size| size.ln()).collect());
        }
    }
    out
}

/// `fit rules FROM COUNT`: under each rule, the agreement of the two networks among the waves whose sign stays and among the others.
pub fn compare(seeds: std::ops::Range<u32>) {
    let jobs: Vec<(usize, u32)> = (0..RULES.len()).flat_map(|rule| seeds.clone().map(move |seed| (rule, seed))).collect();
    let (next, found) = (std::sync::atomic::AtomicUsize::new(0), std::sync::Mutex::new(vec![vec![Vec::new(); 2 * MARKS.len()]; RULES.len()]));
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                while let Some(&(rule, seed)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let [plain, signs] = [Arm::Whole, Arm::SignsWhole].map(|arm| sizes(arm, seed, RULES[rule].1));
                    let (turned, alone) = changed(Arm::SignsWhole, seed);
                    for (mark, (plain, signs)) in plain.iter().zip(&signs).enumerate() {
                        for (part, places) in [&alone, &turned].into_iter().enumerate() {
                            let of = |sizes: &[f64]| standardized(&places.iter().map(|&place| sizes[place]).collect::<Vec<_>>());
                            found.lock().expect("no worker fails")[rule][part * MARKS.len() + mark].push(product(&of(plain), &of(signs)));
                        }
                    }
                }
            });
        }
    });
    println!("rule,waves,networks,{}", MARKS.map(|epoch| format!("epoch {epoch}")).join(","));
    for ((name, _), lines) in RULES.iter().zip(found.into_inner().expect("no worker fails")) {
        for (part, lines) in ["sign as before", "sign changed"].iter().zip(lines.chunks(MARKS.len())) {
            let cells: Vec<String> = lines.iter().map(|values| {
                let (value, error) = estimate(values);
                format!("{value:.3}±{error:.3}")
            }).collect();
            println!("{name},{part},{},{}", lines[0].len(), cells.join(","));
        }
    }
}
