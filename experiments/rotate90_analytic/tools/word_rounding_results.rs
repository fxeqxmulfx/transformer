//! Summarize paired product and CUDA-event CSV records from the single_word tests.
//! Usage: word-rounding-results LOG [holdout]
use std::collections::BTreeMap;
use std::{env, fs};

#[derive(Default)]
struct Product {
    count: usize,
    variance: f64,
    mse: f64,
    bias2: f64,
    lower_variance: usize,
    lower_mse: usize,
    off_grid: u64,
    coordinates: u64,
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    (values[(n - 1) / 2] + values[n / 2]) / 2.0
}

fn main() {
    let log = fs::read_to_string(env::args().nth(1).expect("supply a cargo test log")).unwrap();
    let holdout = env::args().nth(2).as_deref() == Some("holdout");
    let mut products = BTreeMap::new();
    let mut times = BTreeMap::new();
    for line in log.lines() {
        let f: Vec<_> = line.split(',').collect();
        if f[0] == "product" {
            assert_eq!(f.len(), 14);
            let seed: u32 = f[1].parse().unwrap();
            if holdout != (seed >= 66100) {
                continue;
            }
            let case = products
                .entry(f[1..7].to_vec())
                .or_insert_with(BTreeMap::new);
            let scores = [8, 9, 13].map(|i| f[i].parse::<f64>().unwrap());
            assert!(
                case.insert(
                    f[7],
                    (
                        scores,
                        f[11].parse::<u64>().unwrap(),
                        f[12].parse::<u64>().unwrap()
                    )
                )
                .is_none()
            );
        } else if f[0] == "time" {
            assert_eq!(f.len(), 11);
            let case = times.entry(f[1..8].to_vec()).or_insert_with(BTreeMap::new);
            let rounds = case.entry(f[8]).or_insert_with(BTreeMap::new);
            assert!(
                rounds
                    .insert(
                        f[9].parse::<usize>().unwrap(),
                        f[10].parse::<f64>().unwrap()
                    )
                    .is_none()
            );
        }
    }
    assert_eq!(products.len(), 128, "incomplete product cohort");
    let mut groups = BTreeMap::new();
    for (case, scores) in products {
        assert_eq!(scores.len(), if holdout { 2 } else { 8 });
        let (stock, _, _) = scores["Stock"];
        for (policy, ([var, mse, bias], off, coords)) in scores {
            let g = groups
                .entry((case[5].parse::<usize>().unwrap(), policy))
                .or_insert_with(Product::default);
            g.count += 1;
            g.variance += var;
            g.mse += mse;
            g.bias2 += bias;
            g.lower_variance += usize::from(var < stock[0]);
            g.lower_mse += usize::from(mse < stock[1]);
            g.off_grid += off;
            g.coordinates += coords;
        }
    }
    println!(
        "k,policy,n,variance,mse,independent_quantization_bias2,var_reduction_pct,mse_reduction_pct,lower_variance,lower_mse,off_grid,coordinates"
    );
    for (&(k, policy), g) in &groups {
        let stock = &groups[&(k, "Stock")];
        assert_eq!(g.count, 32);
        let n = g.count as f64;
        println!(
            "{k},{policy},{},{:.9e},{:.9e},{:.9e},{:.3},{:.3},{},{},{},{}",
            g.count,
            g.variance / n,
            g.mse / n,
            g.bias2 / n,
            100.0 * (1.0 - g.variance / stock.variance),
            100.0 * (1.0 - g.mse / stock.mse),
            g.lower_variance,
            g.lower_mse,
            g.off_grid,
            g.coordinates
        );
    }
    // Pair each timing with stock in the same interleaved round, then take
    // the median for this operand. Keep the large synthetic size sweep separate.
    let mut ratios = BTreeMap::new();
    for (case, arms) in times {
        let baseline = &arms["Stock"];
        assert_eq!(baseline.len(), 24);
        for (&policy, rounds) in &arms {
            assert_eq!(rounds.len(), 24);
            let ratio = median(rounds.iter().map(|(r, v)| v / baseline[r]).collect());
            let scope = if case[3] == "size" {
                format!("{}-{}", case[6], case[4])
            } else {
                "model+odd".to_owned()
            };
            ratios
                .entry((policy, scope))
                .or_insert_with(Vec::new)
                .push(ratio);
        }
    }
    println!("policy,scope,operands,min_paired_ratio,max_paired_ratio,median_at_or_below_stock");
    for ((policy, scope), mut v) in ratios {
        v.sort_by(f64::total_cmp);
        println!(
            "{policy},{scope},{},{:.5},{:.5},{}",
            v.len(),
            v[0],
            v[v.len() - 1],
            v.iter().filter(|&&x| x <= 1.0).count()
        );
    }
}
