//! Summarize only completed checkpoints. Every threshold uses an integer test on the original counts.
use std::error::Error;
use std::fs;
use std::path::Path;

type Result<Value> = std::result::Result<Value, Box<dyn Error>>;
const TASKS: [&str; 6] = [
    "original",
    "shuffle-0",
    "shuffle-24",
    "shuffle-48",
    "shuffle-72",
    "shuffle-96",
];

fn ranks(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .map(|value| {
            let below = values.iter().filter(|other| *other < value).count();
            let equal = values.iter().filter(|other| *other == value).count();
            below as f64 + 0.5 * (equal as f64 - values.len() as f64)
        })
        .collect()
}

fn spearman(first: &[f64], second: &[f64]) -> Option<f64> {
    let first = ranks(first);
    let second = ranks(second);
    let dot = |left: &[f64], right: &[f64]| {
        left.iter()
            .zip(right)
            .map(|(one, two)| one * two)
            .sum::<f64>()
    };
    let denominator = (dot(&first, &first) * dot(&second, &second)).sqrt();
    (denominator > 0.0).then(|| dot(&first, &second) / denominator)
}

fn counts(line: &str) -> Result<(usize, [[usize; 2]; 4])> {
    let fields: Vec<_> = line.split('\t').collect();
    if fields.len() != 19 {
        return Err("incomplete evaluation row".into());
    }
    let mut result = [[0; 2]; 4];
    for (group, pair) in result.iter_mut().enumerate() {
        let start = 4 + group * 3;
        *pair = [fields[start].parse()?, fields[start + 1].parse()?];
        if pair[1] == 0 || pair[0] > pair[1] {
            return Err("invalid counts".into());
        }
    }
    Ok((fields[0].parse()?, result))
}

struct Outcome {
    entropy: f64,
    first: [Option<usize>; 4],
    complete: [[usize; 2]; 4],
}

fn read(directory: &Path, stop: usize) -> Result<Option<Outcome>> {
    let full = directory.join(format!("full-{stop}.tsv"));
    if !full.try_exists()? {
        return Ok(None);
    }
    let settings = fs::read_to_string(directory.join("settings.txt"))?;
    let entropy = settings
        .lines()
        .find_map(|line| line.strip_prefix("geometry ["))
        .ok_or("missing geometry")?
        .split(',')
        .next()
        .unwrap()
        .parse()?;
    let evaluation = fs::read_to_string(full)?;
    let (step, complete) = counts(evaluation.lines().nth(1).ok_or("missing endpoint")?)?;
    if step != stop
        || complete[1..].iter().map(|pair| pair[1]).collect::<Vec<_>>() != [44160, 43680, 2400]
    {
        return Err("unexpected full evaluation".into());
    }
    let mut first = [None; 4];
    let mut previous = 0;
    let samples = fs::read_to_string(directory.join("samples.tsv"))?;
    for line in samples.lines().skip(1) {
        let (update, groups) = counts(line)?;
        if update != (previous + 250).min(stop) {
            return Err("gap in sample history".into());
        }
        for (crossing, [correct, total]) in first.iter_mut().zip(groups) {
            if 10 * correct >= 9 * total {
                crossing.get_or_insert(update);
            }
        }
        previous = update;
        if update == stop {
            break;
        }
    }
    if previous != stop {
        return Err("missing last sample".into());
    }
    Ok(Some(Outcome {
        entropy,
        first,
        complete,
    }))
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [root, stop] = arguments.as_slice() else {
        return Err("expected DIRECTORY UPDATE".into());
    };
    let stop: usize = stop.parse()?;
    let mut division_first = 0;
    let mut addition_first = 0;
    let mut tied = 0;
    let mut neither = 0;
    let mut positive = 0;
    let mut ranked = 0;
    let mut both_correct = 0;
    let mut completed = 0;
    let mut faster = 0;
    let mut comparable = 0;
    println!(
        "seed\ttask\tentropy\tordinary\tdivision\taddition\tboth\tfirst_ordinary\tfirst_division\tfirst_addition\tfirst_both"
    );
    for seed in 200..=231 {
        let directory = Path::new(root).join(format!("seed-{seed}"));
        let mut times = Vec::new();
        let mut entropies = Vec::new();
        let mut original = None;
        for task in TASKS {
            let Some(outcome) = read(&directory.join(task), stop)? else {
                continue;
            };
            print!("{seed}\t{task}\t{:.4}", outcome.entropy);
            for [correct, total] in outcome.complete {
                print!("\t{:.3}", 100.0 * correct as f64 / total as f64);
            }
            for time in outcome.first {
                print!(
                    "\t{}",
                    time.map_or_else(|| "censored".to_string(), |value| value.to_string())
                );
            }
            println!();
            let addition = outcome.first[2].unwrap_or(stop + 1);
            if task == "original" {
                original = Some(addition);
                completed += 1;
                let [correct, total] = outcome.complete[3];
                both_correct += usize::from(100 * correct >= 99 * total);
                let division = outcome.first[1].unwrap_or(stop + 1);
                match division.cmp(&addition) {
                    std::cmp::Ordering::Less => division_first += 1,
                    std::cmp::Ordering::Greater => addition_first += 1,
                    std::cmp::Ordering::Equal if division > stop => neither += 1,
                    std::cmp::Ordering::Equal => tied += 1,
                }
            } else {
                if task == "shuffle-0"
                    && let Some(reference) = original
                {
                    comparable += 1;
                    faster += usize::from(addition < reference);
                }
                times.push(addition as f64);
                entropies.push(outcome.entropy);
            }
        }
        if times.len() == 5 {
            if let Some(correlation) = spearman(&entropies, &times) {
                ranked += 1;
                positive += usize::from(correlation > 0.0);
                println!("# seed {seed} Spearman {correlation:.4}");
            } else {
                println!("# seed {seed} Spearman undefined");
            }
        }
    }
    println!(
        "# update {stop}, original complete {completed}/32, both at least 99% in {both_correct}"
    );
    println!(
        "# division first {division_first}, addition first {addition_first}, tied {tied}, neither {neither}"
    );
    println!(
        "# logarithm faster in {faster} of {comparable} pairs, positive correlation in {positive} of {ranked} defined comparisons"
    );
    Ok(())
}

#[test]
fn ties_are_averaged_and_total_censoring_has_no_rank_correlation() {
    assert_eq!(ranks(&[1., 2., 2., 3.]), [-1.5, 0., 0., 1.5]);
    assert_eq!(spearman(&[1., 2., 3.], &[3., 2., 1.]), Some(-1.0));
    assert_eq!(spearman(&[1., 2., 3.], &[4., 4., 4.]), None);
    assert!(counts("0\t1").is_err());
}
