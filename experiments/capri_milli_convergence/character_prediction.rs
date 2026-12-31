//! Predict remaining training time for unseen seeds. See tracks/character-groups.md and tracks/quartet-power.md.
mod quartet_power;
use quartet_power::CONTRASTS;
use std::error::Error;
use std::fs;
use std::path::Path;

type Result<Value> = std::result::Result<Value, Box<dyn Error>>;
const HORIZON: usize = 120_000;
const DEVELOPMENT: [usize; 3] = [200, 201, 202];
const RESERVED: usize = 203;
const SHUFFLES: [usize; 5] = [0, 24, 48, 72, 96];
const FEATURES: [&str; 7] = [
    "one",
    "two",
    "three",
    "four",
    "minimum_2",
    "minimum_5",
    "minimum_10",
];

#[derive(Clone, Copy)]
struct Observation {
    seed: usize,
    shuffle: usize,
    entropy: f64,
    remaining: f64,
    censored: bool,
    multiplicities: [usize; FEATURES.len()],
    contrasts: Option<[f64; CONTRASTS.len()]>,
}

fn crossing(samples: &str) -> Result<Option<usize>> {
    let mut lines = samples.lines();
    let header: Vec<_> = lines
        .next()
        .ok_or("missing sample header")?
        .split('\t')
        .collect();
    if header.len() != 19
        || header[0] != "update"
        || header[10..12] != ["addition_correct", "addition_count"]
    {
        return Err("unexpected sample columns".into());
    }
    let mut first = None;
    for expected in (250..=HORIZON).step_by(250) {
        let fields: Vec<_> = lines
            .next()
            .ok_or("incomplete history")?
            .split('\t')
            .collect();
        if fields.len() != 19 || fields[0].parse::<usize>()? != expected || fields[11] != "16384" {
            return Err("unexpected hidden-addition sample".into());
        }
        let correct = fields[10].parse::<usize>()?;
        if correct > 16384 {
            return Err("impossible correct count".into());
        }
        if 10 * correct >= 9 * 16384 {
            first.get_or_insert(expected);
        }
    }
    Ok(first)
}

fn spectrum<'table>(table: &'table str, suffix: &str) -> Result<Vec<&'table str>> {
    let mut matches = table.lines().filter_map(|line| {
        line.split_once('\t')
            .filter(|(file, _)| Path::new(file).ends_with(suffix))
            .map(|_| line)
    });
    let fields: Vec<_> = matches
        .next()
        .ok_or_else(|| format!("missing {suffix}"))?
        .split('\t')
        .collect();
    let header = table.lines().next().ok_or("missing spectrum header")?;
    if matches.next().is_some() || fields.len() != header.split('\t').count() {
        return Err("invalid or repeated spectrum".into());
    }
    Ok(fields)
}

fn read(root: &Path, seed: usize, step: usize, quartets: bool) -> Result<Vec<Observation>> {
    let analysis = if quartets {
        "quartet-power"
    } else {
        "character-groups"
    };
    let table = fs::read_to_string(root.join(format!("{analysis}/seed-{seed}.tsv")))?;
    let headings: Vec<_> = table
        .lines()
        .next()
        .ok_or("missing header")?
        .split('\t')
        .collect();
    let mut rows = Vec::new();
    for shuffle in SHUFFLES {
        let folder = format!("seed-{seed}/shuffle-{shuffle}");
        let suffix = format!("{folder}/weights-{step}.f32");
        let fields = spectrum(&table, &suffix)?;
        let contrasts = quartets
            .then(|| quartet_power::contrasts(&headings, &fields))
            .transpose()?;
        let mut multiplicities = [0; FEATURES.len()];
        for (slot, label) in multiplicities.iter_mut().zip(FEATURES) {
            let column = headings
                .iter()
                .position(|&heading| heading == label)
                .ok_or("missing feature")?;
            *slot = fields[column].parse()?;
            if *slot == 0 || 96 % *slot != 0 {
                return Err("invalid multiplicity".into());
            }
        }
        let directory = root.join(folder);
        let settings = fs::read_to_string(directory.join("settings.txt"))?;
        if !settings.starts_with(&format!(
            "composition 1\nseed {seed}\ntask shuffle-{shuffle}\n"
        )) {
            return Err("unexpected run".into());
        }
        let entropy: f64 = settings
            .lines()
            .find_map(|line| line.strip_prefix("geometry ["))
            .and_then(|values| values.split_once(','))
            .ok_or("missing entropy")?
            .0
            .parse()?;
        if !entropy.is_finite() {
            return Err("invalid entropy".into());
        }
        let first = crossing(&fs::read_to_string(directory.join("samples.tsv"))?)?;
        let end = first.unwrap_or(HORIZON);
        if end > step {
            rows.push(Observation {
                seed,
                shuffle,
                entropy,
                remaining: (end - step) as f64,
                censored: first.is_none(),
                multiplicities,
                contrasts,
            });
        }
    }
    Ok(rows)
}

#[derive(Clone, Copy)]
enum Method {
    Mean,
    SameShuffle,
    Entropy,
    Joint(usize),
    Sum(usize),
    Power(usize),
}

impl Method {
    fn label(self) -> String {
        match self {
            Self::Mean => "mean".into(),
            Self::SameShuffle => "same_shuffle".into(),
            Self::Entropy => "entropy".into(),
            Self::Joint(column) => FEATURES[column].into(),
            Self::Sum(column) => format!("sum_{}", FEATURES[column]),
            Self::Power(column) => CONTRASTS[column].into(),
        }
    }
    fn first(self, row: &Observation) -> f64 {
        match self {
            Self::Sum(column) => row.entropy + (row.multiplicities[column] as f64).ln(),
            _ => row.entropy,
        }
    }
    fn second(self, row: &Observation) -> f64 {
        match self {
            Self::Joint(column) => (row.multiplicities[column] as f64).ln(),
            Self::Power(column) => row.contrasts.expect("power measurements required")[column],
            _ => 0.0,
        }
    }
}

// Center within the training fold, then remove the part of the second predictor explained by entropy.
// A constant or collinear second predictor contributes zero, recovering the entropy-only fit.
fn predict(training: &[Observation], test: &Observation, method: Method) -> f64 {
    let mean = |values: &[Observation]| {
        values.iter().map(|row| row.remaining).sum::<f64>() / values.len() as f64
    };
    let time = mean(training);
    match method {
        Method::Mean => return time,
        Method::SameShuffle => {
            let paired: Vec<_> = training
                .iter()
                .copied()
                .filter(|row| row.shuffle == test.shuffle)
                .collect();
            return if paired.is_empty() {
                time
            } else {
                mean(&paired)
            };
        }
        _ => (),
    }
    let first = training.iter().map(|row| method.first(row)).sum::<f64>() / training.len() as f64;
    let second = training.iter().map(|row| method.second(row)).sum::<f64>() / training.len() as f64;
    let centered = |row: &Observation| method.first(row) - first;
    let slope = |numerator: f64, denominator: f64| {
        if denominator > 1e-12 {
            numerator / denominator
        } else {
            0.0
        }
    };
    let variance = training
        .iter()
        .map(|row| centered(row).powi(2))
        .sum::<f64>();
    let project = |value: &dyn Fn(&Observation) -> f64| {
        slope(
            training.iter().map(|row| value(row) * centered(row)).sum(),
            variance,
        )
    };
    let shared = project(&|row| method.second(row) - second);
    let residual = |row: &Observation| method.second(row) - second - shared * centered(row);
    let additional = slope(
        training
            .iter()
            .map(|row| (row.remaining - time) * residual(row))
            .sum(),
        training.iter().map(|row| residual(row).powi(2)).sum(),
    );
    time + project(&|row| row.remaining - time) * centered(test) + additional * residual(test)
}

fn compare(rows: &[Observation], step: usize, seeds: &[usize], group: &str) -> Result<()> {
    let contrasts = if rows.first().is_some_and(|row| row.contrasts.is_some()) {
        CONTRASTS.len()
    } else {
        0
    };
    let methods = [Method::Mean, Method::SameShuffle, Method::Entropy]
        .into_iter()
        .chain((0..FEATURES.len()).map(Method::Joint))
        .chain([0, 2, 5].into_iter().map(Method::Sum))
        .chain((0..contrasts).map(Method::Power));
    for method in methods {
        let mut total = 0.0;
        let mut size = 0;
        let mut total_empty = 0;
        let mut total_censored = 0;
        for &seed in seeds {
            let training: Vec<_> = rows
                .iter()
                .copied()
                .filter(|row| row.seed != seed && row.seed != RESERVED)
                .collect();
            if training.is_empty() {
                return Err("empty training fold".into());
            }
            let mut count = 0;
            let mut error = 0.0;
            let mut empty = 0;
            let mut censored = 0;
            let mut smaller = None;
            let mut larger = None;
            for test in rows.iter().filter(|row| row.seed == seed) {
                let estimate = predict(&training, test, method).clamp(0.0, (HORIZON - step) as f64);
                match test.shuffle {
                    48 => smaller = Some(estimate),
                    72 => larger = Some(estimate),
                    _ => (),
                }
                error += (test.remaining - estimate).abs();
                count += 1;
                censored += usize::from(test.censored);
                if let Method::Joint(column) | Method::Sum(column) = method {
                    empty += usize::from(test.multiplicities[column] == 96);
                }
            }
            let gap = smaller.zip(larger).map_or_else(
                || "-".to_string(),
                |(left, right)| format!("{:.3}", left - right),
            );
            println!(
                "{step}\t{group}\t{}\t{seed}\t{count}\t{censored}\t{empty}\t{}\t{gap}",
                method.label(),
                average_error(error, count)
            );
            total += error;
            total_empty += empty;
            total_censored += censored;
            size += count;
        }
        if seeds.len() > 1 {
            println!(
                "{step}\t{group}\t{}\tall\t{size}\t{total_censored}\t{total_empty}\t{}\t-",
                method.label(),
                average_error(total, size)
            );
        }
    }
    Ok(())
}

fn average_error(total: f64, count: usize) -> String {
    if count == 0 {
        "-".into()
    } else {
        format!("{:.3}", total / count as f64)
    }
}

fn main() -> Result<()> {
    let mut arguments: Vec<_> = std::env::args().skip(1).collect();
    let seeds = if arguments.last().is_some_and(|flag| flag == "--reserved") {
        arguments.pop();
        &[RESERVED][..]
    } else {
        &DEVELOPMENT[..]
    };
    let (directory, quartets) = match arguments.as_slice() {
        [directory] => (directory, false),
        [directory, flag] if flag == "--quartets" => (directory, true),
        [directory, flag] if flag == "--plateau" || flag == "--snapshots" => {
            return quartet_power::plateau(Path::new(directory), seeds, flag == "--snapshots");
        }
        _ => {
            return Err(
                "expected a composition directory [--quartets | --plateau | --snapshots] [--reserved]".into(),
            );
        }
    };
    println!(
        "step\tgroup\tpredictor\tseed\tcount\tcensored\tempty\tmean_absolute_error\tpredicted_48_minus_72"
    );
    for step in [10000, 30000] {
        let mut rows = Vec::new();
        for seed in DEVELOPMENT {
            rows.extend(read(Path::new(directory), seed, step, quartets)?);
        }
        if seeds == [RESERVED] {
            rows.extend(read(Path::new(directory), RESERVED, step, quartets)?);
        }
        compare(&rows, step, seeds, "eligible")?;
        if step == 30000 {
            rows.retain(|row| row.shuffle >= 48);
            compare(&rows, step, seeds, "matched")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(peak: usize) -> String {
        let mut header = ["other"; 19];
        header[0] = "update";
        header[10] = "addition_correct";
        header[11] = "addition_count";
        let mut lines = vec![header.join("\t")];
        for update in (250..=HORIZON).step_by(250) {
            let mut row = vec!["0".to_string(); 19];
            row[0] = update.to_string();
            row[10] = if update == 10000 { peak } else { 14745 }.to_string();
            row[11] = "16384".to_string();
            lines.push(row.join("\t"));
        }
        lines.join("\n")
    }

    #[test]
    fn the_first_crossing_counts_even_when_accuracy_drops() {
        assert_eq!(crossing(&samples(14745)).unwrap(), None);
        let history = samples(14746);
        assert_eq!(crossing(&history).unwrap(), Some(10000));
        assert!(crossing(history.rsplit_once('\n').unwrap().0).is_err());
        assert!(crossing(&history.replacen("16384", "16383", 1)).is_err());
        assert!(crossing(&samples(16385)).is_err());
    }

    fn example(entropy: f64, multiplicity: usize) -> Observation {
        Observation {
            seed: 200,
            shuffle: 48,
            entropy,
            remaining: 1000.0 + 2.0 * entropy + 100.0 * (multiplicity as f64).ln(),
            censored: false,
            multiplicities: [multiplicity; FEATURES.len()],
            contrasts: None,
        }
    }

    #[test]
    fn independent_coefficients_recover_a_known_time() {
        let training = [example(1.0, 1), example(1.0, 2), example(3.0, 4)];
        let test = example(2.0, 3);
        assert!((predict(&training, &test, Method::Joint(2)) - test.remaining).abs() < 1e-9);
        assert!((predict(&training, &test, Method::Sum(2)) - test.remaining).abs() > 1.0);
    }

    #[test]
    fn redundant_multiplicity_recovers_the_entropy_fit() {
        let training = [example(1.0, 1), example(2.0, 2), example(3.0, 4)];
        let test = example(2.0, 3);
        assert_eq!(
            predict(&training, &test, Method::Joint(2)),
            predict(&training, &test, Method::Entropy)
        );
    }

    #[test]
    fn missing_shuffle_falls_back_to_the_training_mean() {
        let training = [
            example(1.0, 1),
            Observation {
                shuffle: 72,
                ..example(3.0, 1)
            },
        ];
        let test = example(2.0, 3);
        assert_eq!(predict(&training, &test, Method::SameShuffle), 1002.0);
        let unseen = Observation {
            shuffle: 96,
            ..test
        };
        assert_eq!(predict(&training, &unseen, Method::SameShuffle), 1004.0);
    }
}
