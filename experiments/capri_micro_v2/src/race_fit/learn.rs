//! What foretells the winners: correlations within a network and ridge regressions over many networks, read off the file
//! of `fit read`. Every column is standardized over the 47 frequencies of its network, so nothing that differs between
//! networks can help.

use super::*;
use quantities::NAMES;
use std::collections::{BTreeMap, BTreeSet};

/// The frequencies compared: all but 48.
const COUNT: usize = FREQUENCIES - 1;
/// How many of the largest waves count as winners at epoch 100 (the networks end with 6 on average).
const WINNERS: usize = 6;
/// The starts that are the test: the last third of the even ones, and of the shared networks.
fn tested(start: u32) -> bool {
    start >= 3201 || (1131..2000).contains(&start)
}
/// The columns that are taken in logarithms, beside the crowding and the weighted sums; all are positive.
pub const LOGARITHMIC: [&str; 21] = [
    "row_power",
    "size",
    "u_square",
    "v_square",
    "w_square",
    "u_fourth",
    "v_fourth",
    "w_fourth",
    "uv_square",
    "uw_square",
    "vw_square",
    "pace",
    "uvw_square",
    "participation",
    "gram_u",
    "gram_v",
    "gram_w",
    "aligned",
    "aligned_square",
    "triad_u",
    "triad_w",
];

/// One checkpoint: `columns[c][k - 1]`, standardized.
type Table = Vec<Vec<f64>>;

/// Every checkpoint of one file, by arm, epoch and start.
pub struct Data {
    names: Vec<String>,
    tables: BTreeMap<(String, usize), BTreeMap<u32, Table>>,
}

pub fn standardized(values: &[f64]) -> Vec<f64> {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let deviation = (values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / count).sqrt();
    values.iter().map(|value| if deviation > 0.0 { (value - mean) / deviation } else { 0.0 }).collect()
}

/// The correlation of two standardized columns.
pub fn product(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(first, second)| first * second).sum::<f64>() / first.len() as f64
}

/// The chance that one of the `WINNERS` largest of `outcome` has a larger `score` than one of the others.
pub fn area(score: &[f64], outcome: &[f64]) -> f64 {
    let mut order: Vec<usize> = (0..outcome.len()).collect();
    order.sort_by(|&first, &second| outcome[second].total_cmp(&outcome[first]));
    let (winners, losers) = order.split_at(WINNERS);
    let above = |winner: usize| losers.iter().filter(|&&loser| score[winner] > score[loser]).count();
    winners.iter().map(|&winner| above(winner)).sum::<usize>() as f64 / (WINNERS * losers.len()) as f64
}

/// The mean and its standard error over networks.
pub fn estimate(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0).max(1.0);
    (mean, (variance / count).sqrt())
}

/// Takes the logarithms of the positive columns and standardizes all over the waves.
fn prepare(names: &[String], table: &mut Table) {
    for (column, name) in table.iter_mut().zip(names) {
        if LOGARITHMIC.contains(&name.as_str()) || name.starts_with("crowd_") || name.contains("_in_") {
            column.iter_mut().for_each(|value| *value = value.max(1e-300).ln());
        }
        *column = standardized(column);
    }
}

impl Data {
    pub fn load(files: &str) -> Result<Self> {
        let mut raw: BTreeMap<(String, usize), BTreeMap<u32, Table>> = BTreeMap::new();
        let mut names = Vec::new();
        for file in files.split(',') {
            let text = std::fs::read_to_string(file).map_err(|error| format!("{file}: {error}"))?;
            let mut lines = text.lines();
            names = lines.next().ok_or("an empty file")?.split(',').skip(4).map(String::from).collect();
            for line in lines {
                let fields: Vec<&str> = line.split(',').collect();
                let frequency: usize = fields[3].parse()?;
                if frequency > COUNT {
                    continue;
                }
                let table = raw
                    .entry((fields[0].into(), fields[2].parse()?))
                    .or_default()
                    .entry(fields[1].parse()?)
                    .or_insert_with(|| vec![vec![0.0; COUNT]; names.len()]);
                for (column, field) in table.iter_mut().zip(&fields[4..]) {
                    column[frequency - 1] = field.parse()?;
                }
            }
        }
        for tables in raw.values_mut() {
            tables.values_mut().for_each(|table| prepare(&names, table));
        }
        Ok(Self { names, tables: raw })
    }

    fn place(&self, name: &str) -> Result<usize> {
        self.names.iter().position(|known| known == name).ok_or_else(|| format!("no column {name}").into())
    }

    fn table(&self, arm: &str, epoch: usize, start: u32) -> Option<&Table> {
        // The start is common to the arms and is read once.
        let arm = if epoch == 0 && arm != "natural" { "first" } else { arm };
        self.tables.get(&(arm.to_string(), epoch))?.get(&start)
    }

    fn column(&self, arm: &str, epoch: usize, start: u32, place: usize) -> Option<&Vec<f64>> {
        self.table(arm, epoch, start).map(|table| &table[place])
    }

    /// The outcome of the arm named, at epoch 100, or at the epoch after an `@`.
    fn outcome(&self, target: &str, start: u32) -> Option<&Vec<f64>> {
        let (arm, epoch) =
            target.split_once('@').map_or((target, END), |(arm, epoch)| (arm, epoch.parse().expect("an epoch")));
        self.column(arm, epoch, start, self.place("size").ok()?)
    }

    fn starts(&self) -> BTreeSet<u32> {
        self.tables.values().flat_map(|tables| tables.keys().copied()).collect()
    }

    fn epochs(&self, arm: &str) -> Vec<usize> {
        let mut epochs: Vec<usize> = self.tables.keys().filter(|key| key.0 == arm).map(|key| key.1).collect();
        if !epochs.contains(&0) {
            epochs.insert(0, 0);
        }
        epochs
    }
}

/// The epoch at which the outcome is read.
const END: usize = 100;

/// `learn ceiling FILES [test]`: how well the networks of one start agree, and those of different starts.
fn ceiling(data: &Data, part: bool) -> Result<()> {
    let size = data.place("size")?;
    let starts = data.starts();
    println!(
        "first network,second network,starts,correlation of ln size,standard error,AUC of the largest six,standard error,of another start"
    );
    let mut pairs = vec![("first", END, "second", END), ("first", END, "whole", END), ("second", END, "whole", END)];
    pairs.extend([("natural", END, "twin", END), ("natural", 300, "twin", 300), ("natural", END, "natural", 300)]);
    pairs.extend([("first", END, "first", 300), ("whole", END, "whole", 300), ("whole", 8, "first", 8)]);
    for (one, one_epoch, other, other_epoch) in pairs {
        let mut same = (Vec::new(), Vec::new());
        let mut foreign = Vec::new();
        for &start in starts.iter().filter(|&&start| !part || tested(start)) {
            let Some(first) = data.column(one, one_epoch, start, size) else { continue };
            if let Some(second) = data.column(other, other_epoch, start, size) {
                same.0.push(product(first, second));
                same.1.push(area(first, second));
            }
            if let Some(second) = data.column(other, other_epoch, start + 1, size) {
                foreign.push(product(first, second));
            }
        }
        if same.0.len() > 1 {
            let ((value, error), (area, area_error)) = (estimate(&same.0), estimate(&same.1));
            println!(
                "{one} {one_epoch},{other} {other_epoch},{},{value:.3},{error:.3},{area:.3},{area_error:.3},{:.3}",
                same.0.len(),
                estimate(&foreign).0
            );
        }
    }
    Ok(())
}

/// `learn single FILES ARM TARGET EPOCH,...`: the correlation of every quantity of the arm at each epoch with the outcome
/// of the arm `TARGET`, over the starts before the test.
fn single(data: &Data, arm: &str, target: &str, epochs: &[usize]) -> Result<()> {
    let size = data.place("size")?;
    println!("quantity,{}", epochs.iter().map(|epoch| format!("{arm} {epoch}")).collect::<Vec<_>>().join(","));
    for (place, name) in data.names.iter().enumerate() {
        let cells: Vec<String> = epochs
            .iter()
            .map(|&epoch| {
                let values: Vec<f64> = data
                    .starts()
                    .into_iter()
                    .filter(|&start| !tested(start))
                    .filter_map(|start| {
                        let outcome = data.column(target, END, start, size)?;
                        Some(product(data.column(arm, epoch, start, place)?, outcome))
                    })
                    .collect();
                let (value, error) = estimate(&values);
                format!("{value:.3}±{error:.3}")
            })
            .collect();
        println!("{name},{}", cells.join(","));
    }
    Ok(())
}

/// The solution of `(matrix + ridge · I) x = side` for a symmetric positive matrix, by Cholesky.
pub fn solve(matrix: &[Vec<f64>], side: &[f64], ridge: f64) -> Vec<f64> {
    let count = side.len();
    let mut lower = vec![vec![0.0; count]; count];
    for row in 0..count {
        for column in 0..=row {
            let sum: f64 = (0..column).map(|inner| lower[row][inner] * lower[column][inner]).sum();
            lower[row][column] = if row == column {
                (matrix[row][row] + ridge - sum).max(1e-12).sqrt()
            } else {
                (matrix[row][column] - sum) / lower[column][column]
            };
        }
    }
    let mut answer = side.to_vec();
    for row in 0..count {
        let sum: f64 = (0..row).map(|inner| lower[row][inner] * answer[inner]).sum();
        answer[row] = (answer[row] - sum) / lower[row][row];
    }
    for row in (0..count).rev() {
        let sum: f64 = (row + 1..count).map(|inner| lower[inner][row] * answer[inner]).sum();
        answer[row] = (answer[row] - sum) / lower[row][row];
    }
    answer
}

/// The sums a ridge regression needs, over networks.
struct Sums {
    matrix: Vec<Vec<f64>>,
    side: Vec<f64>,
    rows: f64,
}

impl Sums {
    fn new(count: usize) -> Self {
        Self { matrix: vec![vec![0.0; count]; count], side: vec![0.0; count], rows: 0.0 }
    }

    fn add(&mut self, inputs: &[Vec<f64>], outcome: &[f64], sign: f64) {
        for (row, first) in inputs.iter().enumerate() {
            for (column, second) in inputs.iter().enumerate().take(row + 1) {
                self.matrix[row][column] += sign * product(first, second);
            }
            self.side[row] += sign * product(first, outcome);
        }
        self.rows += sign;
    }

    fn weights(&self, ridge: f64) -> Vec<f64> {
        solve(&self.matrix, &self.side, ridge * self.rows)
    }
}

/// One network of a regression: its inputs and the outcomes to be foretold.
struct Case {
    start: u32,
    inputs: Vec<Vec<f64>>,
    outcome: Vec<f64>,
}

fn foretold(weights: &[f64], inputs: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; COUNT];
    for (weight, input) in weights.iter().zip(inputs) {
        out.iter_mut().zip(input).for_each(|(out, input)| *out += weight * input);
    }
    standardized(&out)
}

const RIDGES: [f64; 8] = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0];
const FOLDS: u32 = 5;

/// The ridge that foretells best over five folds of the cases, and its mean correlation there.
fn choose(cases: &[&Case]) -> (f64, f64) {
    let count = cases[0].inputs.len();
    let folds: Vec<Sums> = (0..FOLDS)
        .map(|fold| {
            let mut sums = Sums::new(count);
            cases.iter().filter(|case| case.start % FOLDS != fold).for_each(|case| {
                sums.add(&case.inputs, &case.outcome, 1.0);
            });
            sums
        })
        .collect();
    RIDGES
        .iter()
        .map(|&ridge| {
            let values: Vec<f64> = folds
                .iter()
                .enumerate()
                .flat_map(|(fold, sums)| {
                    let weights = sums.weights(ridge);
                    cases
                        .iter()
                        .filter(move |case| case.start % FOLDS == fold as u32)
                        .map(move |case| product(&foretold(&weights, &case.inputs), &case.outcome))
                })
                .collect();
            (ridge, estimate(&values).0)
        })
        .fold((0.0, f64::NEG_INFINITY), |best, next| if next.1 > best.1 { next } else { best })
}

/// The weights fitted to all of `cases` with the ridge that `choose` prefers.
fn fit(cases: &[&Case]) -> (Vec<f64>, f64, f64) {
    let (ridge, value) = choose(cases);
    let mut sums = Sums::new(cases[0].inputs.len());
    cases.iter().for_each(|case| sums.add(&case.inputs, &case.outcome, 1.0));
    (sums.weights(ridge), ridge, value)
}

/// The mean of standardized columns, standardized.
fn average(columns: &[&Vec<f64>]) -> Vec<f64> {
    let sums: Vec<f64> = (0..COUNT).map(|place| columns.iter().map(|column| column[place]).sum()).collect();
    standardized(&sums)
}

/// The quantities that change when a wave is turned as a whole, `e_k → e^{iθ} e_k`, the others standing. The rest stay, but for the pulls, which
/// are the loss's own mixture; four of the rest (`JOINED`) change when other waves are turned.
pub const PHASED: [&str; 29] = [
    "drive",
    "cosine_excess",
    "constant_along",
    "constant_turned",
    "zero_along",
    "twist_uw",
    "twist_vw",
    "twist_uv",
    "doubling_u",
    "doubling_v",
    "doubling_uv",
    "fair_drive",
    "real_u",
    "real_v",
    "real_w",
    "real_drive_u",
    "real_drive_w",
    "real_drive_uw",
    "triple_u",
    "triple_w",
    "gram_drive_u",
    "gram_drive_v",
    "gram_drive_w",
    "aligned",
    "aligned_square",
    "drive_bent",
    "drive_pace",
    "triad_drive_w",
    "triad_drive_u",
];

/// The quantities beside the pulls that see the phases of other waves, through products of three.
const JOINED: [&str; 11] = [
    "doubling_u",
    "doubling_v",
    "doubling_uv",
    "triple_u",
    "triple_w",
    "triad_drive_w",
    "triad_drive_u",
    "triad_w",
    "triad_u",
    "triad_gram_w",
    "triad_gram_u",
];

/// Those of them that a shift of the logarithm keeps, for their three waves have `j + l = k`.
pub const RELATED: [&str; 9] = [
    "doubling_u",
    "doubling_v",
    "doubling_uv",
    "triple_u",
    "triple_w",
    "triad_w",
    "triad_u",
    "triad_gram_w",
    "triad_gram_u",
];

/// The places of the columns named in `names`, joined by `+`: `all` for the listed quantities, `phased`, `pulls` and `steady`
/// for three parts of them (`steady`: what no turn of the wave itself changes), `phaseless` for those that see no phase of any wave, `related` for
/// these and what a shift keeps, `apart` for those that see no phase of another wave, `sums` for the sums of monomials over the units.
fn places(data: &Data, names: &str) -> Result<Vec<usize>> {
    let mut places = Vec::new();
    for name in names.split('+') {
        match name {
            "all" => places.extend(0..NAMES.len()),
            "phaseless" | "related" | "apart" => {
                let wanted = |known: &str| {
                    let pull = known.starts_with("pull_") || known.starts_with("step_");
                    let phaseless = !pull && !PHASED.contains(&known) && !JOINED.contains(&known);
                    match name {
                        "phaseless" => phaseless,
                        "related" => phaseless || RELATED.contains(&known),
                        _ => !pull && !JOINED.contains(&known),
                    }
                };
                places.extend((0..NAMES.len()).filter(|&place| wanted(NAMES[place])));
            }
            "phased" | "pulls" | "steady" => {
                let part = |known: &str| match known {
                    known if known.starts_with("pull_") || known.starts_with("step_") => "pulls",
                    known if PHASED.contains(&known) => "phased",
                    _ => "steady",
                };
                places.extend((0..NAMES.len()).filter(|&place| part(NAMES[place]) == name));
            }
            "sums" => places.extend(NAMES.len()..data.names.len()),
            name => places.push(data.place(name)?),
        }
    }
    Ok(places)
}

/// The columns named in `names`; after `squares:` also their products in pairs.
fn inputs(data: &Data, table: &Table, names: &str) -> Result<Vec<Vec<f64>>> {
    let (squares, names) = names.strip_prefix("squares:").map_or((false, names), |names| (true, names));
    let mut inputs: Vec<Vec<f64>> = places(data, names)?.into_iter().map(|place| table[place].clone()).collect();
    if squares {
        for first in 0..inputs.len() {
            for second in 0..=first {
                let column: Vec<f64> =
                    inputs[first].iter().zip(&inputs[second]).map(|(first, second)| first * second).collect();
                inputs.push(standardized(&column));
            }
        }
    }
    Ok(inputs)
}

/// `learn joint FILES ARM EPOCH COLUMNS TARGETS [test]`: a ridge regression of the outcome, the mean over the arms
/// `TARGETS` (joined by `+`), on the columns of the arm at the epoch.
fn joint(data: &Data, arm: &str, epoch: usize, names: &str, targets: &str, test: bool) -> Result<()> {
    let mut cases = Vec::new();
    for start in data.starts() {
        let outcomes: Vec<&Vec<f64>> = targets.split('+').filter_map(|target| data.outcome(target, start)).collect();
        let Some(table) = data.table(arm, epoch, start).filter(|_| !outcomes.is_empty()) else { continue };
        cases.push(Case { start, inputs: inputs(data, table, names)?, outcome: average(&outcomes) });
    }
    let chosen: Vec<&Case> = cases.iter().filter(|case| !tested(case.start)).collect();
    let (weights, ridge, value) = fit(&chosen);
    print!("{arm} {epoch},{names},{targets},{} starts,ridge {ridge},five folds {value:.3}", chosen.len());
    if test {
        for judge in ["first", "second", "whole", "first@300", "natural", "natural@300", "twin", "twin@300"] {
            let (mut values, mut areas, mut foreign) = (Vec::new(), Vec::new(), Vec::new());
            for case in cases.iter().filter(|case| tested(case.start)) {
                let score = foretold(&weights, &case.inputs);
                if let Some(outcome) = data.outcome(judge, case.start) {
                    values.push(product(&score, outcome));
                    areas.push(area(&score, outcome));
                }
                if let Some(outcome) = data.outcome(judge, case.start + 1) {
                    foreign.push(product(&score, outcome));
                }
            }
            if values.len() > 1 {
                let ((value, error), (area, area_error)) = (estimate(&values), estimate(&areas));
                print!(
                    ",test on {judge}: {} starts {value:.3}±{error:.3} AUC {area:.3}±{area_error:.3} another start {:.3}",
                    values.len(),
                    estimate(&foreign).0
                );
            }
        }
    }
    println!();
    if let Ok(places) = places(data, names) {
        let names: Vec<&str> = places.iter().map(|&place| data.names[place].as_str()).collect();
        let mut order: Vec<usize> = (0..weights.len()).collect();
        order.sort_by(|&first, &second| weights[second].abs().total_cmp(&weights[first].abs()));
        let shown: Vec<String> =
            order.iter().take(12).map(|&place| format!("{} {:+.3}", names[place], weights[place])).collect();
        println!("  weights: {}", shown.join(", "));
    }
    Ok(())
}

/// `learn chain FILES ARM TARGET COLUMNS`: the correlation over five folds of the starts before the test with which the
/// quantity `TARGET` of the arm at every epoch is foretold from `COLUMNS` at every earlier one.
fn chain(data: &Data, arm: &str, target: &str, names: &str) -> Result<()> {
    let (place, epochs) = (data.place(target)?, data.epochs(arm));
    println!("{target} at,{}", epochs.iter().map(|epoch| format!("from {epoch}")).collect::<Vec<_>>().join(","));
    for &late in &epochs[1..] {
        let mut cells = Vec::new();
        for &early in epochs.iter().filter(|&&early| early < late) {
            let mut cases = Vec::new();
            for start in data.starts().into_iter().filter(|&start| !tested(start)) {
                let (Some(table), Some(outcome)) =
                    (data.table(arm, early, start), data.column(arm, late, start, place))
                else {
                    continue;
                };
                cases.push(Case { start, inputs: inputs(data, table, names)?, outcome: outcome.clone() });
            }
            cells.push(if cases.len() < 10 {
                "-".into()
            } else {
                format!("{:.2}", choose(&cases.iter().collect::<Vec<_>>()).1)
            });
        }
        println!("{late},{}", cells.join(","));
    }
    Ok(())
}

/// `learn trace FILES ARM TARGET`: the forecast of the outcome of `TARGET` that all quantities of the arm give at each epoch, itself
/// foretold from the quantities at every earlier epoch: where on the way the knowledge comes in. Five folds, the starts before the test.
fn trace(data: &Data, arm: &str, target: &str) -> Result<()> {
    let (size, epochs) = (data.place("size")?, data.epochs(arm));
    println!("forecast at,itself,{}", epochs.iter().map(|epoch| format!("from {epoch}")).collect::<Vec<_>>().join(","));
    for &late in &epochs[1..] {
        let mut lates = Vec::new();
        for start in data.starts().into_iter().filter(|&start| !tested(start)) {
            if let (Some(table), Some(outcome)) = (data.table(arm, late, start), data.column(target, END, start, size))
            {
                lates.push(Case { start, inputs: inputs(data, table, "all")?, outcome: outcome.clone() });
            }
        }
        let (weights, _, itself) = fit(&lates.iter().collect::<Vec<_>>());
        let mut cells = Vec::new();
        for &early in epochs.iter().filter(|&&early| early < late) {
            let mut cases = Vec::new();
            for case in &lates {
                if let Some(table) = data.table(arm, early, case.start) {
                    let outcome = foretold(&weights, &case.inputs);
                    cases.push(Case { start: case.start, inputs: inputs(data, table, "all")?, outcome });
                }
            }
            cells.push(format!("{:.2}", choose(&cases.iter().collect::<Vec<_>>()).1));
        }
        println!("{late},{itself:.3},{}", cells.join(","));
    }
    Ok(())
}

/// The first of the starts that the interventions leave out of the fit of `foretell`.
const UNTOUCHED: u32 = 3061;

/// `learn foretell FILES DIR FROM COUNT [COLUMNS]`: the regression on the columns (`all` if none are given) of the even starts 3061 to 3200,
/// which had no intervention, read at the starts that an intervention changed: does it foretell the changed network, and what changed? The
/// networks of the whole table are compared with `Whole`, among the waves left alone where there are some.
fn foretell(data: &Data, directory: &Path, seeds: std::ops::Range<u32>, columns: &str) -> Result<()> {
    let mut cases = Vec::new();
    for start in data.starts().into_iter().filter(|&start| start >= UNTOUCHED && !tested(start)) {
        let outcomes: Vec<&Vec<f64>> =
            ["first", "whole"].iter().filter_map(|target| data.outcome(target, start)).collect();
        if let Some(table) = data.table("first", 0, start).filter(|_| !outcomes.is_empty()) {
            cases.push(Case { start, inputs: inputs(data, table, columns)?, outcome: average(&outcomes) });
        }
    }
    let (weights, _, value) = fit(&cases.iter().collect::<Vec<_>>());
    println!("{columns}: fitted to {} starts, five folds {value:.3}", cases.len());
    let chosen = places(data, columns)?;
    let names: Vec<String> = NAMES.iter().map(|name| name.to_string()).collect();
    let score = |weights_of_start: &[f32]| {
        let waves = quantities::Waves::of(weights_of_start).with_pulls(weights_of_start);
        let lines: Vec<Vec<f64>> = (1..=COUNT).map(|frequency| waves.quantities(frequency)).collect();
        let mut table: Table = (0..NAMES.len()).map(|place| lines.iter().map(|line| line[place]).collect()).collect();
        prepare(&names, &mut table);
        foretold(&weights, &chosen.iter().map(|&place| table[place].clone()).collect::<Vec<_>>())
    };
    let size = NAMES.iter().position(|name| *name == "size").expect("a known quantity");
    let outcome_at = |arm: Arm, seed: u32, epoch: usize| -> Option<Vec<f64>> {
        let waves = quantities::Waves::of(&load(&arm.file(directory, seed, epoch)).ok()?);
        Some(standardized(&(1..=COUNT).map(|frequency| waves.quantities(frequency)[size].ln()).collect::<Vec<_>>()))
    };
    let outcome = |arm: Arm, seed: u32| outcome_at(arm, seed, END);
    for epoch in [END, 300] {
        for arm in [Arm::First, Arm::Second] {
            let (mut values, mut areas) = (Vec::new(), Vec::new());
            for seed in seeds.clone() {
                let Some(result) = outcome_at(arm, seed, 300).and_then(|_| outcome_at(arm, seed, epoch)) else {
                    continue;
                };
                let score = score(&even_start(seed));
                values.push(product(&score, &result));
                areas.push(area(&score, &result));
            }
            if values.len() > 1 {
                let ((value, error), (area, area_error)) = (estimate(&values), estimate(&areas));
                println!(
                    "{} at epoch {epoch},{},{value:.3}±{error:.3},AUC {area:.3}±{area_error:.3}",
                    arm.name(),
                    values.len()
                );
            }
        }
        let both = seeds.clone().filter(|&seed| outcome_at(Arm::Second, seed, 300).is_some());
        let twins: Vec<f64> = both
            .filter_map(|seed| {
                Some(product(&outcome_at(Arm::First, seed, epoch)?, &outcome_at(Arm::Second, seed, epoch)?))
            })
            .collect();
        if twins.len() > 1 {
            let (value, error) = estimate(&twins);
            println!("first with second at epoch {epoch},{},{value:.3}±{error:.3}", twins.len());
        }
    }
    println!(
        "arm,waves,networks,score of its own start,score of the untouched start,change of the score with the change of the outcome,\
         change of the copies alone with it"
    );
    let arms = [
        Arm::Copies,
        Arm::Turned,
        Arm::Partly,
        Arm::Shifted,
        Arm::PartlyWhole,
        Arm::ShiftedWhole,
        Arm::AllTurnedWhole,
        Arm::NegatedWhole,
    ];
    for arm in arms {
        let mut found = [const { Vec::new() }; 4];
        let untouched = if arm.is_whole() { Arm::Whole } else { Arm::First };
        let mut alone_only = false;
        for seed in seeds.clone() {
            let (Some(plain), Some(changed)) = (outcome(untouched, seed), outcome(arm, seed)) else { continue };
            let starts = [even_start(seed), plant::start(arm, seed)];
            let [mut old, mut new] = [&starts[0], &starts[1]].map(|start| score(start));
            let [mut old_copies, mut new_copies] =
                [&starts[0], &starts[1]].map(|start| standardized(&plant::column(start, "copy_uw")));
            let (mut plain, mut changed) = (plain, changed);
            let alone = plant::changed(arm, seed).1;
            if arm.is_whole() && !alone.is_empty() {
                alone_only = true;
                for values in [&mut old, &mut new, &mut old_copies, &mut new_copies, &mut plain, &mut changed] {
                    *values = standardized(&alone.iter().map(|&place| values[place]).collect::<Vec<_>>());
                }
            }
            let change = |first: &[f64], second: &[f64]| {
                standardized(&first.iter().zip(second).map(|(first, second)| second - first).collect::<Vec<_>>())
            };
            found[0].push(product(&new, &changed));
            found[1].push(product(&old, &changed));
            found[2].push(product(&change(&old, &new), &change(&plain, &changed)));
            found[3].push(product(&change(&old_copies, &new_copies), &change(&plain, &changed)));
        }
        if found[0].is_empty() {
            continue;
        }
        let cells: Vec<String> = found
            .iter()
            .map(|values| {
                let (value, error) = estimate(values);
                format!("{value:.3}±{error:.3}")
            })
            .collect();
        println!(
            "{},{},{},{}",
            arm.name(),
            if alone_only { "left alone" } else { "all" },
            found[0].len(),
            cells.join(",")
        );
    }
    Ok(())
}

pub fn command(words: &[&str]) -> Result<()> {
    let epochs = |list: &str| -> Result<Vec<usize>> {
        Ok(list.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?)
    };
    match *words {
        ["ceiling", files, ref test @ ..] => ceiling(&Data::load(files)?, test == ["test"]),
        ["single", files, arm, target, list] => single(&Data::load(files)?, arm, target, &epochs(list)?),
        ["joint", files, arm, list, names, targets, ref test @ ..] => {
            let data = Data::load(files)?;
            for epoch in epochs(list)? {
                for names in names.split(',') {
                    joint(&data, arm, epoch, names, targets, test == ["test"])?;
                }
            }
            Ok(())
        }
        ["foretell", files, directory, from, count, ref columns @ ..] if columns.len() < 2 => {
            let from: u32 = from.parse()?;
            let columns = columns.first().copied().unwrap_or("all");
            foretell(&Data::load(files)?, Path::new(directory), from..from + count.parse::<u32>()?, columns)
        }
        ["trace", files, arm, target] => trace(&Data::load(files)?, arm, target),
        ["chain", files, arm, targets, names] => {
            let data = Data::load(files)?;
            targets.split(',').try_for_each(|target| chain(&data, arm, target, names))
        }
        _ => Err("usage: fit learn ceiling FILES | single FILES ARM TARGET EPOCHS | joint FILES ARM EPOCHS COLUMNS TARGETS [test] | chain FILES ARM QUANTITIES COLUMNS".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rule planted in two of five columns is found and holds on new cases; a column of noise gets next to nothing.
    #[test]
    fn a_planted_rule_is_learned() {
        let mut random = data::Random(17);
        let cases: Vec<Case> = (0..60)
            .map(|start| {
                let mut column =
                    || standardized(&random.normals(COUNT, 1.0).into_iter().map(f64::from).collect::<Vec<_>>());
                let inputs: Vec<Vec<f64>> = (0..5).map(|_| column()).collect();
                let noise = column();
                let outcome: Vec<f64> =
                    (0..COUNT).map(|place| inputs[1][place] - 0.5 * inputs[3][place] + 0.5 * noise[place]).collect();
                Case { start, inputs, outcome: standardized(&outcome) }
            })
            .collect();
        let (weights, _, value) = fit(&cases.iter().take(40).collect::<Vec<_>>());
        // The rule carries 1.25 of a variance of 1.5.
        let best = (1.25f64 / 1.5).sqrt();
        assert!((value - best).abs() < 0.03, "{value} {best}");
        assert!((weights[1] / weights[3] + 2.0).abs() < 0.2 && weights[0].abs() < 0.05, "{weights:?}");
        let held: Vec<f64> =
            cases[40..].iter().map(|case| product(&foretold(&weights, &case.inputs), &case.outcome)).collect();
        assert!((estimate(&held).0 - best).abs() < 0.04);
    }

    #[test]
    fn the_area_is_that_of_the_six_largest() {
        let outcome: Vec<f64> = (0..COUNT).map(|place| place as f64).collect();
        let falling: Vec<f64> = outcome.iter().map(|value| -value).collect();
        assert_eq!((area(&outcome, &outcome), area(&falling, &outcome)), (1.0, 0.0));
    }

    #[test]
    fn a_linear_system_is_solved() {
        let answer = solve(&[vec![4.0, 1.0], vec![1.0, 3.0]], &[1.0, 2.0], 0.0);
        assert!((answer[0] - 1.0 / 11.0).abs() < 1e-12 && (answer[1] - 7.0 / 11.0).abs() < 1e-12);
    }
}
