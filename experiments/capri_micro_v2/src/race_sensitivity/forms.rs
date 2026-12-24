//! What the slopes of the strengths in the first weights are made of: their shares by plane, and formulas of
//! the first weights whose slopes add up to them.

use super::reading::{self, correlation, mean_error, ordered};
use super::{FREQUENCIES, Fourier, PLAIN, Start, THREADS, Trajectory, Units, Weights};
use super::{file_name, load, seeds, shape, strengths, wide};
use crate::Result;
use crate::race_sensitivity::graph::{Matrix, Place};
use std::path::Path;

/// Every row less the mean of the rows: only what sets a frequency apart from the others chooses.
pub fn centered(mut rows: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    let count = rows.len() as f32;
    let mut mean = vec![0.0f32; rows[0].len()];
    rows.iter().for_each(|row| mean.iter_mut().zip(row).for_each(|(mean, value)| *mean += value / count));
    rows.iter_mut().for_each(|row| row.iter_mut().zip(&mean).for_each(|(value, mean)| *value -= mean));
    rows
}

pub fn power(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum()
}

/// Orthonormal rows that span the given ones.
pub fn basis(rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut all: Vec<Vec<f64>> = Vec::new();
    for mut row in rows {
        for _ in 0..2 {
            for own in &all {
                let along: f64 = own.iter().zip(&row).map(|(own, value)| own * value).sum();
                row.iter_mut().zip(own).for_each(|(value, own)| *value -= along * own);
            }
        }
        let size = power(&row).sqrt();
        if size > 1e-6 {
            all.push(row.into_iter().map(|value| value / size).collect());
        }
    }
    all
}

pub fn within(rows: &[Vec<f64>], vector: &[f64]) -> f64 {
    rows.iter().map(|row| row.iter().zip(vector).map(|(row, value)| row * value).sum::<f64>().powi(2)).sum()
}

const SHARES: [&str; 10] = [
    "table: own wave, along itself",
    "table: own wave, the rest",
    "table: other waves",
    "table: constant",
    "table: row of 0",
    "Up: planes of the own wave (chance 0.031 of Up)",
    "Up: the rest",
    "Down: plane of the own wave (chance 0.016 of Down)",
    "Down: the rest",
    "root of the whole square",
];

/// `sensitivity shares DIR UPDATES SEEDS RECIPE`: how the square of the slopes, less their mean over the frequencies, is
/// shared out between the planes of the weights. Frequencies 1 to 47.
pub fn shares(directory: &Path, updates: usize, starts: &str, recipe: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let width = shape.width;
    let mut columns = vec![Vec::new(); SHARES.len()];
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let weights = Weights::new(&start.params, shape);
        let (_, slopes) = load(&file_name(directory, recipe, updates, seed))?;
        let mut sums = vec![0.0; SHARES.len()];
        for (place, slope) in centered(slopes).iter().enumerate().take(FREQUENCIES - 1) {
            let slope = wide(slope);
            let (table, matrices) = slope.split_at(shape.up(0));
            let (up, down) = matrices.split_at(width * shape.hidden);
            let own = fourier.wave(&weights.rows, place + 1);
            let turned: Vec<f64> = own.values.chunks_exact(2).flat_map(|pair| [-pair[1], pair[0]]).collect();
            let halves = |values: &[f64]| values.chunks_exact(width).map(<[f64]>::to_vec).collect::<Vec<_>>();
            let mut found = vec![0.0; SHARES.len()];
            for frequency in 0..=FREQUENCIES {
                let wave = fourier.wave(table, frequency);
                let square = power(&wave.values);
                if frequency == place + 1 {
                    let along = own.values.iter().zip(&wave.values).map(|(own, slope)| own * slope).sum::<f64>();
                    found[0] = along * along / power(&own.values);
                    found[1] = square - found[0];
                } else {
                    found[if frequency == 0 { 3 } else { 2 }] += square;
                }
            }
            found[4] = power(&table[..width]);
            let (single, double) = (basis(halves(&own.values)), basis([halves(&own.values), halves(&turned)].concat()));
            let by_unit = |unit: usize| (0..width).map(|row| up[row * shape.hidden + unit]).collect::<Vec<f64>>();
            found[5] = (0..shape.hidden).map(|unit| within(&double, &by_unit(unit))).sum();
            found[6] = power(up) - found[5];
            found[7] = down.chunks_exact(width).map(|row| within(&single, row)).sum();
            found[8] = power(down) - found[7];
            found[9] = found[..9].iter().sum();
            sums.iter_mut().zip(&found).for_each(|(sum, value)| *sum += value);
        }
        let whole = sums[9];
        for (place, column) in columns.iter_mut().enumerate() {
            column.push(if place == 9 { (whole / (FREQUENCIES - 1) as f64).sqrt() } else { sums[place] / whole });
        }
    }
    for (name, column) in SHARES.iter().zip(&columns) {
        println!("{name}: {}", mean_error(column));
    }
    Ok(())
}

/// The formulas, each of one frequency's wave in the table and the units.
pub const FORMS: [&str; 34] = [
    "power",
    "numerator",
    "divisor",
    "candidate",
    "self-copy",
    "divisor-copy",
    "meeting",
    "drive",
    "size",
    "pace",
    "numerator-back",
    "divisor-back",
    "candidate-back",
    "numerator-through",
    "divisor-through",
    "candidate-up",
    "self-copy-twice",
    "copy-loop",
    "divisor-loop",
    "circular",
    "bare-self-copy",
    "bare-divisor-copy",
    "bare-meeting",
    "bare-numerator",
    "gram",
    "gram-turned",
    "gram-numerator",
    "gram-divisor",
    "gram-candidate",
    "gram-self-copy",
    "gram-copy-back",
    "gram-turned-self-copy",
    "gram-divisor-copy",
    "gram-gram",
];

/// The place of a formula on the tape. Logarithms of squares, and signed sums over the size that chance gives them.
fn form(units: &mut Units, name: &str) -> Result<Place> {
    let Units { numerator, divisor, candidate, turned, wave, leaves: [rows, up, down], ref mut graph } = *units;
    // What one unit's product of two waves is worth: 256 is the power of a wave of the rows, about.
    let scaled = |graph: &mut super::Graph, place: Place, scale: f64| graph.sum(place, 1.0 / scale, place, 0.0);
    let logarithm = |graph: &mut super::Graph, place: Place| {
        let square = graph.dot(place, place);
        graph.logarithm(square)
    };
    let real = |graph: &mut super::Graph, first: Place, second: Place, conjugate: bool| {
        let product = graph.complex(first, second, conjugate);
        let columns = 128;
        let mut ones = vec![1.0; columns];
        ones.extend(vec![0.0; columns]);
        let ones = graph.leaf(Matrix::new(2, columns, ones));
        let sum = graph.dot(product, ones);
        scaled(graph, sum, 32.0)
    };
    Ok(match name {
        "power" => logarithm(graph, wave),
        "numerator" => logarithm(graph, numerator),
        "divisor" => logarithm(graph, divisor),
        "candidate" => logarithm(graph, candidate),
        "self-copy" => real(graph, numerator, candidate, true),
        "divisor-copy" => real(graph, divisor, candidate, true),
        "meeting" => real(graph, numerator, divisor, true),
        "drive" => {
            let inner = graph.complex(divisor, candidate, false);
            let drive = graph.dot(numerator, inner);
            scaled(graph, drive, 32.0)
        }
        "size" => return Ok(units.strength()),
        "pace" => {
            let [first, second, third] = [numerator, divisor, candidate].map(|wave| graph.square(wave));
            let (one, two, three) = (graph.dot(first, second), graph.dot(second, third), graph.dot(first, third));
            let pair = graph.sum(one, 1.0, two, 1.0);
            let all = graph.sum(pair, 1.0, three, 1.0);
            graph.logarithm(all)
        }
        // Back to the channels by the matrix that read the wave.
        "numerator-back" => {
            let back = graph.product_back(numerator, up);
            logarithm(graph, back)
        }
        "divisor-back" => {
            let back = graph.product_back(divisor, up);
            logarithm(graph, back)
        }
        "candidate-back" => {
            let back = graph.product(candidate, down);
            logarithm(graph, back)
        }
        // What the block writes of the wave, and what the candidate's wave asks of `Up`.
        "numerator-through" => {
            let through = graph.product(numerator, down);
            logarithm(graph, through)
        }
        "divisor-through" => {
            let through = graph.product(divisor, down);
            logarithm(graph, through)
        }
        "candidate-up" => {
            let back = graph.product_back(candidate, up);
            logarithm(graph, back)
        }
        // ⟨e, M M e⟩, ⟨Me, Mᵀe⟩ … of the copying matrix M = Up · Down.
        "self-copy-twice" => {
            let through = graph.product(numerator, down);
            let again = graph.product(through, up);
            real(graph, again, candidate, true)
        }
        "copy-loop" => {
            let through = graph.product(numerator, down);
            let again = graph.product(through, up);
            real(graph, again, numerator, true)
        }
        "divisor-loop" => {
            let through = graph.product(divisor, down);
            let again = graph.product(through, up);
            real(graph, again, divisor, true)
        }
        "circular" => {
            let product = graph.complex(wave, wave, false);
            let columns = 128;
            let mut ones = vec![1.0; columns];
            ones.extend(vec![0.0; columns]);
            let ones = graph.leaf(Matrix::new(2, columns, ones));
            let _ = turned;
            let sum = graph.dot(product, ones);
            scaled(graph, sum, 32.0)
        }
        // With the Gram matrix G = Σ_t r_t r_tᵀ of the rows, which mixes the waves: ⟨Ge, X e⟩ over 128, what G does to a wave by itself.
        name if name.starts_with("gram") => {
            let mixed = |graph: &mut super::Graph, wave: Place| {
                let on_rows = graph.product_back(wave, rows);
                let mixed = graph.product(on_rows, rows);
                scaled(graph, mixed, 128.0)
            };
            let own = mixed(graph, wave);
            let (first, second) = match name {
                "gram" => (own, wave),
                "gram-gram" => (own, own),
                "gram-turned" => (mixed(graph, turned), turned),
                "gram-numerator" => (graph.product(own, up), numerator),
                "gram-candidate" => (graph.product_back(own, down), candidate),
                "gram-self-copy" => (graph.product(own, up), candidate),
                "gram-copy-back" => (graph.product_back(own, down), numerator),
                "gram-divisor" => {
                    let turned = graph.turn(own, 1.0);
                    (graph.product(turned, up), divisor)
                }
                "gram-divisor-copy" => {
                    let turned = graph.turn(own, 1.0);
                    (graph.product(turned, up), candidate)
                }
                // The rows of the divisor have the Gram matrix J G Jᵀ.
                "gram-turned-self-copy" => {
                    let back = graph.turn(wave, -1.0);
                    let mixed = mixed(graph, back);
                    let again = graph.turn(mixed, 1.0);
                    (graph.product(again, up), candidate)
                }
                _ => return Err(format!("no formula is called {name}").into()),
            };
            let sum = graph.dot(first, second);
            scaled(graph, sum, 32.0)
        }
        "bare-self-copy" => real(graph, numerator, candidate, false),
        "bare-divisor-copy" => real(graph, divisor, candidate, false),
        "bare-meeting" => real(graph, numerator, divisor, false),
        "bare-numerator" => real(graph, numerator, numerator, false),
        _ => return Err(format!("no formula is called {name}").into()),
    })
}

/// The slopes of a formula for every frequency, less their mean.
pub fn form_slopes(weights: &Weights, fourier: &Fourier, name: &str) -> Result<Vec<Vec<f32>>> {
    let mut rows = Vec::new();
    for frequency in 1..=FREQUENCIES {
        let mut units = Units::new(weights, fourier, frequency);
        let place = form(&mut units, name)?;
        rows.push(weights.slopes(&units.slopes(place)));
    }
    Ok(centered(rows))
}

/// The solution of `matrix · x = right` for a positive matrix, by elimination.
fn solve(mut matrix: Vec<Vec<f64>>, mut right: Vec<f64>) -> Vec<f64> {
    let count = right.len();
    for pivot in 0..count {
        let own = matrix[pivot].clone();
        for row in pivot + 1..count {
            let factor = matrix[row][pivot] / own[pivot];
            matrix[row].iter_mut().zip(&own).for_each(|(value, own)| *value -= factor * own);
            right[row] -= factor * right[pivot];
        }
    }
    for pivot in (0..count).rev() {
        let known: f64 = (pivot + 1..count).map(|at| matrix[pivot][at] * right[at]).sum();
        right[pivot] = (right[pivot] - known) / matrix[pivot][pivot];
    }
    right
}

/// What the least squares of one network need: the products of the formulas' slopes with each other and with the true ones.
struct Products {
    matrix: Vec<Vec<f64>>,
    right: Vec<f64>,
    whole: f64,
}

fn products(slopes: &[Vec<f32>], forms: &[Vec<Vec<f32>>]) -> Products {
    let dot = |left: &[Vec<f32>], right: &[Vec<f32>]| -> f64 {
        (0..FREQUENCIES - 1)
            .map(|at| left[at].iter().zip(&right[at]).map(|(l, r)| l * r).sum::<f32>())
            .map(f64::from)
            .sum()
    };
    Products {
        matrix: forms.iter().map(|left| forms.iter().map(|right| dot(left, right)).collect()).collect(),
        right: forms.iter().map(|form| dot(form, slopes)).collect(),
        whole: dot(slopes, slopes),
    }
}

fn fitted<'a>(all: impl Iterator<Item = &'a Products>, chosen: &[usize]) -> Vec<f64> {
    let count = chosen.len();
    let (mut matrix, mut right) = (vec![vec![0.0; count]; count], vec![0.0; count]);
    for one in all {
        for (row, &from) in chosen.iter().enumerate() {
            right[row] += one.right[from];
            chosen.iter().enumerate().for_each(|(column, &to)| matrix[row][column] += one.matrix[from][to]);
        }
    }
    solve(matrix, right)
}

/// The share of the square of a network's slopes that the formulas with these weights give.
fn caught(one: &Products, chosen: &[usize], weights: &[f64]) -> f64 {
    let mut left = one.whole;
    for (row, &from) in chosen.iter().enumerate() {
        left -= 2.0 * weights[row] * one.right[from];
        for (column, &to) in chosen.iter().enumerate() {
            left += weights[row] * weights[column] * one.matrix[from][to];
        }
    }
    1.0 - left / one.whole
}

/// `sensitivity forms DIR UPDATES SEEDS RECIPE all|NAME,... [LENGTH]`: the weights with which the slopes of the formulas add up best to
/// the true ones, one set for all networks and frequencies, and the share of the square of the slopes that they give in a
/// network left out of the fit; first each formula by itself. With a length the formulas are read after a first push
/// of this length (`push.rs`), which their slopes take for one way, the same for all starts near this one.
pub fn fit(directory: &Path, updates: usize, starts: &str, recipe: &str, names: &str, push: f64) -> Result<()> {
    let names: Vec<&str> = if names == "all" { FORMS.to_vec() } else { names.split(',').collect() };
    let (shape, fourier, starts) = (shape(), Fourier::new(), seeds(starts)?);
    let one = |seed: u32| -> Result<Products> {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let weights = super::push::pushed(&Weights::new(&start.params, shape), push);
        let slopes = centered(load(&file_name(directory, recipe, updates, seed))?.1);
        let forms: Vec<Vec<Vec<f32>>> =
            names.iter().map(|name| form_slopes(&weights, &fourier, name)).collect::<Result<_>>()?;
        Ok(products(&slopes, &forms))
    };
    let mut all = Vec::new();
    for starts in starts.chunks(THREADS - 1) {
        let found: Vec<Result<Products>> = std::thread::scope(|scope| {
            let workers: Vec<_> = starts.iter().map(|&seed| scope.spawn(move || one(seed))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker reads a network")).collect()
        });
        all.extend(found.into_iter().collect::<Result<Vec<_>>>()?);
    }
    let left_out = |chosen: &[usize]| -> Vec<f64> {
        if all.len() == 1 {
            return vec![caught(&all[0], chosen, &fitted(all.iter(), chosen))];
        }
        (0..all.len())
            .map(|out| {
                let rest = all.iter().enumerate().filter(|(place, _)| *place != out).map(|(_, one)| one);
                caught(&all[out], chosen, &fitted(rest, chosen))
            })
            .collect()
    };
    println!("formula,weight alone,caught alone,weight together");
    let every: Vec<usize> = (0..names.len()).collect();
    let together = fitted(all.iter(), &every);
    for (place, name) in names.iter().enumerate() {
        let alone = fitted(all.iter(), &[place])[0];
        println!("{name},{alone:.4},{},{:.4}", mean_error(&left_out(&[place])), together[place]);
    }
    println!("together,,{},", mean_error(&left_out(&every)));
    // The formulas one after another, the one that adds most first.
    let mut chosen: Vec<usize> = Vec::new();
    while chosen.len() < names.len().min(12) {
        let gain = |&place: &usize| -> f64 {
            let trial = [&chosen[..], &[place]].concat();
            let weights = fitted(all.iter(), &trial);
            all.iter().map(|one| caught(one, &trial, &weights)).sum::<f64>()
        };
        let best = every.iter().filter(|place| !chosen.contains(place)).max_by(|x, y| gain(x).total_cmp(&gain(y)));
        chosen.push(*best.expect("a formula is left"));
        let weights: Vec<String> = fitted(all.iter(), &chosen).iter().map(|weight| format!("{weight:.4}")).collect();
        let named: Vec<&str> = chosen.iter().map(|&place| names[place]).collect();
        println!("{} [{}] caught {}", named.join(" + "), weights.join(" "), mean_error(&left_out(&chosen)));
    }
    Ok(())
}

/// `sensitivity score OUT.csv SEEDS RECIPE [LENGTH]`: every formula of the first weights for every frequency, or of the weights after a first push of this length (`push.rs`).
pub fn score(out: &Path, starts: &str, recipe: &str, push: f64) -> Result<()> {
    let (shape, fourier, starts) = (shape(), Fourier::new(), seeds(starts)?);
    let one = |seed: u32| -> Result<String> {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let weights = super::push::pushed(&Weights::new(&start.params, shape), push);
        let mut lines = String::new();
        for frequency in 1..=FREQUENCIES {
            let mut units = Units::new(&weights, &fourier, frequency);
            lines += &format!("{recipe}/{seed},{frequency}");
            for name in FORMS {
                let place = form(&mut units, name)?;
                lines += &format!(",{:.6e}", units.graph.value(place));
            }
            lines += "\n";
        }
        Ok(lines)
    };
    let mut text = format!("run,frequency,{}\n", FORMS.join(","));
    for starts in starts.chunks(THREADS) {
        let found: Vec<Result<String>> = std::thread::scope(|scope| {
            let workers: Vec<_> = starts.iter().map(|&seed| scope.spawn(move || one(seed))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker scores a network")).collect()
        });
        for lines in found {
            text += &lines?;
        }
    }
    std::fs::write(out, text)?;
    Ok(())
}

/// The scores of `score`: by run, a row of formulas for each of the frequencies 1 to 47.
pub fn scores(file: &Path) -> Result<std::collections::BTreeMap<String, Vec<Vec<f64>>>> {
    let mut all = std::collections::BTreeMap::<String, Vec<Vec<f64>>>::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        if fields[1].parse::<usize>()? < FREQUENCIES {
            let row = fields[2..].iter().map(|field| field.parse()).collect::<std::result::Result<_, _>>()?;
            all.entry(fields[0].into()).or_default().push(row);
        }
    }
    Ok(all)
}

/// `sensitivity judge SCORES.csv OUTCOMES.csv [NAME=WEIGHT,...]`: at each update, the correlation of every formula, and of the weighted
/// sum, with the strengths of the same run, and the chance that it puts a winner above a loser.
pub fn judge(file: &Path, outcomes: &Path, sums: &[&str]) -> Result<()> {
    let (scores, outcomes) = (scores(file)?, reading::outcomes(outcomes)?);
    let mut columns: Vec<(String, Vec<f64>)> = FORMS
        .iter()
        .enumerate()
        .map(|(place, name)| ((*name).to_string(), (0..FORMS.len()).map(|at| f64::from(at == place)).collect()))
        .collect();
    for sum in sums {
        columns.push(((*sum).to_string(), weighted(sum)?));
    }
    let updates: std::collections::BTreeSet<usize> = outcomes.values().flat_map(|run| run.keys().copied()).collect();
    println!("formula,update,networks,strength,table,winner above loser");
    for (name, weights) in &columns {
        for update in &updates {
            let mut found = [const { Vec::new() }; 3];
            for (run, rows) in &scores {
                let Some(outcome) = outcomes.get(run).and_then(|run| run.get(update)) else { continue };
                let score: Vec<f64> = rows
                    .iter()
                    .map(|row| row.iter().zip(weights).map(|(value, weight)| value * weight).sum())
                    .collect();
                found[0].push(correlation(&score, &outcome.strength));
                found[1].push(correlation(&score, &outcome.table));
                if outcome.wins.contains(&1.0) {
                    found[2].push(ordered(&score, &outcome.wins));
                }
            }
            let [strength, table, wins] = found.each_ref().map(|column| mean_error(column));
            println!("{name},{update},{},{strength},{table},{wins}", found[0].len());
        }
    }
    Ok(())
}

/// `sensitivity operator DIR UPDATES SEEDS RECIPE`: is the slope of every strength in its own wave one linear map of the
/// wave, the same for the 47 waves of a network? The map is learned by ridge regression from 46 waves (a real and an imaginary row each, 92
/// examples in 128 channels) and read on the wave left out, for the part of the slope at right angles to the wave. The control
/// learns from slopes that are dealt out among the waves at random.
pub fn operator(directory: &Path, updates: usize, starts: &str, recipe: &str) -> Result<()> {
    const RIDGES: [f64; 5] = [0.03, 0.1, 0.3, 1.0, 3.0];
    let (shape, fourier) = (shape(), Fourier::new());
    let (width, count) = (shape.width, FREQUENCIES - 1);
    let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(l, r)| l * r).sum::<f64>();
    let mut found = [const { Vec::new() }; 2 * RIDGES.len()];
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let weights = Weights::new(&start.params, shape);
        let (_, slopes) = load(&file_name(directory, recipe, updates, seed))?;
        let waves: Vec<Vec<f64>> = (1..=count).map(|frequency| fourier.wave(&weights.rows, frequency).values).collect();
        let own: Vec<Vec<f64>> = slopes[..count]
            .iter()
            .zip(&waves)
            .enumerate()
            .map(|(place, (slope, wave))| {
                let mut slope = fourier.wave(&wide(&slope[..shape.up(0)]), place + 1).values;
                let along = dot(&slope, wave) / power(wave);
                slope.iter_mut().zip(wave).for_each(|(slope, wave)| *slope -= along * wave);
                slope
            })
            .collect();
        let mut dealt: Vec<usize> = (0..count).collect();
        crate::data::Random(u64::from(seed)).shuffle(&mut dealt);
        for control in [false, true] {
            let target = |place: usize| &own[if control { dealt[place] } else { place }];
            let whole: f64 = own.iter().map(|slope| power(slope)).sum();
            for (which, ridge) in RIDGES.iter().enumerate() {
                let mut left = 0.0;
                for out in 0..count {
                    let rest: Vec<(usize, usize)> =
                        (0..count).filter(|&place| place != out).flat_map(|place| [(place, 0), (place, 1)]).collect();
                    let row = |(place, half): (usize, usize)| &waves[place][half * width..][..width];
                    let mean = power(&waves[0]) / 2.0;
                    let matrix: Vec<Vec<f64>> = rest
                        .iter()
                        .map(|&one| {
                            let line = |&two: &(usize, usize)| {
                                dot(row(one), row(two)) + if one == two { ridge * mean } else { 0.0 }
                            };
                            rest.iter().map(line).collect()
                        })
                        .collect();
                    for half in 0..2 {
                        let near =
                            solve(matrix.clone(), rest.iter().map(|&one| dot(row(one), row((out, half)))).collect());
                        let mut guess = vec![0.0; width];
                        for (&(place, half), factor) in rest.iter().zip(&near) {
                            let slope = &target(place)[half * width..][..width];
                            guess.iter_mut().zip(slope).for_each(|(guess, slope)| *guess += factor * slope);
                        }
                        let truth = &target(out)[half * width..][..width];
                        left += truth.iter().zip(&guess).map(|(truth, guess)| (truth - guess).powi(2)).sum::<f64>();
                    }
                }
                found[which + if control { RIDGES.len() } else { 0 }].push(1.0 - left / whole);
            }
        }
    }
    println!("ridge,caught in the wave left out,control");
    for (which, ridge) in RIDGES.iter().enumerate() {
        println!("{ridge},{},{}", mean_error(&found[which]), mean_error(&found[which + RIDGES.len()]));
    }
    Ok(())
}

/// The weighted sum of the formulas for each of the frequencies 1 to 47.
pub fn values(weights: &Weights, fourier: &Fourier, weighted: &[f64]) -> Result<Vec<f64>> {
    (1..FREQUENCIES)
        .map(|frequency| {
            let mut units = Units::new(weights, fourier, frequency);
            let mut sum = 0.0;
            for (name, weight) in FORMS.iter().zip(weighted).filter(|(_, weight)| **weight != 0.0) {
                let place = form(&mut units, name)?;
                sum += weight * units.graph.value(place);
            }
            Ok(sum)
        })
        .collect()
}

/// `sensitivity reach DIR UPDATES SEEDS RECIPE NAME=WEIGHT,...`: every start is turned by an angle towards another one, `cos · start + sin · other`,
/// and trained again: does the slope at the start foretell the change of the 47 strengths, and does the formula?
pub fn reach(directory: &Path, updates: usize, starts: &str, recipe: &str, formula: &str) -> Result<()> {
    const ANGLES: [f64; 7] = [0.03, 0.1, 0.2, 0.4, 0.8, 1.2, std::f64::consts::FRAC_PI_2];
    let (shape, fourier, weighted) = (shape(), Fourier::new(), weighted(formula)?);
    let count = FREQUENCIES - 1;
    let score = |params: &[f32]| values(&Weights::new(params, shape), &fourier, &weighted);
    let one = |seed: u32| -> Result<Vec<[f64; 4]>> {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let other = crate::data::initial(seed + 700, shape.width, shape.depth, shape.hidden);
        let (first, slopes) = load(&file_name(directory, recipe, updates, seed))?;
        let (batches, scored) = (start.batches(updates), score(&start.params)?);
        ANGLES
            .iter()
            .map(|angle| {
                let (sine, cosine) = angle.sin_cos();
                let turned: Vec<f32> = start
                    .params
                    .iter()
                    .zip(&other)
                    .map(|(own, other)| cosine as f32 * own + sine as f32 * other)
                    .collect();
                let last = Trajectory::passed(shape, &turned, &batches, PLAIN, &[updates]).remove(0);
                let last = strengths(&last, shape, &fourier);
                let seen: Vec<f64> = (0..count).map(|at| last[at] - first[at]).collect();
                let linear: Vec<f64> = slopes[..count]
                    .iter()
                    .map(|slope| {
                        slope
                            .iter()
                            .zip(&turned)
                            .zip(&start.params)
                            .map(|((s, new), old)| f64::from(s * (new - old)))
                            .sum()
                    })
                    .collect();
                let formula: Vec<f64> = score(&turned)?.iter().zip(&scored).map(|(new, old)| new - old).collect();
                Ok([
                    correlation(&linear, &seen),
                    correlation(&formula, &seen),
                    correlation(&first[..count], &last[..count]),
                    (power(&linear) / power(&seen)).sqrt(),
                ])
            })
            .collect()
    };
    let mut all = Vec::new();
    for starts in seeds(starts)?.chunks(THREADS) {
        let found: Vec<Result<Vec<[f64; 4]>>> = std::thread::scope(|scope| {
            let one = &one;
            let workers: Vec<_> = starts.iter().map(|&seed| scope.spawn(move || one(seed))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker turns a start")).collect()
        });
        all.extend(found.into_iter().collect::<Result<Vec<_>>>()?);
    }
    println!(
        "angle,change foretold by the slope,by the formula,old and new outcome,size of the foretold change over the seen"
    );
    for (place, angle) in ANGLES.iter().enumerate() {
        let column = |which: usize| mean_error(&all.iter().map(|one| one[place][which]).collect::<Vec<f64>>());
        println!("{angle:.2},{},{},{},{}", column(0), column(1), column(2), column(3));
    }
    Ok(())
}

/// `NAME=WEIGHT,...` as a weight for every formula.
pub fn weighted(sum: &str) -> Result<Vec<f64>> {
    let mut weights = vec![0.0; FORMS.len()];
    for term in sum.split(',') {
        let (name, weight) = term.split_once('=').ok_or("a term is NAME=WEIGHT")?;
        weights[FORMS.iter().position(|form| *form == name).ok_or("no such formula")?] = weight.parse()?;
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{self, P};
    use crate::model::Shape;

    /// The slopes of every formula in the first weights are its differences, and the row of 0 has none.
    #[test]
    fn slopes_of_the_formulas_are_differences() -> Result<()> {
        let (shape, fourier) = (Shape::new(128, 1, 128), Fourier::new());
        let params = data::initial(11, 128, 1, 128);
        let direction = data::Random(5).normals(params.len(), 0.1);
        for name in FORMS {
            let value = |step: f32| -> Result<f64> {
                let params: Vec<f32> = params.iter().zip(&direction).map(|(own, change)| own + step * change).collect();
                let weights = Weights::new(&params, shape);
                let mut units = Units::new(&weights, &fourier, 7);
                let place = form(&mut units, name)?;
                Ok(units.graph.value(place))
            };
            let weights = Weights::new(&params, shape);
            let mut units = Units::new(&weights, &fourier, 7);
            let place = form(&mut units, name)?;
            let slopes = weights.slopes(&units.slopes(place));
            assert!(name.starts_with("gram") || slopes[..128].iter().all(|&slope| slope == 0.0));
            assert!(slopes.len() == P * 128 + 2 * 128 * 128);
            let analytic: f64 = slopes.iter().zip(&direction).map(|(slope, change)| f64::from(slope * change)).sum();
            let numerical = (value(1e-3)? - value(-1e-3)?) / 2e-3;
            assert!((analytic - numerical).abs() < 1e-2 * numerical.abs().max(0.05), "{name} {analytic} {numerical}");
        }
        Ok(())
    }

    #[test]
    fn a_system_is_solved() {
        let found = solve(vec![vec![4.0, 1.0], vec![1.0, 3.0]], vec![6.0, 7.0]);
        assert!((found[0] - 1.0).abs() < 1e-12 && (found[1] - 2.0).abs() < 1e-12);
    }
}
