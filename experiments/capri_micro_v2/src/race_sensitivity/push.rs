//! The first push, by hand: what the first updates do to every start before any wave is learned, and the start steered along a slope.

use super::forms::{FORMS, centered, form_slopes, weighted};
use super::graph::Matrix;
use super::reading::{self, correlation, mean_error};
use super::{FREQUENCIES, Fourier, Start, Weights, file_name, load, log, on_card, seeds, shape};
use crate::Result;
use crate::data;
use crate::engine::{Engine, State};
use crate::race_causes::host::Host;
use crate::waves;
use kernite_cuda::Cuda;
use std::path::Path;

/// Every weight moves by as much as Adam moves it when its gradient keeps its sign, in units of the deviation of a first weight.
const STRIDE: f64 = 0.1;

/// At the first weights every cell answers `a`: the loss is about `z_a − z_{a/b}`, and through the odd half of the activation,
/// `h/2`, the block gives `z_a` the term `⟨r_a, M r_a⟩ / 2`, `M = Up · Down`. Its mean over the cells is the trace of `G M / 2`, `G = Σ_t r_t r_tᵀ`.
/// Its gradient is `G Downᵀ` in `Up`, `Upᵀ G` in `Down` and `r (M + Mᵀ)` in the row `r`. This follows the descent for a way of
/// `length` first deviations, each weight a stride down the sign of its gradient, as Adam does.
pub fn pushed(weights: &Weights, length: f64) -> Weights {
    pushed_by(weights, length, ODD)
}

/// The odd half of the activation alone, `h/2` up to a factor that no sign sees.
pub const ODD: [f64; 2] = [1.0, 0.0];

/// Both halves to second order: the means of `f′` and `f″` over `h` of variance 2, that of `u(a) + v(b)` at the first weights. With
/// `v` averaged out, `f(u + v)` is `mean f′ · u + mean f″ · (u² − 1) / 2` and a constant (Hermite).
pub fn both_halves() -> [f64; 2] {
    let activation = |value: f64| 6.0 * (value / 6.0).tanh() / (1.0 + (-value).exp());
    let (mut whole, mut first, mut second) = (0.0, 0.0, 0.0);
    for step in -4000..=4000 {
        let value = f64::from(step) * 2e-3;
        // `E f′ = E h f / 2` and `E f″ = E (h² − 2) f / 4`.
        let density = (-value * value / 4.0).exp();
        whole += density;
        first += density * value * activation(value) / 2.0;
        second += density * (value * value - 2.0) * activation(value) / 4.0;
    }
    [first / whole, second / whole]
}

/// The gradient of the mean of `Σ_i w_i(a) (first · u_i(a) + second · (u_i(a)² − 1) / 2)` over the numbers `a`, times their count, in `Up`, `Down` and the rows.
fn descent(rows: &Matrix, up: &Matrix, down: &Matrix, [first, second]: [f64; 2]) -> [Matrix; 3] {
    let (count, width, hidden) = (rows.rows, rows.columns, up.columns);
    let (mut read, mut write) = (Matrix::zeros(count, hidden), Matrix::zeros(count, hidden));
    read.add_product(rows, up);
    write.add_product_back(rows, down);
    // What asks of `u`, and what asks of `w`.
    for (read, write) in read.values.iter_mut().zip(&mut write.values) {
        let (own, asked) = (*read, *write);
        *write = asked * (first + second * own);
        *read = first * own + second * (own * own - 1.0) / 2.0;
    }
    let mut slopes = [Matrix::zeros(width, hidden), Matrix::zeros(hidden, width), Matrix::zeros(count, width)];
    slopes[0].add_front_product(rows, &write);
    slopes[1].add_front_product(&read, rows);
    slopes[2].add_product(&read, down);
    slopes[2].add_product_back(&write, up);
    slopes
}

/// `pushed` with the two halves of the activation in these amounts.
pub fn pushed_by(weights: &Weights, length: f64, halves: [f64; 2]) -> Weights {
    let deviation = 1.0 / (weights.up.rows as f64).sqrt();
    let width = weights.up.rows;
    let count = weights.rows.len() / width;
    let (mut up, mut down) = (weights.up.clone(), weights.down.clone());
    let mut rows = Matrix::new(count, width, weights.rows.clone());
    let strides = (length / STRIDE).ceil() as usize;
    for _ in 0..strides {
        let stride = length / strides as f64;
        let slopes = descent(&rows, &up, &down, halves);
        let step = |own: &mut Matrix, slope: &Matrix, size: f64| {
            own.values.iter_mut().zip(&slope.values).for_each(|(own, slope)| *own -= size * slope.signum());
        };
        step(&mut up, &slopes[0], stride * deviation);
        step(&mut down, &slopes[1], stride * deviation);
        step(&mut rows, &slopes[2], stride);
        for row in rows.values.chunks_exact_mut(width) {
            let root = (row.iter().map(|value| value * value).sum::<f64>() / width as f64).sqrt();
            row.iter_mut().for_each(|value| *value /= root);
        }
    }
    Weights { rows: rows.values, scales: weights.scales.clone(), up, down }
}

/// Which waves of a network are steered: `count` of the 47, drawn by the seed.
pub fn wanted(seed: u32, count: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (1..FREQUENCIES).collect();
    data::Random(0x7374656572000000 + u64::from(seed)).shuffle(&mut all);
    all.truncate(count);
    all
}

pub fn unit(mut values: Vec<f32>) -> Vec<f32> {
    let size = values.iter().map(|value| f64::from(*value).powi(2)).sum::<f64>().sqrt() as f32;
    values.iter_mut().for_each(|value| *value /= size);
    values
}

/// `sensitivity steer OUT.csv DIR UPDATES SEEDS RECIPE STEP COUNT NAME=WEIGHT,... KIND,...`: for `COUNT` waves of every network the start is moved by a way of length `STEP` along the
/// slope of the wave (`slope`), of the formula (`formula`), of the formula in `Up` and `Down` alone with the table left as it is (`units`) and at random (`random`), and trained for 3000 updates, read at `UPDATES` and at the end.
#[expect(clippy::too_many_arguments)]
pub fn steer(
    out: &Path,
    directory: &Path,
    updates: usize,
    starts: &str,
    recipe: &str,
    step: f32,
    count: usize,
    formula: &str,
    kinds: &str,
) -> Result<()> {
    let (shape, fourier, weights) = (shape(), Fourier::new(), weighted(formula)?);
    let (mut file, done) = log(out)?;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(1, shape.width, shape.depth, shape.hidden))?;
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let batches = start.batches(3000);
        let slopes = centered(load(&file_name(directory, recipe, updates, seed))?.1);
        let read = Weights::new(&start.params, shape);
        let mut sum = vec![vec![0.0f32; start.params.len()]; FREQUENCIES];
        for (name, &weight) in FORMS.iter().zip(&weights).filter(|(_, weight)| **weight != 0.0) {
            for (sum, slope) in sum.iter_mut().zip(form_slopes(&read, &fourier, name)?) {
                sum.iter_mut().zip(slope).for_each(|(sum, slope)| *sum += weight as f32 * slope);
            }
        }
        let mut jobs: Vec<(String, Vec<f32>)> = Vec::new();
        for frequency in wanted(seed, count) {
            let chance = data::Random(u64::from(seed) * 100 + frequency as u64).normals(start.params.len(), 1.0);
            jobs.push((format!("slope-{frequency}/{seed}"), unit(slopes[frequency - 1].clone())));
            jobs.push((format!("formula-{frequency}/{seed}"), unit(sum[frequency - 1].clone())));
            let mut units = sum[frequency - 1].clone();
            units[..shape.up(0)].fill(0.0);
            jobs.push((format!("units-{frequency}/{seed}"), unit(units)));
            jobs.push((format!("random-{frequency}/{seed}"), unit(chance)));
        }
        jobs.retain(|(run, _)| !done.contains(run) && kinds.split(',').any(|kind| run.starts_with(kind)));
        for (run, direction) in &jobs {
            let first: Vec<f32> = start.params.iter().zip(direction).map(|(own, way)| own + step * way).collect();
            let ends = on_card(&mut engine, &first, &batches, &[updates, 3000])?;
            let row = |(update, params): (usize, &Vec<f32>)| waves::rows(run, update, params, shape).join("\n") + "\n";
            let rows: String = [updates, 3000].into_iter().zip(&ends).map(row).collect();
            std::io::Write::write_all(&mut file, rows.as_bytes())?;
        }
    }
    Ok(())
}

/// `sensitivity pushes SEEDS FILE-WITH-{S}...`: how far the networks of these checkpoints have gone from their first weights
/// along the first stride of the push, in first deviations (`τ`), for `Up`, `Down` and the rows, and the cosine
/// between the way they went and the push.
pub fn pushes(starts: &str, files: &[&str]) -> Result<()> {
    let (shape, starts) = (shape(), seeds(starts)?);
    println!("file,way in Up,cosine,way in Down,cosine,way in the rows,cosine");
    for file in files {
        let mut columns = [const { Vec::new() }; 6];
        for &seed in &starts {
            let first = Weights::new(&data::initial(seed, shape.width, shape.depth, shape.hidden), shape);
            let last = State::load(Path::new(&file.replace("{S}", &seed.to_string())))?;
            let last = Weights::new(&last.params, shape);
            let push = pushed(&first, STRIDE);
            let pairs = [
                (&first.up.values, &last.up.values, &push.up.values),
                (&first.down.values, &last.down.values, &push.down.values),
                (&first.rows, &last.rows, &push.rows),
            ];
            for (place, (first, last, push)) in pairs.into_iter().enumerate() {
                let way: Vec<f64> = last.iter().zip(first).map(|(last, first)| last - first).collect();
                let along: Vec<f64> = push.iter().zip(first).map(|(push, first)| push - first).collect();
                let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(l, r)| l * r).sum::<f64>();
                let square = dot(&along, &along);
                columns[2 * place].push(STRIDE * dot(&way, &along) / square);
                columns[2 * place + 1].push(dot(&way, &along) / (square * dot(&way, &way)).sqrt());
            }
        }
        let name = file.rsplit('/').next().unwrap_or(file);
        println!("{name},{}", columns.each_ref().map(|column| mean_error(column)).join(","));
    }
    Ok(())
}

/// `sensitivity steered BASE.csv RECIPE STEERED.csv`: how much the strength of the steered wave changes, how often it wins with and without the push, and the agreement of
/// the other 46 waves with the start that was not pushed.
pub fn steered(base: &Path, recipe: &str, file: &Path) -> Result<()> {
    let (bases, all) = (reading::outcomes(base)?, reading::outcomes(file)?);
    println!(
        "push,update,pushes,change of the wave's strength,wins,won before,wins if it lost before,strengths of the others,winners among the others"
    );
    for kind in ["slope", "formula", "units", "random"] {
        let updates: std::collections::BTreeSet<usize> = all.values().flat_map(|run| run.keys().copied()).collect();
        for update in updates {
            let mut columns = [const { Vec::new() }; 6];
            for (run, outcome) in &all {
                let Some((frequency, seed)) = run.strip_prefix(kind).and_then(|rest| rest[1..].split_once('/')) else {
                    continue;
                };
                let place = frequency.parse::<usize>()? - 1;
                let Some(before) = bases.get(&format!("{recipe}/{seed}")).and_then(|run| run.get(&update)) else {
                    continue;
                };
                let Some(after) = outcome.get(&update) else { continue };
                let others = |all: &[f64]| -> Vec<f64> {
                    all.iter().enumerate().filter(|(at, _)| *at != place).map(|(_, value)| *value).collect()
                };
                columns[0].push(after.strength[place] - before.strength[place]);
                columns[1].push(after.wins[place]);
                columns[2].push(before.wins[place]);
                if before.wins[place] == 0.0 {
                    columns[3].push(after.wins[place]);
                }
                columns[4].push(correlation(&others(&after.strength), &others(&before.strength)));
                columns[5].push(correlation(&others(&after.wins), &others(&before.wins)));
            }
            println!(
                "{kind},{update},{},{}",
                columns[0].len(),
                columns.each_ref().map(|column| mean_error(column)).join(",")
            );
        }
    }
    Ok(())
}

/// `sensitivity valley SEEDS RECIPE`: the mean loss of the pushed starts over the whole table by the length of the push, and the length at which
/// it is least: where the push has to end, from the first weights alone.
pub fn valley(starts: &str, recipe: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let lengths: Vec<f64> = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5].to_vec();
    let mut losses = vec![Vec::new(); lengths.len()];
    let mut least = Vec::new();
    for seed in seeds(starts)? {
        let mut start = Start::new(seed, &format!("{recipe}+whole"), shape, &fourier)?;
        start.cells.sort_unstable();
        let weights = Weights::new(&start.params, shape);
        for (&length, losses) in lengths.iter().zip(&mut losses) {
            let pushed = pushed(&weights, length);
            let mut params: Vec<f32> = Vec::new();
            for (row, scale) in pushed.rows.chunks_exact(shape.width).zip(&pushed.scales) {
                params.extend(row.iter().map(|value| *value as f32 * scale));
            }
            params.extend(pushed.up.values.iter().chain(&pushed.down.values).map(|value| *value as f32));
            losses.push(Host::new(shape, params).score(&start.cells).1);
        }
        let last = |at: &usize| *losses[*at].last().expect("a loss was read");
        let best = (0..lengths.len()).min_by(|one, two| last(one).total_cmp(&last(two))).expect("lengths");
        least.push(lengths[best]);
    }
    for (length, losses) in lengths.iter().zip(&losses) {
        println!("{length},{}", mean_error(losses));
    }
    println!("least at {}", mean_error(&least));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The push lowers the copies of the waves, which it descends, and leaves the start alone at length 0.
    #[test]
    fn the_push_lowers_the_copies() -> Result<()> {
        let (shape, fourier) = (shape(), Fourier::new());
        let start = Weights::new(&Start::new(1001, "equal", shape, &fourier)?.params, shape);
        let copies = |weights: &Weights| -> f64 {
            let mut map = Matrix::zeros(128, 128);
            map.add_product(&weights.up, &weights.down);
            let mut written = Matrix::zeros(data::P, 128);
            written.add_product(&Matrix::new(data::P, 128, weights.rows.clone()), &map);
            written.values.iter().zip(&weights.rows).map(|(written, row)| written * row).sum::<f64>() / 128.0
        };
        assert!((copies(&pushed(&start, 0.0)) - copies(&start)).abs() < 1e-12);
        let ways: Vec<f64> = [0.0, 0.3, 1.0].iter().map(|&length| copies(&pushed(&start, length))).collect();
        assert!(ways[0].abs() < 20.0 && ways[1] < ways[0] - 20.0 && ways[2] < ways[1] - 20.0, "{ways:?}");
        Ok(())
    }

    #[test]
    fn steered_waves_differ() {
        let all = wanted(1001, 3);
        assert!(all.len() == 3 && all[0] != all[1] && all.iter().all(|frequency| (1..48).contains(frequency)));
    }
}
