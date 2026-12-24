//! What the first updates do to the first waves: equation (2) of `waves/ideal.md` against the exact slopes, how
//! long the waves of the units remember their first phases, and from when on a reading names the winners.

use super::judge::{Trained, correlation, mean, readings};
use super::{
    Complex, FREQUENCIES, HIDDEN, Network, REAL, SQUARE, State, TABLE, conjugate, functions, main_waves, power,
    powers_of, ranking, recipes, rows_of, small_gradient, spread, times, train_watched, unit_waves,
};
use std::fmt::Write;
use std::path::Path;

fn product_of(waves: &[Complex; 3]) -> Complex {
    times(waves[0], conjugate(times(waves[1], waves[2])))
}

/// The exact slope of every unit's waves under gradient flow of small logits in tied rows, in two parts: that of
/// `Up` and `Down` with the rows held still, and that of the rows. `[frequency − 1][unit]`.
fn exact_slopes(weights: &[f32]) -> [Vec<Vec<[Complex; 3]>>; 2] {
    let pull: Vec<f32> = small_gradient(weights, false).iter().map(|value| -value).collect();
    let rows = rows_of(&weights[..TABLE], false).0;
    let rows_pull = rows_of(&pull[..TABLE], false).0;
    let part = |rows: &[f32], from: &[f32]| {
        let (up, down) = (&from[TABLE..][..SQUARE], &from[TABLE + SQUARE..][..SQUARE]);
        unit_waves(&functions(rows, rows, rows, up, down))
    };
    [part(&rows, &pull), part(&rows_pull, weights)]
}

/// Equation (2), `û' = |R|² v̂ ŵ` and so on, against the exact slopes at the first weights.
pub fn slope(seeds: &[u32]) -> String {
    let lines = spread(seeds, |&seed| {
        let weights = Network::new(seed, REAL).weights;
        let rows = rows_of(&weights[..TABLE], false).0;
        let powers = powers_of(&rows);
        let waves =
            unit_waves(&functions(&rows, &rows, &rows, &weights[TABLE..][..SQUARE], &weights[TABLE + SQUARE..]));
        let foretold: Vec<Vec<[Complex; 3]>> = waves
            .iter()
            .zip(&powers)
            .map(|(units, power)| {
                let of = |&[read, divide, write]: &[Complex; 3]| {
                    [times(divide, write), times(read, conjugate(write)), times(read, conjugate(divide))]
                        .map(|way| (way.0 * power, way.1 * power))
                };
                units.iter().map(of).collect()
            })
            .collect();
        let flat = |waves: &[Vec<[Complex; 3]>]| -> Vec<f64> {
            waves.iter().flatten().flatten().flat_map(|wave| [wave.0, wave.1]).collect()
        };
        let foretold = flat(&foretold);
        let [units, table] = exact_slopes(&weights).map(|part| flat(&part));
        let whole: Vec<f64> = units.iter().zip(&table).map(|(one, two)| one + two).collect();
        let dot = |one: &[f64], two: &[f64]| one.iter().zip(two).map(|(x, y)| x * y).sum::<f64>();
        let factor = |values: &[f64]| dot(values, &foretold) / dot(&foretold, &foretold);
        let size = |values: &[f64]| (dot(values, values) / dot(&foretold, &foretold)).sqrt();
        [
            correlation(&foretold, &units),
            factor(&units),
            size(&units),
            correlation(&foretold, &whole),
            factor(&whole),
            size(&whole),
            size(&table),
        ]
    });
    let names = [
        "units' part: correlation",
        "units' part: factor of (2)",
        "units' part: size over (2)",
        "whole slope: correlation",
        "whole slope: factor of (2)",
        "whole slope: size over (2)",
        "rows' part: size over (2)",
    ];
    let mut out = format!("{} networks\n", seeds.len());
    for (place, name) in names.iter().enumerate() {
        writeln!(out, "  {name} {}", mean(&lines.iter().map(|line| line[place]).collect::<Vec<_>>())).unwrap();
    }
    out
}

const MEASURES: [&str; 6] = [
    "u with its first",
    "v with its first",
    "w with its first",
    "w with minus u",
    "phase of the drive kept",
    "sum of copies over sum of |u w|",
];

/// How much of `first` is left in `now`: correlations over all units and frequencies, and the mean cosine of the
/// turn of `φ_u − φ_v − φ_w`.
fn memory(first: &[Vec<[Complex; 3]>], now: &[Vec<[Complex; 3]>]) -> [f64; 6] {
    let pairs = || first.iter().flatten().zip(now.iter().flatten());
    let of = |sum: &dyn Fn(&[Complex; 3], &[Complex; 3]) -> f64| pairs().map(|(one, two)| sum(one, two)).sum::<f64>();
    let same = |role: usize| {
        let sizes = of(&|one, _| power(one[role])) * of(&|_, two| power(two[role]));
        of(&|one, two| times(one[role], conjugate(two[role])).0) / sizes.sqrt()
    };
    let copies = of(&|_, two| times(two[0], conjugate(two[2])).0);
    let sizes = (of(&|_, two| power(two[0])) * of(&|_, two| power(two[2]))).sqrt();
    let turn = |one: &[Complex; 3], two: &[Complex; 3]| {
        let (one, two) = (product_of(one), product_of(two));
        times(one, conjugate(two)).0 / (power(one) * power(two)).sqrt()
    };
    let turns = of(&turn) / (FREQUENCIES * HIDDEN) as f64;
    let loudness = of(&|_, two| (power(two[0]) * power(two[2])).sqrt());
    [same(0), same(1), same(2), -copies / sizes, turns, copies / loudness]
}

/// What one network says at one moment: its memory, then the AUC of every reading of its weights then.
struct Moment {
    network: usize,
    time: usize,
    numbers: Vec<f64>,
}

fn moment(network: usize, time: usize, first: &[f32], now: &[f32], shares: &[f64]) -> Moment {
    let waves = |weights: &[f32]| {
        unit_waves(&Network { recipe: REAL, weights: weights.to_vec(), write_scale: 1.0 }.functions())
    };
    let winners = main_waves(shares);
    let mut numbers = memory(&waves(first), &waves(now)).to_vec();
    numbers.extend(readings(now).iter().map(|(_, values)| ranking(values, &winners)));
    Moment { network, time, numbers }
}

fn table(title: &str, moments: &[&Moment]) -> String {
    let mut out = format!("\n{title}\n");
    let mut moments_in_time: Vec<usize> = moments.iter().map(|moment| moment.time).collect();
    moments_in_time.sort_unstable();
    moments_in_time.dedup();
    writeln!(out, "  at {moments_in_time:?}").unwrap();
    let labels = readings(&Network::new(1, REAL).weights);
    let names = MEASURES.iter().map(|name| (*name).to_owned());
    for (place, name) in names.chain(labels.iter().map(|(name, _)| format!("AUC, {name}"))).enumerate() {
        let of = |&time: &usize| {
            let now = moments.iter().filter(|moment| moment.time == time);
            mean(&now.map(|moment| moment.numbers[place]).collect::<Vec<_>>())
        };
        writeln!(out, "  {name}: {}", moments_in_time.iter().map(of).collect::<Vec<_>>().join(" | ")).unwrap();
    }
    out
}

/// Trains the recipes for the first updates and reads their waves at `updates`; the winners are those of `finals`.
pub fn early(names: &[&str], seeds: &[u32], updates: &[usize], finals: &[Trained]) -> String {
    let jobs: Vec<_> = recipes()
        .into_iter()
        .filter(|(name, _)| names.iter().any(|start| name.starts_with(start)))
        .flat_map(|(name, recipe)| seeds.iter().map(move |&seed| (name, recipe, seed)))
        .collect();
    let last = updates.iter().copied().max().unwrap_or(0);
    let moments = spread(&jobs, |&(name, recipe, seed)| {
        // The shared runs are networks of the real recipe.
        let known =
            |known: &&Trained| known.1 == seed && (known.0 == name || recipe == REAL && known.0.starts_with("shared"));
        let shares = &finals.iter().find(known).unwrap_or_else(|| panic!("no final shares of {name} {seed}")).2;
        let place = jobs.iter().position(|job| job.0 == name && job.2 == seed).unwrap();
        let first = Network::new(seed, recipe).weights;
        let mut out = Vec::new();
        train_watched(seed, recipe, last, &mut |step, network| {
            if updates.contains(&step) {
                out.push(moment(place, step, &first, &network.weights, shares));
            }
        });
        out
    });
    let moments: Vec<Moment> = moments.into_iter().flatten().collect();
    let mut out = String::new();
    let mut done: Vec<&str> = Vec::new();
    for (name, ..) in &jobs {
        if !done.contains(name) {
            done.push(name);
            let own: Vec<&Moment> = moments.iter().filter(|moment| jobs[moment.network].0 == *name).collect();
            out += &table(&format!("{name}: {} networks, updates", seeds.len()), &own);
        }
    }
    out
}

/// The same for the shared runs, from their checkpoints.
pub fn later(folder: &Path, seeds: &[u32], epochs: &[usize], finals: &[Trained]) -> crate::Result<String> {
    let moments = spread(seeds, |&seed| -> crate::Result<Vec<Moment>> {
        let load = |epoch: usize| -> crate::Result<Vec<f32>> {
            let run = format!("bounded-6-w128-d1-h128-s{seed}-0.001_0.01_1e-8/e{epoch:05}.bin");
            Ok(State::load(&folder.join(run))?.params)
        };
        let shares = &finals.iter().find(|known| known.1 == seed).ok_or("no final shares")?.2;
        let first = load(0)?;
        epochs.iter().map(|&epoch| Ok(moment(0, epoch, &first, &load(epoch)?, shares))).collect()
    });
    let moments: Vec<Moment> = moments.into_iter().collect::<crate::Result<Vec<_>>>()?.into_iter().flatten().collect();
    Ok(table(&format!("shared runs: {} networks, epochs", seeds.len()), &moments.iter().collect::<Vec<_>>()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two parts together are the change of the units' waves along a small step of the flow.
    #[test]
    fn the_slopes_are_those_of_the_flow() {
        let weights = Network::new(4, REAL).weights;
        let waves = |weights: &[f32]| {
            let rows = rows_of(&weights[..TABLE], false).0;
            unit_waves(&functions(&rows, &rows, &rows, &weights[TABLE..][..SQUARE], &weights[TABLE + SQUARE..]))
        };
        let gradient = small_gradient(&weights, false);
        let step = 1e-3 / gradient.iter().fold(0.0_f32, |most, value| most.max(value.abs()));
        let moved = |sign: f32| -> Vec<f32> {
            weights.iter().zip(&gradient).map(|(weight, pull)| weight - sign * step * pull).collect()
        };
        let (after, before) = (waves(&moved(1.0)), waves(&moved(-1.0)));
        let [units, rows] = exact_slopes(&weights);
        let (mut wrong, mut whole) = (0.0, 0.0);
        for place in 0..FREQUENCIES {
            for unit in 0..HIDDEN {
                for role in 0..3 {
                    let (one, two) = (units[place][unit][role], rows[place][unit][role]);
                    let change = (after[place][unit][role].0 - before[place][unit][role].0) / (2.0 * f64::from(step));
                    wrong += (one.0 + two.0 - change).powi(2);
                    whole += change * change;
                }
            }
        }
        assert!(wrong < 1e-4 * whole, "{wrong} {whole}");
    }

    #[test]
    fn memory_is_whole_at_the_start() {
        let first = unit_waves(&Network::new(4, REAL).functions());
        let same = memory(&first, &first);
        assert!(same[..3].iter().chain([&same[4]]).all(|value| (value - 1.0).abs() < 1e-9));
        assert!(same[3].abs() < 0.1);
    }
}
