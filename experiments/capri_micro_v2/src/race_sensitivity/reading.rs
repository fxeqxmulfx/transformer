//! How alike the strengths of the frequencies are in runs of `sensitivity train`.

use super::FREQUENCIES;
use crate::Result;
use std::collections::BTreeMap;
use std::path::Path;

/// The strengths of the frequencies 1 to 47 of a run: 48 wins for its own reasons and is left out.
#[derive(Clone, Default)]
pub struct Outcome {
    /// The logarithm of `size` and of the table's share.
    pub strength: Vec<f64>,
    pub table: Vec<f64>,
    pub wins: Vec<f64>,
}

/// By run, then by update.
pub type Outcomes = BTreeMap<String, BTreeMap<usize, Outcome>>;

pub fn outcomes(file: &Path) -> Result<Outcomes> {
    let mut all = Outcomes::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        if fields[2].parse::<usize>()? == FREQUENCIES {
            continue;
        }
        let outcome = all.entry(fields[0].into()).or_default().entry(fields[1].parse()?).or_default();
        outcome.table.push(fields[3].parse::<f64>()?.ln());
        outcome.strength.push(fields[5].parse::<f64>()?.ln());
        outcome.wins.push(fields[9].parse()?);
    }
    Ok(all)
}

pub fn correlation(first: &[f64], second: &[f64]) -> f64 {
    let count = first.len() as f64;
    let (mean, other) = (first.iter().sum::<f64>() / count, second.iter().sum::<f64>() / count);
    let sum = |term: &dyn Fn(f64, f64) -> f64| -> f64 {
        first.iter().zip(second).map(|(x, y)| term(x - mean, y - other)).sum()
    };
    sum(&|x, y| x * y) / (sum(&|x, _| x * x) * sum(&|_, y| y * y)).sqrt()
}

/// The chance that a winner scores above a loser.
pub fn ordered(score: &[f64], wins: &[f64]) -> f64 {
    let (mut above, mut pairs) = (0.0, 0.0);
    for (winner, _) in score.iter().zip(wins).filter(|(_, win)| **win > 0.0) {
        for (loser, _) in score.iter().zip(wins).filter(|(_, win)| **win == 0.0) {
            above += if winner > loser {
                1.0
            } else if winner == loser {
                0.5
            } else {
                0.0
            };
            pairs += 1.0;
        }
    }
    above / pairs
}

/// `mean ± standard error`.
pub fn mean_error(values: &[f64]) -> String {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let spread = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0).max(1.0);
    format!("{mean:.3} ± {:.3}", (spread / count).sqrt())
}

/// `sensitivity compare FILE.csv BASE [RECIPE...]`: the correlation over the frequencies of the strengths of `BASE` and of every other
/// recipe of the same seed, at each update; then that of `BASE` with the next seed's.
pub fn compare(file: &Path, words: &[&str]) -> Result<()> {
    let all = outcomes(file)?;
    let base = *words.first().ok_or("compare needs a recipe")?;
    let seeds: Vec<&str> = all.keys().filter_map(|run| run.strip_prefix(base)?.strip_prefix('/')).collect();
    let updates: Vec<usize> = all[&format!("{base}/{}", seeds[0])].keys().copied().collect();
    let mut recipes: Vec<&str> = all.keys().filter_map(|run| Some(run.split_once('/')?.0)).collect();
    recipes.dedup();
    println!("recipe,update,networks,strength,table,wins,strengths of the kept waves,of the replaced");
    for recipe in recipes.iter().filter(|recipe| words.len() == 1 || words.contains(recipe)) {
        for update in &updates {
            let mut columns = [const { Vec::new() }; 5];
            for (place, seed) in seeds.iter().enumerate() {
                // The base against itself says nothing: it is compared with the next seed's.
                let other = if *recipe == base { seeds[(place + 1) % seeds.len()] } else { seed };
                let pair = [(base, *seed), (*recipe, other)].map(|(recipe, seed)| all.get(&format!("{recipe}/{seed}")));
                if let [Some(first), Some(second)] = pair
                    && let (Some(first), Some(second)) = (first.get(update), second.get(update))
                {
                    columns[0].push(correlation(&first.strength, &second.strength));
                    columns[1].push(correlation(&first.table, &second.table));
                    columns[2].push(correlation(&first.wins, &second.wins));
                    let kept = super::kept(seed.parse()?);
                    for (column, wanted) in [(3, true), (4, false)] {
                        let part = |all: &[f64]| -> Vec<f64> {
                            all.iter()
                                .zip(&kept)
                                .filter(|(_, kept)| **kept == wanted)
                                .map(|(value, _)| *value)
                                .collect()
                        };
                        columns[column].push(correlation(&part(&first.strength), &part(&second.strength)));
                    }
                }
            }
            let name = if *recipe == base { "next seed" } else { recipe };
            let [strength, table, wins, kept, replaced] = columns.each_ref().map(|column| mean_error(column));
            println!("{name},{update},{},{strength},{table},{wins},{kept},{replaced}", columns[0].len());
        }
    }
    Ok(())
}
