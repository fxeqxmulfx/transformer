//! Compare separate constant-rate runs from the same seed. Each first hit
//! must come from its own complete audit. A missing trial has no outcome.
use super::solutions::{Replay, audit_seed};
use crate::Outcome;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

struct Rate {
    value: f64,
    runs: BTreeMap<u32, PathBuf>,
}

impl Rate {
    fn add(&mut self, seed: u32, directory: PathBuf) -> Outcome {
        if self.runs.insert(seed, directory).is_some() {
            return Err(format!("duplicate trial for seed {seed} at rate {}", self.value).into());
        }
        Ok(())
    }

    fn scan(&mut self, directory: &Path) -> Outcome {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if let Some(number) = name.strip_prefix("seed-") {
                let seed = number.parse::<u32>()?;
                if seed.to_string() != number || !entry.path().is_dir() {
                    return Err(format!("invalid seed directory {}", entry.path().display()).into());
                }
                self.add(seed, entry.path())?;
            }
        }
        Ok(())
    }

    fn verify(&self, seed: u32) -> Outcome<Trial> {
        let Some(directory) = self.runs.get(&seed) else {
            return Ok(Trial::Untested);
        };
        let audit = audit_seed(directory, seed, self.value, Replay::Disabled, &[], false)?;
        if !audit.checked_training {
            return Err("missing or inconsistent training KL0 count".into());
        }
        Ok(match audit.first {
            Some(epoch) => Trial::Hit(epoch),
            None => Trial::Miss,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Trial {
    Untested,
    Miss,
    Hit(usize),
}

fn row(seed: u32, trials: &[(f64, Trial)]) -> Outcome<String> {
    let mut fields = vec![seed.to_string()];
    let mut tested = 0;
    let mut hits = Vec::new();
    for &(rate, trial) in trials {
        tested += usize::from(trial != Trial::Untested);
        fields.push(match trial {
            Trial::Untested => String::from("untested"),
            Trial::Miss => String::from("miss"),
            Trial::Hit(epoch) => {
                hits.push((rate, epoch));
                epoch.to_string()
            }
        });
    }
    if tested == 0 {
        return Err(format!("no trials for seed {seed}").into());
    }
    fields.extend([tested.to_string(), hits.len().to_string()]);
    for selected in [hits.first(), hits.iter().min_by_key(|(_, epoch)| *epoch)] {
        match selected {
            Some((rate, epoch)) => fields.extend([rate.to_string(), epoch.to_string()]),
            None => fields.extend([String::new(), String::new()]),
        }
    }
    Ok(fields.join(","))
}

fn parse_rate(argument: &str) -> Outcome<(f64, &Path)> {
    let (value, directory) = argument.split_once(':').ok_or("expected rate=number:directory")?;
    let value = value.parse::<f64>()?;
    if !value.is_finite() || value <= 0.0 || directory.is_empty() {
        return Err("expected a positive finite rate and a directory".into());
    }
    Ok((value, Path::new(directory)))
}

fn selection(arguments: &[String]) -> Outcome<(Vec<Rate>, BTreeSet<u32>)> {
    let mut rates = Vec::<Rate>::new();
    let mut selected = BTreeSet::new();
    for argument in arguments {
        if let Some(numbers) = argument.strip_prefix("seeds=") {
            for number in numbers.split(',') {
                if !selected.insert(number.parse::<u32>()?) {
                    return Err(format!("duplicate selected seed {number}").into());
                }
            }
        } else if let Some(specification) = argument.strip_prefix("rate=") {
            let (value, directory) = parse_rate(specification)?;
            if let Some(rate) = rates.iter_mut().find(|rate| rate.value == value) {
                rate.scan(directory)?;
            } else {
                let mut rate = Rate { value, runs: BTreeMap::new() };
                rate.scan(directory)?;
                rates.push(rate);
            }
        } else {
            return Err(format!("unexpected argument {argument}").into());
        }
    }
    if selected.is_empty() {
        selected.extend(rates.iter().flat_map(|rate| rate.runs.keys().copied()));
    }
    if rates.is_empty() || selected.is_empty() {
        return Err("expected at least one rate and one seed".into());
    }
    Ok((rates, selected))
}

pub fn verify_rates(arguments: &[String]) -> Outcome {
    let (rates, seeds) = selection(arguments)?;
    let columns = rates.iter().map(|rate| format!("first_solution_{}", rate.value)).collect::<Vec<_>>().join(",");
    println!("seed,{columns},tested_rates,solving_rates,first_solving_rate,first_solution,fastest_rate,fastest_epoch");
    for seed in seeds {
        let mut trials = Vec::new();
        for rate in &rates {
            let trial = rate.verify(seed).map_err(|error| format!("seed {seed} rate {}: {error}", rate.value))?;
            trials.push((rate.value, trial));
        }
        println!("{}", row(seed, &trials)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_success_at_a_different_rate_keeps_the_missed_deadline_visible() -> Outcome {
        let trials = [(1.0, Trial::Miss), (0.5, Trial::Hit(1429)), (2.0, Trial::Hit(849))];
        assert_eq!(row(839559434, &trials)?, "839559434,miss,1429,849,3,2,0.5,1429,2,849");
        Ok(())
    }

    #[test]
    fn missing_trials_deadlines_and_ties_are_distinct() -> Outcome {
        assert!(row(0, &[(1.0, Trial::Untested)]).is_err());
        assert_eq!(row(1, &[(1.0, Trial::Miss), (0.5, Trial::Untested)])?, "1,miss,untested,1,0,,,,");
        assert_eq!(
            row(2, &[(2.0, Trial::Hit(100000)), (1.0, Trial::Hit(100000))])?,
            "2,100000,100000,2,2,2,100000,2,100000"
        );
        assert_eq!(row(3, &[(0.5, Trial::Hit(0))])?, "3,0,1,1,0.5,0,0.5,0");
        Ok(())
    }

    #[test]
    fn reject_duplicate_trials_and_invalid_rates() -> Outcome {
        let mut rate = Rate { value: 1.0, runs: BTreeMap::new() };
        rate.add(421, PathBuf::from("first"))?;
        assert!(rate.add(421, PathBuf::from("second")).is_err());
        assert!(matches!(rate.verify(422)?, Trial::Untested));
        for invalid in ["0:runs", "-1:runs", "inf:runs", "NaN:runs", "1:", "1"] {
            assert!(parse_rate(invalid).is_err());
        }
        assert_eq!(parse_rate("0.5:runs")?, (0.5, Path::new("runs")));
        Ok(())
    }
}
