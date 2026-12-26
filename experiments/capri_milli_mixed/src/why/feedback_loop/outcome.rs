//! The waits of the runs of `cut`, and what each cut did to the ripening.

use crate::Result;
use serde_json::Value;
use std::collections::BTreeMap;

/// What a run says of the wait from the end of its cut: its length, or that it is longer than the run was.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Wait {
    Ended(f64),
    Longer(f64),
}

impl Wait {
    fn least(self) -> f64 {
        match self {
            Wait::Ended(wait) | Wait::Longer(wait) => wait,
        }
    }
}

/// One line of `cut`: its model, its kind and size as text, its length and its wait.
struct Outcome {
    model: String,
    kind: String,
    length: f64,
    wait: Wait,
}

fn read(line: &str) -> Result<Outcome> {
    let value: Value = serde_json::from_str(line)?;
    let number = |name: &str| value[name].as_f64().ok_or_else(|| format!("no {name} in {line:.80}"));
    let length = number("length")?;
    let wait = value["wait"].as_f64().map_or(Wait::Longer(number("updates")? - length), Wait::Ended);
    let kind = value["kind"].as_str().ok_or("no kind")?;
    let model = value["model"].as_str().ok_or("no model")?.rsplit('/').next().unwrap_or_default();
    let kind = if kind == "own" { "own".into() } else { format!("{kind}:{}", number("size")?) };
    Ok(Outcome { model: format!("{model} {}", number("update")?), kind, length, wait })
}

/// The mean and the root mean square distance from it, without bias; the second is not a number for one value.
pub fn spread(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    (mean, (values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt())
}

/// The ripening an update of a cut of `length` after which the wait is `wait`, where without it it is `natural`.
pub fn ripening(natural: f64, wait: f64, length: f64) -> f64 {
    (natural - wait) / length
}

/// `why feedback-loop outcome FILE...`: for each model the wait without a cut, of each order; for each kind the waits and the
/// ripening rate, and, of the kinds cut for two lengths, the rate between the two; then the rates over the models.
pub fn outcome(files: &[String]) -> Result<()> {
    let mut models: BTreeMap<String, Vec<Outcome>> = BTreeMap::new();
    for file in files {
        for line in std::fs::read_to_string(file)?.lines() {
            let one = read(line)?;
            models.entry(one.model.clone()).or_default().push(one);
        }
    }
    let mut rates: BTreeMap<String, Vec<(f64, bool)>> = BTreeMap::new();
    for (model, runs) in &models {
        let naturals: Vec<f64> =
            runs.iter().filter(|run| run.kind == "own" && run.length == 0.0).map(|run| run.wait.least()).collect();
        if naturals.is_empty() {
            continue;
        }
        let natural = naturals.iter().sum::<f64>() / naturals.len() as f64;
        println!("{model}: natural wait {naturals:.0?}, mean {natural:.0}");
        let mut cuts: Vec<&Outcome> = runs.iter().filter(|run| run.length > 0.0).collect();
        cuts.sort_by(|a, b| a.kind.cmp(&b.kind).then(a.length.total_cmp(&b.length)));
        for (at, one) in cuts.iter().enumerate() {
            let rate = ripening(natural, one.wait.least(), one.length);
            let least = matches!(one.wait, Wait::Longer(_));
            let mut text = format!("  {:12} {:6} wait {:?}  rate {rate:.2}", one.kind, one.length, one.wait);
            rates.entry(format!("{:12} {:6}", one.kind, one.length)).or_default().push((rate, least));
            if let Some(shorter) =
                at.checked_sub(1).map(|at| cuts[at]).filter(|other| other.kind == one.kind && other.length < one.length)
            {
                let within = (shorter.wait.least() - one.wait.least()) / (one.length - shorter.length);
                text += &format!("  within the cut {within:.2}");
                rates.entry(format!("{:12} within", one.kind)).or_default().push((within, least));
            }
            println!("{text}");
        }
    }
    println!("rates over the models: mean, standard deviation, each (< where the wait was longer than the run)");
    for (kind, rates) in &rates {
        let values: Vec<f64> = rates.iter().map(|rate| rate.0).collect();
        let (mean, deviation) = spread(&values);
        let each: String =
            rates.iter().map(|(rate, least)| format!("{}{rate:.2} ", if *least { "<" } else { "" })).collect();
        println!("  {kind}  {mean:.2} ± {deviation:.2}  {each}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cut that does nothing takes its length from the wait, and one that stops the ripening nothing.
    #[test]
    fn the_rate_is_one_without_an_effect_and_zero_when_stopped() {
        assert_eq!(ripening(20_000.0, 8_000.0, 12_000.0), 1.0);
        assert_eq!(ripening(20_000.0, 20_000.0, 12_000.0), 0.0);
    }

    #[test]
    fn a_run_without_a_switch_gives_the_least_wait() {
        let line =
            r#"{"model":"runs/s1","update":10,"kind":"clock","size":0.0,"length":4000,"wait":null,"updates":42000}"#;
        let one = read(line).unwrap();
        assert_eq!((one.wait, one.kind.as_str(), one.model.as_str()), (Wait::Longer(38_000.0), "clock:0", "s1 10"));
    }

    #[test]
    fn the_spread_is_without_bias() {
        assert_eq!(spread(&[1.0, 2.0, 3.0]), (2.0, 1.0));
    }
}
