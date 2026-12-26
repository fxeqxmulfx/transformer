//! The waits of the runs of `cut`, and what each cut did to the ripening.

use super::crossing;
use crate::Result;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// What a run says of the wait from the end of its cut: its length, or that it is longer than the run was.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Wait {
    Ended(f64),
    Longer(f64),
}

impl Wait {
    fn least(self) -> f64 {
        match self {
            Wait::Ended(wait) | Wait::Longer(wait) => wait,
        }
    }

    fn text(self) -> String {
        match self {
            Wait::Ended(wait) => format!("{wait:.0}"),
            Wait::Longer(wait) => format!("over {wait:.0}"),
        }
    }
}

/// One run: its model and the update it starts from, its kind and size, its length and its wait.
struct Outcome {
    model: String,
    update: usize,
    kind: String,
    length: f64,
    wait: Wait,
}

/// The name of the model of `dir`: its last part, and of a refit's `NAME/PART/model` those before it.
fn name_of(dir: &str) -> String {
    let parts: Vec<&str> = dir.split('/').collect();
    match parts[..] {
        [.., name, part, "model"] => format!("{name} refit, {part}"),
        [.., name] => name.into(),
        [] => String::new(),
    }
}

/// A line of `cut`.
fn read(line: &str) -> Result<Outcome> {
    let value: Value = serde_json::from_str(line)?;
    let number = |name: &str| value[name].as_f64().ok_or_else(|| format!("no {name} in {line:.80}"));
    let length = number("length")?;
    let wait = value["wait"].as_f64().map_or(Wait::Longer(number("updates")? - length), Wait::Ended);
    let kind = value["kind"].as_str().ok_or("no kind")?;
    let kind = if kind == "own" { "own".into() } else { format!("{kind}:{}", number("size")?) };
    let model = name_of(value["model"].as_str().ok_or("no model")?);
    Ok(Outcome { model, update: number("update")? as usize, kind, length, wait })
}

/// `[update, right]` of the hidden pairs, of the reports of `recipe` in `log`.
fn reports(log: &str) -> Vec<[f64; 2]> {
    let one = |line: &str| {
        let update = line.split_whitespace().next()?.parse().ok()?;
        let right = line.split("pairs ").nth(1)?.split_whitespace().nth(2)?.parse().ok()?;
        Some([update, right])
    };
    log.lines().filter_map(one).collect()
}

/// The saved run itself as a natural run from `update`, out of its log.
fn natural(log: &str, update: usize) -> Result<Outcome> {
    let after: Vec<[f64; 2]> =
        reports(&std::fs::read_to_string(log)?).into_iter().filter(|report| report[0] >= update as f64).collect();
    let end = after.last().ok_or("no reports")?[0] - update as f64;
    let wait = crossing(&after, 0.1).map_or(Wait::Longer(end), |at| Wait::Ended(at - update as f64));
    let model = name_of(&Path::new(log).parent().ok_or("no directory")?.to_string_lossy());
    Ok(Outcome { model, update, kind: "own".into(), length: 0.0, wait })
}

/// The mean and the root mean square distance from it, without bias; the second is not a number for one value.
fn spread(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    (mean, (values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt())
}

/// The ripening an update when `updates` of them take the wait from `before` to `after`.
fn ripening(before: f64, after: f64, updates: f64) -> f64 {
    (before - after) / updates
}

/// The rates of each kind over the models, each with whether it is an upper bound.
type Rates = BTreeMap<String, Vec<(f64, bool)>>;

/// Prints the runs of one model from one update and adds their rates.
fn of_model(runs: &[&Outcome], rates: &mut Rates) {
    let naturals: Vec<f64> =
        runs.iter().filter(|run| run.kind == "own" && run.length == 0.0).map(|run| run.wait.least()).collect();
    let natural = (!naturals.is_empty()).then(|| naturals.iter().sum::<f64>() / naturals.len() as f64);
    println!("{} from {}: waits without a cut {naturals:.0?}", runs[0].model, runs[0].update);
    let mut cuts: Vec<&&Outcome> = runs.iter().filter(|run| run.length > 0.0).collect();
    cuts.sort_by(|a, b| a.kind.cmp(&b.kind).then(a.length.total_cmp(&b.length)));
    for (at, one) in cuts.iter().enumerate() {
        let least = matches!(one.wait, Wait::Longer(_));
        let mut text = format!("  {:14} {:6}  wait {:11}", one.kind, one.length, one.wait.text());
        if let Some(natural) = natural {
            let rate = ripening(natural, one.wait.least(), one.length);
            text += &format!("  rate {rate:.2}");
            rates.entry(format!("{:14} {:6}", one.kind, one.length)).or_default().push((rate, least));
        }
        let shorter = at.checked_sub(1).map(|at| cuts[at]).filter(|other| other.kind == one.kind);
        if let Some(shorter) = shorter.filter(|other| other.length < one.length) {
            let within = ripening(shorter.wait.least(), one.wait.least(), one.length - shorter.length);
            text += &format!("  from {} on {within:.2}", shorter.length);
            let name = format!("{:14} {:6} to {}", one.kind, shorter.length, one.length);
            rates.entry(name).or_default().push((within, least));
        }
        println!("{text}");
    }
}

/// `why feedback-loop outcome FILE...`, each the lines of `cut` or `LOG:UPDATE`, the log of a saved run, for its own wait from
/// that update. For each model and update the waits and the ripening rates, against the wait without a cut and between
/// two lengths of one kind; where one kind and length was run from two updates of a model, the rate between those,
/// the ripening of the run itself in the unit of that cut's waits; then the rates over the models.
pub fn outcome(files: &[String]) -> Result<()> {
    let mut all = Vec::new();
    for file in files {
        match file.rsplit_once(':') {
            Some((log, update)) => all.push(natural(log, update.parse()?)?),
            None => {
                for line in std::fs::read_to_string(file)?.lines() {
                    all.push(read(line)?);
                }
            }
        }
    }
    let mut models: BTreeMap<(&str, usize), Vec<&Outcome>> = BTreeMap::new();
    all.iter().for_each(|one| models.entry((&one.model, one.update)).or_default().push(one));
    let mut rates = Rates::new();
    models.values().for_each(|runs| of_model(runs, &mut rates));
    for (at, one) in all.iter().enumerate().filter(|(_, one)| one.length > 0.0) {
        let same = |other: &&Outcome| {
            (&other.model, &other.kind, other.length) == (&one.model, &one.kind, one.length)
                && other.update > one.update
        };
        for later in all.iter().filter(same) {
            let rate = ripening(one.wait.least(), later.wait.least(), (later.update - one.update) as f64);
            println!("{}: with its clock from {} to {}: {rate:.2}", one.model, all[at].update, later.update);
            let name = format!("{:14} {:6} after the run itself", one.kind, one.length);
            rates.entry(name).or_default().push((rate, false));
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
        assert_eq!((one.wait, one.kind.as_str(), one.model.as_str()), (Wait::Longer(38_000.0), "clock:0", "s1"));
        assert_eq!(name_of("runs/refit/s1/same/model"), "s1 refit, same");
    }

    #[test]
    fn a_log_gives_the_reports_of_the_hidden_pairs() {
        let log = "# header, pairs 3\n   250  train 4.5  seen 5.1 acc 0.01  held-out 5.1 acc 0.02  pairs 6.7 acc 0.0025     0.2 s\nfinal  seen 1 acc 1";
        assert_eq!(reports(log), vec![[250.0, 0.0025]]);
    }

    #[test]
    fn the_spread_is_without_bias() {
        assert_eq!(spread(&[1.0, 2.0, 3.0]), (2.0, 1.0));
    }
}
