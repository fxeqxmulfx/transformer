//! Every number of the notes from the files of the runs: the logs of the network, and what `train` and `foretell` printed.

use crate::Result;
use serde_json::Value;
use std::path::PathBuf;

/// The middle value, `None` standing for a run that has not come there, later than all others.
pub fn median(values: &[Option<f64>]) -> Option<f64> {
    let mut sorted: Vec<f64> = values.iter().map(|value| value.unwrap_or(f64::INFINITY)).collect();
    sorted.sort_by(f64::total_cmp);
    let count = sorted.len();
    if count == 0 {
        return None;
    }
    let middle = (sorted[(count - 1) / 2] + sorted[count / 2]) / 2.0;
    middle.is_finite().then_some(middle)
}

/// What a log of the network says of a run, in thousands of updates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Exit {
    /// The first report with a held-out loss below 4.3: whoever knows `c`, the hidden pairs and whether `a` is 0 has 4.46.
    pub loss: Option<f64>,
    /// The first report with more than 10% of the other held-out triples right.
    pub tenth: Option<f64>,
    /// The first reports with 10% and with 50% of the hidden pairs right.
    pub hidden: [Option<f64>; 2],
    /// The last report.
    pub last: f64,
    /// More than 6% of the triples trained on right at the last report with the held-out loss above that of a guess, `ln 97`.
    pub rote: bool,
}

/// The loss and the share right that a report gives after `name`.
fn scores(line: &str, name: &str) -> Option<[f64; 2]> {
    let mut words = line.split(name).nth(1)?.split_whitespace();
    let loss = words.next()?.parse().ok()?;
    (words.next()? == "acc").then_some(())?;
    Some([loss, words.next()?.parse().ok()?])
}

/// Reads the reports of a log; lines that are none are passed over.
pub fn exit(log: &str) -> Exit {
    let mut exit = Exit::default();
    let first = |place: &mut Option<f64>, there: bool, update: f64| {
        if there && place.is_none() {
            *place = Some(update);
        }
    };
    for line in log.lines() {
        let Some(update) = line.split_whitespace().next().and_then(|word| word.parse::<f64>().ok()) else { continue };
        let update = update / 1000.0;
        let (Some(seen), Some(held)) = (scores(line, "seen "), scores(line, "held-out ")) else { continue };
        first(&mut exit.loss, held[0] < 4.3, update);
        first(&mut exit.tenth, held[1] > 0.1, update);
        if let Some(pairs) = scores(line, "pairs ") {
            first(&mut exit.hidden[0], pairs[1] >= 0.1, update);
            first(&mut exit.hidden[1], pairs[1] >= 0.5, update);
        }
        exit.last = update;
        exit.rote = seen[1] > 0.06 && held[0] > 97f64.ln();
    }
    exit
}

fn shown(value: Option<f64>) -> String {
    value.map_or("-".to_string(), |value| format!("{value}"))
}

/// A folder of runs and the seeds asked for: of `FOLDER/sFIRST-LAST` those from the first to the last, of any other name all.
fn seeds_of(name: &str) -> (&str, std::ops::RangeInclusive<u64>) {
    let range = name.rsplit_once("/s").and_then(|(folder, seeds)| {
        let (first, last) = seeds.split_once('-')?;
        Some((folder, first.parse().ok()?..=last.parse().ok()?))
    });
    range.unwrap_or((name, 0..=u64::MAX))
}

/// `exits FOLDER...`: of the runs `FOLDER/sSEED/train.log`, or of `FOLDER/sFIRST-LAST` those seeds alone, the first reports of [`Exit`] and their medians.
pub fn exits(args: &[String]) -> Result<()> {
    for folder in args {
        let (folder, seeds) = seeds_of(folder);
        let mut runs: Vec<(u64, PathBuf)> = std::fs::read_dir(folder)?
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                let seed = path.file_name()?.to_str()?.strip_prefix('s')?.parse().ok()?;
                Some((seed, path.join("train.log")))
            })
            .filter(|(seed, log)| seeds.contains(seed) && log.exists())
            .collect();
        runs.sort();
        let mut exits = Vec::new();
        for (seed, log) in &runs {
            let exit = exit(&std::fs::read_to_string(log)?);
            let [tenth, half] = exit.hidden;
            println!(
                "{folder} s{seed}: loss {} tenth {} hidden {} {} last {}{}",
                shown(exit.loss),
                shown(exit.tenth),
                shown(tenth),
                shown(half),
                exit.last,
                if exit.rote { " by rote" } else { "" }
            );
            exits.push(exit);
        }
        let count = exits.len();
        let of = |name: &str, value: &dyn Fn(&Exit) -> Option<f64>| {
            let values: Vec<Option<f64>> = exits.iter().map(value).collect();
            let there = values.iter().flatten();
            if there.clone().count() == 0 {
                return format!("{name} 0 of {count}");
            }
            let (least, most) = there.clone().fold((f64::INFINITY, 0.0f64), |(l, m), &v| (l.min(v), m.max(v)));
            format!("{name} {} ({least} to {most}, {} of {count})", shown(median(&values)), there.count())
        };
        println!(
            "{folder}: median {}, {}, {}, {}; {} by rote",
            of("loss", &|exit| exit.loss),
            of("tenth", &|exit| exit.tenth),
            of("hidden tenth", &|exit| exit.hidden[0]),
            of("hidden half", &|exit| exit.hidden[1]),
            exits.iter().filter(|exit| exit.rote).count()
        );
    }
    Ok(())
}

/// The runs in what `train` or `foretell` printed: for each line `Setting ...` the lines of JSON after it, one for each seed.
pub fn blocks(text: &str) -> Vec<(String, Vec<Value>)> {
    let mut blocks: Vec<(String, Vec<Value>)> = Vec::new();
    for line in text.lines() {
        if line.starts_with("Setting ") {
            blocks.push((line.to_string(), Vec::new()));
        } else if let (Some((_, runs)), Ok(run)) = (blocks.last_mut(), serde_json::from_str::<Value>(line)) {
            runs.push(run);
        }
    }
    blocks
}

/// `read FILE...`: for each setting in the files the number of seeds, and of every mark that a summary has the median, the least, the largest and how many seeds came there;
/// of `foretell` the exit over what formula (1) says, `divisionForetold`, and over what [`super::single::Single`] does.
pub fn read(args: &[String]) -> Result<()> {
    for file in args {
        for (setting, runs) in blocks(&std::fs::read_to_string(file)?) {
            let field = |name: &str| {
                let rest = setting.split(&format!(" {name}: ")).nth(1).unwrap_or("?");
                rest.split([',', ' ']).next().unwrap_or("?").to_string()
            };
            let named = ["prime", "batch", "rate", "decay", "updates"].map(|name| format!("{name} {}", field(name)));
            let mut seeds: Vec<u64> = runs.iter().filter_map(|run| run["seed"].as_u64()).collect();
            seeds.sort_unstable();
            seeds.dedup();
            println!("{file}: {}, {} seeds", named.join(" "), seeds.len());
            if seeds.len() < runs.len() {
                println!("  WARNING: {} lines of {} seeds, a seed counts more than once", runs.len(), seeds.len());
            }
            let of = |name: String, values: Vec<Option<f64>>| {
                let there: Vec<f64> = values.iter().flatten().copied().collect();
                if there.is_empty() {
                    return println!("  {name}: 0 of {}", values.len());
                }
                let (least, most) = there.iter().fold((f64::INFINITY, 0.0f64), |(l, m), &v| (l.min(v), m.max(v)));
                let middle = median(&values).map_or("-".to_string(), |middle| format!("{middle:.4}"));
                println!("  {name}: median {middle} ({least:.4} to {most:.4}), {} of {}", there.len(), values.len());
            };
            for part in ["trained", "held", "hidden"] {
                for (place, mark) in super::training::MARKS.iter().enumerate() {
                    of(format!("{part} {mark}"), runs.iter().map(|run| run[part][place].as_f64()).collect());
                }
            }
            of("standstill".into(), runs.iter().map(|run| run["standstill"].as_f64()).collect());
            if runs.iter().any(|run| run["exit"].is_number()) {
                let ratio = |foretold: &dyn Fn(&Value) -> Option<f64>| {
                    runs.iter().map(|run| Some(run["exit"].as_f64()? / foretold(run)?)).collect()
                };
                of("exit over formula (1)".into(), ratio(&|run| run["divisionForetold"][0].as_f64()));
                of("exit over Single".into(), ratio(&|run| run["singleForetold"].as_f64()));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A log written by hand: the marks, a run by rote, and the line of the end, which is no report.
    #[test]
    fn a_known_log_is_read() {
        let log = "# head\n   250  train 9.9  seen 4.6 acc 0.02  held-out 4.7 acc 0.01  pairs 6.2 acc 0.00     0.6 s\n  \
                   500  train 4.6  seen 4.1 acc 0.05  held-out 4.29 acc 0.03  pairs 5.4 acc 0.10     1.1 s\n  \
                   750  train 2.6  seen 2.1 acc 0.26  held-out 2.2 acc 0.22  pairs 9.2 acc 0.55     2 s\n\
                   final  seen 2.2 acc 0.2  held-out 2.2 acc 0.2  pairs 1.2 acc 0.9\n";
        let there =
            Exit { loss: Some(0.5), tenth: Some(0.75), hidden: [Some(0.5), Some(0.75)], last: 0.75, rote: false };
        assert_eq!(exit(log), there);
        let rote = exit("  250  train 4  seen 3.9 acc 0.10  held-out 5.1 acc 0.02  pairs 8.0 acc 0.00  1 s\n");
        assert!(rote.rote && rote.loss.is_none() && rote.tenth.is_none());
    }

    #[test]
    fn a_folder_may_name_its_seeds() {
        assert_eq!(seeds_of("runs/cohort/s100-107"), ("runs/cohort", 100..=107));
        assert_eq!(seeds_of("runs/switch-decay0.04"), ("runs/switch-decay0.04", 0..=u64::MAX));
    }

    #[test]
    fn the_median_counts_who_never_came() {
        assert_eq!(median(&[Some(3.0), None, Some(1.0)]), Some(3.0));
        assert_eq!(median(&[Some(3.0), None, None]), None);
        assert_eq!(median(&[Some(3.0), Some(1.0)]), Some(2.0));
    }

    /// Two runs of `train` in one file are two settings, not one of twice the seeds.
    #[test]
    fn two_settings_in_a_file_stay_apart() {
        let text = "command\nSetting { a: 1 }\n{\"seed\":1}\n{\"seed\":2}\ncommand\nSetting { a: 2 }\n{\"seed\":1}\n";
        let found = blocks(text);
        assert_eq!(found.iter().map(|(_, runs)| runs.len()).collect::<Vec<_>>(), [2, 1]);
    }
}
