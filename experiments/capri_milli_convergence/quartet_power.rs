//! Test the power measurements and the plateau criterion in tracks/quartet-power.md.
use super::{Result, fs, spectrum};
use std::path::Path;

pub const CONTRASTS: [&str; 4] = [
    "odd_share",
    "within_share",
    "log_odd_power",
    "log_total_power",
];

pub fn contrasts(headings: &[&str], fields: &[&str]) -> Result<[f64; CONTRASTS.len()]> {
    let power = |name| -> Result<f64> {
        let column = headings
            .iter()
            .position(|&heading| heading == name)
            .ok_or("missing power")?;
        let value: f64 = fields[column].parse()?;
        if !value.is_finite() || value < 0.0 {
            return Err("invalid character power".into());
        }
        Ok(value)
    };
    let odd = power("odd_power")?;
    let within = odd + power("paired_power")?;
    let total = within + power("invariant_power")?;
    if odd == 0.0 || !total.is_finite() {
        return Err("undefined log power".into());
    }
    Ok([odd / total, within / total, odd.ln(), total.ln()])
}

const SAMPLE: usize = 16384;
const INTERVAL: usize = 10000;

struct Snapshot {
    seed: usize,
    exit: bool,
    values: [f64; 6],
}

fn ordinary_history(samples: &str) -> Result<(Vec<usize>, Option<usize>)> {
    let mut rows = samples.lines();
    let header = rows.next().ok_or("missing samples")?;
    if header.split('\t').nth(4) != Some("ordinary_correct") {
        return Err("wrong sample columns".into());
    }
    let mut correct = Vec::new();
    let mut crossing = None;
    for step in (250..=9 * INTERVAL).step_by(250) {
        let row: Vec<_> = rows
            .next()
            .ok_or("incomplete history")?
            .split('\t')
            .collect();
        if row.len() != 19 || row[0].parse::<usize>()? != step || row[5].parse::<usize>()? != SAMPLE
        {
            return Err("unexpected ordinary sample".into());
        }
        let count = row[4].parse::<usize>()?;
        if count > SAMPLE {
            return Err("impossible ordinary count".into());
        }
        if count >= SAMPLE / 2 {
            crossing.get_or_insert(step);
        }
        if step % INTERVAL == 0 {
            correct.push(count);
        }
    }
    Ok((correct, crossing))
}

fn snapshots(root: &Path, seed: usize, show: bool) -> Result<Vec<Snapshot>> {
    let folder = format!("seed-{seed}/shuffle-48");
    let samples = fs::read_to_string(root.join(&folder).join("samples.tsv"))?;
    let (counts, crossing) = ordinary_history(&samples)?;
    let powers = fs::read_to_string(root.join(format!("quartet-power/seed-{seed}.tsv")))?;
    let headings: Vec<_> = powers
        .lines()
        .next()
        .ok_or("missing headings")?
        .split('\t')
        .collect();
    let trace = fs::read_to_string(root.join(format!("transition/check-{seed}/trace-48.tsv")))?;
    let mut lines = trace.lines();
    let header: Vec<_> = lines.next().ok_or("missing trace")?.split('\t').collect();
    if header.get(20) != Some(&"wrong_modulo_24") {
        return Err("unexpected quartet column".into());
    }
    let mut ordinary = lines
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .filter(|row| row.get(3) == Some(&"ordinary"));
    let mut retained = Vec::new();
    for (index, &expected) in counts[..8].iter().enumerate() {
        let step = (index + 1) * INTERVAL;
        let (mut total, mut correct, mut errors) = (0, 0, 0);
        for changed in ["0", "1"] {
            let row = ordinary.next().ok_or("missing ordinary replay")?;
            if row.len() != header.len()
                || row[0].parse::<usize>()? != seed
                || row[1] != "shuffle-48"
                || row[2].parse::<usize>()? != step
                || row[4] != changed
            {
                return Err("wrong replay row".into());
            }
            total += row[5].parse::<usize>()?;
            correct += row[6].parse::<usize>()?;
            errors += row[20].parse::<usize>()?;
        }
        let inside = correct + errors;
        if total != SAMPLE || correct != expected || inside > total {
            return Err("replay disagrees with training".into());
        }
        if 5 * inside < 4 * total || crossing.is_some_and(|first| first <= step) {
            continue;
        }
        let exit = crossing.is_some_and(|first| first <= step + INTERVAL);
        let fields = spectrum(&powers, &format!("{folder}/weights-{step}.f32"))?;
        let [odd, within, log_odd, log_total] = contrasts(&headings, &fields)?;
        let accuracy = correct as f64 / total as f64;
        retained.push(Snapshot {
            seed,
            exit,
            values: [odd, within, log_odd, log_total, accuracy, step as f64],
        });
        if show {
            println!(
                "{seed}\t{step}\t{inside}\t{correct}\t{exit}\t{odd:.8}\t{within:.8}\t{log_odd:.8}\t{log_total:.8}"
            );
        }
    }
    if ordinary.next().is_some() {
        return Err("extra ordinary replay".into());
    }
    Ok(retained)
}

fn compare(rows: &[Snapshot], seed: Option<usize>, index: usize) -> (f64, usize) {
    let mut credit = 0.0;
    let mut pairs = 0;
    let selected = rows
        .iter()
        .filter(|row| seed.is_none_or(|number| row.seed == number));
    for positive in selected.clone().filter(|row| row.exit) {
        for negative in selected.clone().filter(|row| !row.exit) {
            credit += if positive.values[index] == negative.values[index] {
                0.5
            } else {
                f64::from(positive.values[index] > negative.values[index])
            };
            pairs += 1;
        }
    }
    (credit, pairs)
}

pub fn plateau(root: &Path, seeds: &[usize], show: bool) -> Result<()> {
    let mut rows = Vec::new();
    if show {
        println!(
            "seed\tstep\tinside\tcorrect\texit\todd_share\twithin_share\tlog_odd_power\tlog_total_power"
        );
    }
    for &seed in seeds {
        rows.extend(snapshots(root, seed, show)?);
    }
    if show {
        return Ok(());
    }
    println!("predictor\tseed\tcredit\tpairs");
    for (index, name) in CONTRASTS
        .into_iter()
        .chain(["accuracy", "step"])
        .enumerate()
    {
        for seed in seeds
            .iter()
            .copied()
            .map(Some)
            .chain((seeds.len() > 1).then_some(None))
        {
            let (credit, pairs) = compare(&rows, seed, index);
            let label = seed.map_or_else(|| "all".to_string(), |number| number.to_string());
            println!("{name}\t{label}\t{credit:.1}\t{pairs}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_the_first_half_crossing_between_checkpoints() {
        let mut history =
            String::from("update\tother\tother\tother\tordinary_correct\tordinary_count\n");
        for step in (250..=90000).step_by(250) {
            let mut row = vec!["0".to_string(); 19];
            row[0] = step.to_string();
            row[4] = if step == 40750 { "8192" } else { "8191" }.into();
            row[5] = "16384".into();
            history.push_str(&row.join("\t"));
            history.push('\n');
        }
        let (saved, first) = ordinary_history(&history).unwrap();
        assert_eq!(saved, [8191; 9]);
        assert_eq!(first, Some(40750));
        assert!(ordinary_history(&history.replace("90000\t", "90250\t")).is_err());
    }

    #[test]
    fn contrasts_use_power_before_normalization() {
        let headings = ["paired_power", "invariant_power", "odd_power"];
        let measured = contrasts(&headings, &["3", "5", "2"]).unwrap();
        assert_eq!(measured, [0.2, 0.5, 2.0_f64.ln(), 10.0_f64.ln()]);
        for invalid in ["-1", "0", "NaN"] {
            assert!(contrasts(&headings, &["3", "5", invalid]).is_err());
        }
    }

    #[test]
    fn compare_all_pairs_with_half_credit_for_ties() {
        let snapshot = |seed, exit, value| Snapshot {
            seed,
            exit,
            values: [value; 6],
        };
        let rows = [
            snapshot(200, true, 0.4),
            snapshot(201, true, 0.2),
            snapshot(201, false, 0.2),
            snapshot(201, false, 0.3),
        ];
        assert_eq!(compare(&rows, None, 0), (2.5, 4));
        assert_eq!(compare(&rows, Some(200), 0), (0.0, 0));
        assert_eq!(compare(&rows, Some(201), 0), (0.5, 2));
    }
}
