//! What the logs of `recipe` and of `why solution-price train` say of the prices: `rest` and `wait`.

use crate::EVERY;
use crate::data::Random;

/// The updates of a window of loss beside the switch, and how long after the hidden pairs came right the clock's begins.
const WINDOW: usize = 5000;
const SETTLED: usize = 20_000;
/// A report with a training loss below this is a quiet one: the gradient is next to nothing and so are AdamW's steps.
const QUIET: f64 = 0.001;
const SHUFFLES: usize = 20_000;

/// A report line of a log: the accuracies are on the triples trained on and on the hidden pairs.
#[derive(Clone, Copy)]
struct Report {
    update: usize,
    loss: f64,
    seen: f64,
    pairs: f64,
}

fn parsed(line: &str) -> Option<Report> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let after = |name: &str, more: usize| -> Option<f64> {
        words.get(words.iter().position(|word| *word == name)? + more)?.parse().ok()
    };
    let update = words.first()?.parse().ok()?;
    Some(Report { update, loss: after("train", 1)?, seen: after("seen", 3)?, pairs: after("pairs", 3)? })
}

fn reports(log: &str, from: usize, to: usize) -> Vec<Report> {
    log.lines().filter_map(parsed).filter(|line| line.update > from && line.update <= to).collect()
}

/// The first update with more than `least` of the hidden pairs right.
fn first(all: &[Report], least: f64) -> Option<usize> {
    all.iter().find(|line| line.pairs > least).map(|line| line.update)
}

fn losses(all: &[Report], stands: impl Fn(&Report) -> bool) -> Vec<f64> {
    all.iter().filter(|line| stands(line)).map(|line| line.loss).collect()
}

/// The mean loss of the reports, its standard error as if they were independent, their number, and the same mean without the quiet ones.
fn priced(name: &str, losses: &[f64]) -> String {
    if losses.is_empty() {
        return format!("{name} -");
    }
    let (middle, error) = super::mean(losses);
    let loud: Vec<f64> = losses.iter().copied().filter(|&loss| loss >= QUIET).collect();
    let quiet = losses.len() - loud.len();
    let without =
        if quiet > 0 { format!(", {:.5} without {quiet} quiet", super::mean(&loud).0) } else { String::new() };
    format!("{name} {middle:.5} ± {error:.5} of {}{without}", losses.len())
}

/// The losses of the table's last [`WINDOW`] updates before the hidden pairs pass 10%, if the triples trained on are at least 90%
/// right in all of them, and of the clock's from [`SETTLED`] after they pass 99%.
fn beside_the_switch(all: &[Report]) -> (Vec<f64>, Vec<f64>) {
    let span = |from: usize| move |line: &Report| line.update > from && line.update <= from + WINDOW;
    let table = first(all, 0.1).filter(|&switch| switch > WINDOW + EVERY).map_or(Vec::new(), |switch| {
        let inside = span(switch - EVERY - WINDOW);
        if all.iter().any(|line| inside(line) && line.seen < 0.9) { Vec::new() } else { losses(all, inside) }
    });
    let clock = first(all, 0.99).map_or(Vec::new(), |right| losses(all, span(right + SETTLED)));
    (table, if clock.len() == WINDOW / EVERY { clock } else { Vec::new() })
}

/// The rest price of one log: of each stand its mean loss, the two losses beside the switch, the first reports with the hidden
/// pairs above 10%, 50% and 99%, how many reports after the last of these are under 95%, and the last report.
pub fn rested(log: &str, from: usize, to: usize) -> String {
    let all = reports(log, from, to);
    let table = priced("table", &losses(&all, |line| line.seen >= 0.95 && line.pairs < 0.1));
    let clock = priced("clock", &losses(&all, |line| line.pairs >= 0.95));
    let (before, after) = beside_the_switch(&all);
    let ratio = if before.is_empty() || after.is_empty() {
        "-".to_string()
    } else {
        format!("{:.1}", super::mean(&before).0 / super::mean(&after).0)
    };
    let at = |least: f64| first(&all, least).map_or("-".to_string(), |update| update.to_string());
    let since: Vec<&Report> =
        first(&all, 0.99).map_or(Vec::new(), |right| all.iter().filter(|line| line.update > right).collect());
    let fallen = since.iter().filter(|line| line.pairs < 0.95).count();
    let last = all
        .last()
        .map_or("-".to_string(), |line| format!("{} seen {:.3} pairs {:.3}", line.update, line.seen, line.pairs));
    format!(
        "{table}  {clock}  {}  {}  ratio {ratio}  pairs above 10% {} 50% {} 99% {}  under 95% after it {fallen} of {}  last {last}",
        priced("before", &before),
        priced("after", &after),
        at(0.1),
        at(0.5),
        at(0.99),
        since.len()
    )
}

/// A table's price early in its stage and how long it stayed from then on, up to the hidden pairs half right or the log's end.
#[derive(Clone, Copy)]
struct Stay {
    loss: f64,
    wait: usize,
    left: bool,
}

/// The stay of the table of a log, read over the updates `from` to `to`, counted from the first report with 90% of the triples trained on right and
/// under 10% of the hidden pairs, or with `fixed` from update 0. None if the table does not stand all through that window.
fn stay(all: &[Report], from: usize, to: usize, fixed: bool) -> Option<Stay> {
    let formed = if fixed { 0 } else { all.iter().find(|line| line.seen >= 0.9 && line.pairs < 0.1)?.update };
    let window: Vec<Report> =
        all.iter().copied().filter(|line| line.update > formed + from && line.update <= formed + to).collect();
    if window.len() != (to - from) / EVERY || window.iter().any(|line| line.pairs >= 0.1 || (fixed && line.seen < 0.9))
    {
        return None;
    }
    let left = first(all, 0.5);
    let end = left.or(all.last().map(|line| line.update))?;
    Some(Stay {
        loss: window.iter().map(|line| line.loss).sum::<f64>() / window.len() as f64,
        wait: end - formed - to,
        left: left.is_some(),
    })
}

/// Of the pairs of stays of which one is known to end first, how many there are and in how many the dearer table is that one.
fn dearer_first(stays: &[Stay]) -> (usize, usize) {
    let (mut known, mut dearer) = (0, 0);
    for one in stays.iter().filter(|one| one.left) {
        for other in stays {
            if one.wait < other.wait && one.loss != other.loss {
                known += 1;
                dearer += usize::from(one.loss > other.loss);
            }
        }
    }
    (known, dearer)
}

/// Whether the dearer table leaves first: the stays of all logs, the share of the known pairs in which it does, and how
/// often losses dealt to the stays at random are as far from a half.
pub fn waited(logs: &[(String, String)], from: usize, to: usize, fixed: bool) -> String {
    let mut lines = Vec::new();
    let mut stays = Vec::new();
    for (name, log) in logs {
        match stay(&reports(log, 0, usize::MAX), from, to, fixed) {
            Some(one) => {
                let end = if one.left { "left after" } else { "stood at least" };
                lines.push(format!("{name}  loss {:.5}  {end} {}", one.loss, one.wait));
                stays.push(one);
            }
            None => lines.push(format!("{name}  no table in the window")),
        }
    }
    let (known, dearer) = dearer_first(&stays);
    let share = |dearer: usize| dearer as f64 / known.max(1) as f64;
    let mut random = Random(0x73746179);
    let mut dealt: Vec<f64> = stays.iter().map(|one| one.loss).collect();
    let mut far = 0;
    for _ in 0..SHUFFLES {
        random.shuffle(&mut dealt);
        let others: Vec<Stay> = stays.iter().zip(&dealt).map(|(one, &loss)| Stay { loss, ..*one }).collect();
        far += usize::from((share(dearer_first(&others).1) - 0.5).abs() >= (share(dearer) - 0.5).abs());
    }
    lines.push(format!(
        "{} tables, {} left: the dearer leaves first in {dearer} of {known} pairs, {:.3}; as far from a half by chance {:.4}",
        stays.len(),
        stays.iter().filter(|one| one.left).count(),
        share(dearer),
        far as f64 / SHUFFLES as f64
    ));
    lines.join("\n")
}

/// How the share of the hidden pairs right moves over a report, by whether that report is quiet: the reports of either kind that follow one
/// with the share between 10% and 95%, and the mean change of its logarithm.
pub fn quiet_and_loud(log: &str) -> [(usize, f64); 2] {
    let all = reports(log, 0, usize::MAX);
    let mut out = [(0, 0.0); 2];
    for two in all.windows(2).filter(|two| two[0].pairs >= 0.1 && two[0].pairs <= 0.95) {
        let kind = &mut out[usize::from(two[1].loss >= QUIET)];
        kind.0 += 1;
        kind.1 += (two[1].pairs.max(1e-3) / two[0].pairs).ln();
    }
    out.map(|(count, sum)| (count, sum / count.max(1) as f64))
}

/// Of a log of `train`: over the reports `from` to `to` updates after its start the mean training loss, the share of the hidden pairs right, and with `added`
/// the loss of whole pairs and of their averaged scores; and after how many updates the hidden pairs are first under 80%, 50% and 20%, on
/// a line between two reports.
pub fn spanned(log: &str, from: usize, to: usize) -> Option<String> {
    let start: usize =
        log.lines().next()?.split_whitespace().skip_while(|word| *word != "update").nth(1)?.parse().ok()?;
    let all = reports(log, start, usize::MAX);
    let inside = |update: usize| update > start + from && update <= start + to;
    let span: Vec<Report> = all.iter().copied().filter(|line| inside(line.update)).collect();
    let named = |name: &str| -> Vec<f64> {
        let one = |line: &str| {
            let words: Vec<&str> = line.split_whitespace().collect();
            let update = words.first()?.parse().ok()?;
            let value = words.get(words.iter().position(|word| *word == name)? + 1)?.parse().ok()?;
            inside(update).then_some(value)
        };
        log.lines().filter_map(one).collect()
    };
    let (whole, added) = (named("whole"), named("added"));
    let shared = if whole.is_empty() {
        String::new()
    } else {
        let ((whole, whole_error), (added, added_error)) = (super::mean(&whole), super::mean(&added));
        format!(
            "  whole {whole:.5} ± {whole_error:.5}  added {added:.5} ± {added_error:.5}  share {:.3}",
            added / whole
        )
    };
    let under = |most: f64| {
        let at = all.iter().position(|line| line.pairs < most)?;
        let (before, now) = (if at == 0 { (start, 1.0) } else { (all[at - 1].update, all[at - 1].pairs) }, all[at]);
        Some(
            before.0 as f64 - start as f64
                + (now.update - before.0) as f64 * (before.1 - most) / (before.1 - now.pairs),
        )
    };
    let after = |most: f64| under(most).map_or("-".to_string(), |updates| format!("{updates:.0}"));
    let pairs = span.iter().map(|line| line.pairs).sum::<f64>() / span.len().max(1) as f64;
    Some(format!(
        "{}  pairs {pairs:.4}{shared}  under 80% after {} 50% {} 20% {}",
        priced("train", &span.iter().map(|line| line.loss).collect::<Vec<_>>()),
        after(0.8),
        after(0.5),
        after(0.2)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(update: usize, loss: f64, seen: f64, pairs: f64) -> String {
        format!(
            "{update:6}  train {loss:.5}  seen 0.1 acc {seen:.4}  held-out 0.1 acc 0.9  pairs 1.0 acc {pairs:.4}  1.0 s\n"
        )
    }

    #[test]
    fn a_log_is_read_by_its_stands() {
        let log = [
            "# a head\n".to_string(),
            line(250, 9.0, 0.99, 0.0),
            line(500, 0.2, 0.96, 0.01),
            line(750, 0.4, 0.97, 0.05),
            line(1000, 0.3, 0.9, 0.05),
            line(1250, 0.1, 0.99, 0.6),
            line(1500, 0.02, 1.0, 1.0),
            line(1750, 0.0, 1.0, 0.9),
            line(2000, 0.0, 1.0, 1.0),
        ]
        .concat();
        let out = rested(&log, 250, 2000);
        assert!(
            out.starts_with("table 0.30000 ± 0.10000 of 2  clock 0.01000 ± 0.01000 of 2, 0.02000 without 1 quiet"),
            "{out}"
        );
        assert!(out.contains("10% 1250 50% 1250 99% 1500  under 95% after it 1 of 2"), "{out}");
    }

    /// A table at 0.4 that falls to 0.2 before the switch at 20,000, and a clock at 0.05 that falls to 0.01 later on.
    #[test]
    fn the_losses_beside_the_switch_are_the_last_and_the_settled() {
        let loss = |update: usize| match update {
            0..14_751 => 0.4,
            14_751..20_000 => 0.2,
            20_000..40_001 => 0.05,
            _ => 0.01,
        };
        let log: String = (1..200)
            .map(|at| at * EVERY)
            .map(|update| line(update, loss(update), 0.97, if update < 20_000 { 0.0 } else { 1.0 }))
            .collect();
        let out = rested(&log, 0, usize::MAX);
        assert!(out.contains("before 0.20000 ± 0.00000 of 20  after 0.01000 ± 0.00000 of 20  ratio 20.0"), "{out}");
    }

    /// Tables that leave the sooner the dearer they are, one that never leaves, and the same with the losses turned round.
    #[test]
    fn the_dearer_table_is_seen_to_leave_first() {
        let log = |loss: f64, switch: usize| -> String {
            (1..=400)
                .map(|at| at * EVERY)
                .map(|update| line(update, loss, 0.97, if update < switch { 0.0 } else { 1.0 }))
                .collect()
        };
        let named = |losses: [f64; 6]| -> Vec<(String, String)> {
            let switches = [30_000, 40_000, 50_000, 60_000, 70_000, 900_000];
            losses.iter().zip(switches).map(|(&loss, switch)| (switch.to_string(), log(loss, switch))).collect()
        };
        let out = waited(&named([0.6, 0.5, 0.4, 0.3, 0.2, 0.1]), 5000, 15_000, false);
        assert!(out.contains("30000  loss 0.60000  left after 14750") && out.contains("stood at least 84750"), "{out}");
        assert!(out.contains("6 tables, 5 left: the dearer leaves first in 15 of 15 pairs, 1.000"), "{out}");
        let turned = waited(&named([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), 5000, 15_000, true);
        assert!(turned.contains("first in 0 of 15 pairs, 0.000"), "{turned}");
        // Two orders of 720 are as far from a half.
        let chance: f64 = turned.split_whitespace().last().unwrap().parse().unwrap();
        assert!((chance - 2.0 / 720.0).abs() < 0.002, "{chance}");
    }

    #[test]
    fn the_quiet_reports_are_told_from_the_loud() {
        let log =
            [line(250, 0.1, 1.0, 0.8), line(500, 0.1, 1.0, 0.4), line(750, 0.0, 1.0, 0.4), line(1000, 0.1, 1.0, 0.1)]
                .concat();
        let [quiet, loud] = quiet_and_loud(&log);
        assert_eq!((quiet.0, loud.0), (1, 2));
        assert!(quiet.1.abs() < 1e-9 && (loud.1 + 1.5 * 2.0f64.ln()).abs() < 1e-9);
    }

    /// A run from update 1,000 that loses the hidden pairs at 10 points a report, with the losses of whole pairs.
    #[test]
    fn a_span_is_counted_from_the_start() {
        let head =
            "# training from update 1000 of somewhere, 6 values of c\nbefore  seen 0.0 acc 1.0  pairs 0.0 acc 1.0\n";
        let report = |at: usize| {
            let text = line(1000 + 100 * at, 0.01 * at as f64, 1.0, 1.0 - 0.1 * at as f64);
            format!("{}  whole 0.4 added 0.{at} moved 0.1\n", text.trim_end())
        };
        let log = head.to_string() + &(1..=9).map(report).collect::<String>();
        let out = spanned(&log, 200, 400).unwrap();
        assert!(
            out.starts_with("train 0.03500 ± 0.00500 of 2  pairs 0.6500  whole 0.40000 ± 0.00000  added 0.35000"),
            "{out}"
        );
        assert!(out.ends_with("share 0.875  under 80% after 200 50% 500 20% 800"), "{out}");
    }
}
