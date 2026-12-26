//! The second round of `waves/causes.md`: the overlaps with errors over the starts, what the 5% line adds to
//! them, when the outcome is fixed, and whether the first push of a half foretells it.

use super::{BOUND, Causes, FREQUENCIES, HALVES, ORDERS, Outcome, PERMUTATIONS, STARTS, SWITCHES};
use super::{correlation, host::Host, mean, outcomes};
use crate::Result;
use crate::data::{self, P, Random, Row, Split};
use crate::engine::State;
use crate::explain::Wave;
use crate::model::Shape;
use crate::{neurons, waves};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

type Runs = BTreeMap<Causes, Outcome>;
/// The runs of a design at one time (0 to 3).
type Designs = BTreeMap<(String, usize), Runs>;

const MEASURES: [&str; 3] = ["winners", "strengths", "drives"];

fn values(outcome: &Outcome, measure: usize) -> &[f64] {
    [&outcome.wins, &outcome.shares, &outcome.drives][measure]
}

/// The mean over the starts and its standard error.
fn with_error(values: &[f64]) -> (f64, f64) {
    let (middle, count) = (mean(values), values.len() as f64);
    let squares: f64 = values.iter().map(|value| (value - middle).powi(2)).sum();
    (middle, (squares / (count - 1.0) / count).sqrt())
}

fn quantile(values: &mut [f64], part: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * part).round() as usize]
}

/// The correlation of two runs over the first `count` frequencies: 48, or 47 without the real character.
fn over(first: &Outcome, second: &Outcome, measure: usize, count: usize) -> f64 {
    correlation(&values(first, measure)[..count], &values(second, measure)[..count])
}

/// For each start the mean correlation of its pairs of runs on other cells and on the same cells, and with the
/// runs of the other starts.
fn by_start(runs: &Runs, measure: usize, count: usize) -> Vec<[f64; 3]> {
    let starts: BTreeSet<u32> = runs.keys().map(|causes| causes[0]).collect();
    let one = |start: u32| {
        let mut kinds = [const { Vec::new() }; 3];
        for (causes, run) in runs.iter().filter(|(causes, _)| causes[0] == start) {
            for (others, other) in runs.iter().filter(|(others, _)| *others != causes) {
                let kind = if others[0] != start { 2 } else { usize::from(others[3] == causes[3]) };
                kinds[kind].push(over(run, other, measure, count));
            }
        }
        kinds.map(|kind| mean(&kind))
    };
    starts.into_iter().map(one).collect()
}

/// The ratio of the sums of two lists of one value for each start, with the 2.5% and 97.5% points when starts are drawn again.
fn ratio(first: &[f64], second: &[f64]) -> [f64; 3] {
    let of = |places: &[usize]| {
        places.iter().map(|&place| first[place]).sum::<f64>() / places.iter().map(|&place| second[place]).sum::<f64>()
    };
    let mut random = Random(0x6361757365730004);
    let mut drawn: Vec<f64> = (0..PERMUTATIONS)
        .map(|_| {
            let places: Vec<usize> = first.iter().map(|_| (random.unit() * first.len() as f64) as usize).collect();
            of(&places)
        })
        .collect();
    let all: Vec<usize> = (0..first.len()).collect();
    [of(&all), quantile(&mut drawn, 0.025), quantile(&mut drawn, 0.975)]
}

/// Overlaps with errors over the starts, by the share of the table that is trained on.
fn errors(designs: &Designs) {
    println!(
        "design,measure,frequencies,starts,start alone,error,start and cells,error,nothing,error,cells' part,error"
    );
    let mut parts: BTreeMap<(String, usize), Vec<f64>> = BTreeMap::new();
    let mut plain: Vec<[f64; 3]> = Vec::new();
    for ((label, _), runs) in
        designs.iter().filter(|((label, time), _)| *time == 3 && (label == "plain" || label.starts_with("cells-")))
    {
        for (measure, count) in [(0, 48), (0, 47), (1, 48), (1, 47), (2, 48)] {
            let starts = by_start(runs, measure, count);
            if (measure, count) == (0, 48) && ["plain", "cells-50"].contains(&label.as_str()) {
                plain.extend(&starts);
            }
            let column = |kind: usize| -> Vec<f64> { starts.iter().map(|kinds| kinds[kind]).collect() };
            let cells: Vec<f64> = starts.iter().map(|kinds| kinds[1] - kinds[0]).collect();
            let [(alone, alone_error), (both, both_error), (nothing, nothing_error), (part, part_error)] =
                [column(0), column(1), column(2), cells.clone()].map(|list| with_error(&list));
            println!(
                "{label},{},{count},{},{alone:.3},{alone_error:.3},{both:.3},{both_error:.3},{nothing:.3},{nothing_error:.3},{part:.3},{part_error:.3}",
                MEASURES[measure],
                starts.len()
            );
            if count == 48 {
                parts.insert((label.clone(), measure), cells);
            }
        }
    }
    let of = |kind: usize| with_error(&plain.iter().map(|kinds| kinds[kind]).collect::<Vec<f64>>());
    println!(
        "winners on a half, {} starts: start alone {:.3?}, start and half {:.3?}, nothing {:.3?}",
        plain.len(),
        of(0),
        of(1),
        of(2)
    );
    for measure in 0..3 {
        let get = |label: &str| parts.get(&(label.to_string(), measure));
        for label in ["cells-35", "cells-75"] {
            if let (Some(first), Some(second)) = (get(label), get("cells-50")) {
                println!("the cells' part, {}, {label} over cells-50: {:.2?}", MEASURES[measure], ratio(first, second));
            }
        }
    }
}

/// How often each frequency wins, and what the winners are that two runs of one start do not share.
fn edges(runs: &Runs) {
    let mut wins: Vec<(usize, usize)> =
        (0..FREQUENCIES).map(|place| (runs.values().filter(|run| run.wins[place] > 0.0).count(), place + 1)).collect();
    wins.sort_by(|first, second| second.cmp(first));
    println!("wins in {} runs, the five most frequent (wins, frequency): {:?}", runs.len(), &wins[..5]);
    for same in [true, false] {
        let (mut both, mut lost, mut strongest, mut pairs) = (Vec::new(), Vec::new(), 0, 0);
        for (causes, run) in runs {
            for (others, other) in runs {
                if causes == others || causes[0] != others[0] || (causes[3] == others[3]) != same {
                    continue;
                }
                let winners: Vec<usize> = (0..FREQUENCIES).filter(|&place| run.wins[place] > 0.0).collect();
                for &place in &winners {
                    if other.wins[place] > 0.0 { &mut both } else { &mut lost }.push(run.shares[place]);
                }
                let best = winners.iter().max_by(|&&first, &&second| run.shares[first].total_cmp(&run.shares[second]));
                strongest += usize::from(best.is_some_and(|&place| other.wins[place] > 0.0));
                pairs += 1;
            }
        }
        println!(
            "one start, same half {same}: row share of the {} winners in both {:.3} (median), of the {} in one alone {:.3}; the strongest of one wins in the other in {strongest} of {pairs}",
            both.len(),
            quantile(&mut both, 0.5),
            lost.len(),
            quantile(&mut lost, 0.5)
        );
    }
}

/// `first - second`, by frequency.
fn difference(first: &[f64], second: &[f64]) -> Vec<f64> {
    first.iter().zip(second).map(|(first, second)| first - second).collect()
}

/// What the state after 450, 900 and 1500 updates says of the winners at the end.
fn timing(designs: &Designs) {
    let at = |time: usize| &designs[&("plain".to_string(), time)];
    let end = at(3);
    println!(
        "time,own winners with those at the end,error,other half's winners with those at the end,error,drives' difference with the winners',error,strengths' difference,error"
    );
    for time in 0..3 {
        let mut columns = [const { Vec::new() }; 4];
        for start in STARTS {
            let mut kinds = [const { Vec::new() }; 4];
            for (causes, run) in at(time).iter().filter(|(causes, _)| causes[0] == start) {
                kinds[0].push(correlation(&run.wins, &end[causes].wins));
                for (others, other) in
                    at(time).iter().filter(|(others, _)| others[0] == start && others[3] != causes[3])
                {
                    kinds[1].push(correlation(&run.wins, &end[others].wins));
                    let late = difference(&end[causes].wins, &end[others].wins);
                    kinds[2].push(correlation(&difference(&run.drives, &other.drives), &late));
                    kinds[3].push(correlation(&difference(&run.shares, &other.shares), &late));
                }
            }
            columns.iter_mut().zip(kinds).for_each(|(column, kind)| column.push(mean(&kind)));
        }
        let [own, others, drives, shares] = columns.map(|column| with_error(&column));
        println!(
            "{time},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
            own.0, own.1, others.0, others.1, drives.0, drives.1, shares.0, shares.1
        );
    }
}

/// Of the frequencies that win in just one of two runs, how many of the first's own and of the second's win in `run`.
fn followed(run: &Outcome, first: &Outcome, second: &Outcome) -> [[usize; 2]; 2] {
    let own = |one: &Outcome, other: &Outcome| {
        let places = (0..FREQUENCIES).filter(|&place| one.wins[place] > other.wins[place]);
        places.fold([0, 0], |[kept, all], place| [kept + usize::from(run.wins[place] > 0.0), all + 1])
    };
    [own(first, second), own(second, first)]
}

/// The runs whose half was changed on the way, against the plain runs of the two halves; first the scale: the plain run
/// of the second half (changed after 0 updates) and the two halves' runs in the other order.
fn switched(designs: &Designs) {
    let plain = &designs[&("plain".to_string(), 3)];
    let (one, two) = (*HALVES.start(), *HALVES.start() + 1);
    let of = |half: u32, order: u32| -> Vec<&Outcome> {
        STARTS.map(|start| &plain[&[start, start, start, half, order]]).collect()
    };
    let (first, second) = (of(one, ORDERS[0]), of(two, ORDERS[0]));
    let mut rows = vec![
        ("switch-0".to_string(), second.clone()),
        ("second half, other order".into(), of(two, ORDERS[1])),
        ("first half, other order".into(), of(one, ORDERS[1])),
    ];
    let changed = SWITCHES.map(|update| format!("switch-{update}"));
    for label in changed.into_iter().chain(["whole-half", "whole-table"].map(String::from)) {
        if let Some(runs) = designs.get(&(label.clone(), 3)) {
            rows.push((label, runs.values().collect()));
        }
    }
    println!(
        "runs,measure,with the first half,error,with the second half,error,first less second,error,starts above 0,won of the first's own,won of the second's own,won of the first's all"
    );
    for (name, runs) in rows {
        for measure in [0, 1] {
            let with = |side: &[&Outcome]| -> Vec<f64> {
                runs.iter().zip(side).map(|(run, plain)| over(run, plain, measure, FREQUENCIES)).collect()
            };
            let (left, right) = (with(&first), with(&second));
            let gaps = difference(&left, &right);
            let above = gaps.iter().filter(|&&gap| gap > 0.0).count();
            let mut kept = [[0; 2]; 2];
            for ((run, first), second) in runs.iter().zip(&first).zip(&second) {
                for (sum, new) in kept.iter_mut().zip(followed(run, first, second)) {
                    *sum = [sum[0] + new[0], sum[1] + new[1]];
                }
            }
            let won: f64 = runs.iter().zip(&first).map(|(run, first)| super::common(run, first)).sum();
            let all = format!("{won} of {}", first.iter().flat_map(|run| &run.wins).sum::<f64>());
            let [first, second, gap] = [&left, &right, &gaps].map(|side| with_error(side));
            println!(
                "{name},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{above} of {},{} of {},{} of {},{all}",
                MEASURES[measure],
                first.0,
                first.1,
                second.0,
                second.1,
                gap.0,
                gap.1,
                runs.len(),
                kept[0][0],
                kept[0][1],
                kept[1][0],
                kept[1][1]
            );
        }
    }
}

/// The parts and the recipes with errors over the starts, beside the control that has only its batches in another order.
fn recipes(designs: &Designs) {
    let plain = &designs[&("plain".to_string(), 3)];
    let base = |start: u32, order: u32| &plain[&[start, start, start, *HALVES.start(), order]];
    let control = |measure: usize| -> Vec<f64> {
        STARTS.map(|start| over(base(start, ORDERS[0]), base(start, ORDERS[1]), measure, FREQUENCIES)).collect()
    };
    println!(
        "label,kept from the plain run,measure,winners,with it,error,less another batch order,error,starts above 0"
    );
    for ((label, _), runs) in designs.iter().filter(|((_, time), runs)| *time == 3 && runs.len() == 8) {
        // The start of the named part and that of the two others; one start for all but the parts.
        let sides = match ["table", "up", "down"].iter().position(|part| part == label) {
            Some(place) => vec![("the part", place), ("the two others", (place + 1) % 3)],
            None => vec![("the start", 0)],
        };
        let winners = mean(&runs.values().map(|run| run.wins.iter().sum()).collect::<Vec<f64>>());
        for ((kept, place), measure) in sides.into_iter().flat_map(|side| [0, 1].map(|measure| (side, measure))) {
            let by_seed: BTreeMap<u32, f64> = runs
                .iter()
                .map(|(causes, run)| (causes[place], over(run, base(causes[place], ORDERS[0]), measure, FREQUENCIES)))
                .collect();
            let own: Vec<f64> = by_seed.into_values().collect();
            let gaps = difference(&own, &control(measure));
            let ((middle, error), (gap, gap_error)) = (with_error(&own), with_error(&gaps));
            println!(
                "{label},{kept},{},{winners:.2},{middle:.3},{error:.3},{gap:.3},{gap_error:.3},{} of 8",
                MEASURES[measure],
                gaps.iter().filter(|&&gap| gap > 0.0).count()
            );
        }
    }
    let Some((first, second)) =
        designs.get(&("whole-table".to_string(), 3)).zip(designs.get(&("whole-table-order".to_string(), 3)))
    else {
        return;
    };
    for measure in [0, 1] {
        let table: Vec<f64> =
            first.values().zip(second.values()).map(|(one, two)| over(one, two, measure, FREQUENCIES)).collect();
        let half: Vec<f64> = by_start(plain, measure, FREQUENCIES).iter().map(|kinds| kinds[1]).collect();
        let gaps = difference(&table, &half);
        println!(
            "two orders on the whole table, {}: {:.3?}, less two orders on one half {:.3?}, above 0 on {} of 8",
            MEASURES[measure],
            with_error(&table),
            with_error(&gaps),
            gaps.iter().filter(|&&gap| gap > 0.0).count()
        );
    }
}

/// How far two trainings of the same causes come apart: at each time the largest difference of a row share in a network
/// (the median and the largest over the networks), and the correlations of the winners and of the strengths.
fn apart(name: &str, first: &Designs, second: &Designs, labels: [&str; 2]) {
    for time in 0..4 {
        let of = |designs: &Designs, label: &str| designs.get(&(label.to_string(), time)).cloned();
        let (Some(left), Some(right)) = (of(first, labels[0]), of(second, labels[1])) else { continue };
        let pairs: Vec<(&Outcome, &Outcome)> =
            left.iter().filter_map(|(causes, run)| Some((run, right.get(causes)?))).collect();
        let mut largest: Vec<f64> = pairs
            .iter()
            .map(|(one, two)| difference(&one.shares, &two.shares).iter().fold(0.0, |most, gap| gap.abs().max(most)))
            .collect();
        let alike = |measure: usize| {
            let values: Vec<f64> = pairs.iter().map(|(one, two)| over(one, two, measure, FREQUENCIES)).collect();
            values.iter().copied().fold(f64::INFINITY, f64::min)
        };
        println!(
            "{name}, time {time}: {} networks, largest difference of a row share {:.1e} (median) {:.1e} (most), least overlap {:.3}, least agreement {:.4}",
            pairs.len(),
            quantile(&mut largest, 0.5),
            quantile(&mut largest, 1.0),
            alike(0),
            alike(1)
        );
    }
}

fn load(file: &str) -> Result<Designs> {
    outcomes(&std::fs::read_to_string(file)?)
}

/// `causes twins FIRST.csv SECOND.csv`: the same networks trained twice, as on the card and on the processor.
pub fn twins(first: &str, second: &str) -> Result<()> {
    let (first, second) = (load(first)?, load(second)?);
    let labels: BTreeSet<&String> = first.keys().map(|(label, _)| label).collect();
    labels.into_iter().for_each(|label| apart(label, &first, &second, [label, label]));
    Ok(())
}

/// The runs of `waves` on the networks of `runs/race/seeds`, whose three seeds are one, named as `causes read` names them.
fn renamed(text: &str) -> Option<String> {
    let mut lines = text.lines();
    let mut out = format!("{}\n", lines.next()?);
    for line in lines {
        let (run, rest) = line.split_once(',')?;
        let seed = run.split_once("-s")?.1.split('-').next()?;
        out += &format!("seeds/{seed}-{seed}-{seed}-{seed}-{seed},{rest}\n");
    }
    Some(out)
}

/// `causes seeds WAVES.csv`: in networks that share nothing, how even the frequencies are, and what the first weights'
/// simple numbers say of the winners.
pub fn seeds(file: &str) -> Result<()> {
    let designs = outcomes(&renamed(&std::fs::read_to_string(file)?).ok_or("a run names its seed as -sSEED-")?)?;
    let last = designs.keys().map(|(_, time)| *time).max().ok_or("no runs")?;
    let [start, end] = [0, last].map(|time| &designs[&("seeds".to_string(), time)]);
    let wins: Vec<usize> =
        (0..FREQUENCIES).map(|place| end.values().filter(|run| run.wins[place] > 0.0).count()).collect();
    println!("{} networks, wins by frequency {wins:?}", end.len());
    for count in [48, 47] {
        let expected = wins[..count].iter().sum::<usize>() as f64 / count as f64;
        let spread = expected * (1.0 - expected / end.len() as f64);
        let square: f64 = wins[..count].iter().map(|&wins| (wins as f64 - expected).powi(2) / spread).sum();
        // The unit is a network: its mean overlap with all others.
        let alike: Vec<f64> = by_start(end, 0, count).iter().map(|kinds| kinds[2]).collect();
        println!(
            "the first {count} frequencies: {expected:.1} wins each, chi square {square:.0} on {}, overlap of two networks {:.4}",
            count - 1,
            mean(&alike)
        );
    }
    for measure in [1, 2] {
        let found: Vec<f64> =
            start.iter().map(|(causes, run)| correlation(values(run, measure), &end[causes].wins)).collect();
        println!("{} of the first weights with the winners at the end: {:.3?}", MEASURES[measure], with_error(&found));
    }
    Ok(())
}

/// `causes origins FILE.csv...`: the tables of the second round.
pub fn origins(files: &[&str]) -> Result<()> {
    let mut designs = Designs::new();
    for file in files {
        designs.extend(load(file)?);
    }
    errors(&designs);
    let plain = &designs[&("plain".to_string(), 3)];
    edges(plain);
    timing(&designs);
    switched(&designs);
    recipes(&designs);
    apart("rate x 1.001", &designs, &designs, ["push", "plain"]);
    Ok(())
}

/// What cells of the table push on the units.
struct Push {
    /// By unit, the push on `w` along the powers of 5.
    outputs: Vec<Vec<f64>>,
    /// By frequency, what a step along the push adds to the drive: of `w` alone.
    drives: Vec<f64>,
    /// The same when every weight moves.
    whole: Vec<f64>,
}

const SHAPE: Shape = Shape { width: 128, depth: 1, hidden: 128, input_norm: false, bound: Some(BOUND) };

/// What a push on `w` adds to the drive of every frequency.
fn on_drive(signals: &[[Vec<f64>; 3]], outputs: &[Vec<f64>]) -> Vec<f64> {
    let drive = |frequency: usize| {
        let units = signals.iter().zip(outputs).map(|([numerator, divisor, _], output)| {
            let [one, two, three] = [numerator, divisor, output].map(|signal| Wave::of(signal, frequency));
            one.amplitude * two.amplitude * three.amplitude / 8.0 * (one.phase - two.phase - three.phase).cos()
        });
        units.sum()
    };
    (1..=FREQUENCIES).map(drive).collect()
}

/// The descent direction of the loss on `cells` at `params`.
fn real_push(params: &[f32], cells: &[Row]) -> Push {
    let gradient = Host::new(SHAPE, params.to_vec()).gradient(cells);
    // With the descent direction of `Down` in place of `Down`, the units' `w` is the push on `w`.
    let mut turned: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let signals = neurons::signals(&turned, SHAPE);
    turned[SHAPE.down(0)..]
        .iter_mut()
        .zip(&gradient[SHAPE.down(0)..])
        .for_each(|(weight, &slope)| *weight = -f64::from(slope));
    let outputs: Vec<Vec<f64>> = neurons::signals(&turned, SHAPE).into_iter().map(|[_, _, output]| output).collect();
    let norm = |values: &[f32]| values.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt();
    let step = 3e-3 * norm(params) / norm(&gradient);
    let moved = |sign: f64| -> Vec<f64> {
        let there: Vec<f32> = params
            .iter()
            .zip(&gradient)
            .map(|(&weight, &slope)| (f64::from(weight) - sign * step * f64::from(slope)) as f32)
            .collect();
        waves::strengths(&there, SHAPE).iter().map(|strength| strength.drive).collect()
    };
    let whole = moved(1.0).iter().zip(moved(-1.0)).map(|(plus, minus)| (plus - minus) / (2.0 * step)).collect();
    Push { drives: on_drive(&signals, &outputs), outputs, whole }
}

/// The part of the push that the product `u v` of the activation gives: `u v / 2` on the row of the answer.
fn product_push(params: &[f32], cells: &[Row]) -> Push {
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let signals = neurons::signals(&weights, SHAPE);
    let (_, log) = crate::spectrum::discrete_log();
    let places: Vec<[usize; 3]> =
        cells.iter().filter(|cell| cell[0] != 0).map(|cell| cell.map(|number| log[number as usize])).collect();
    let output = |[numerator, divisor, _]: &[Vec<f64>; 3]| {
        let mut output = vec![0.0; P - 1];
        for &[a, b, answer] in &places {
            output[answer] += numerator[a] * divisor[b] / 2.0 / places.len() as f64;
        }
        output
    };
    let outputs: Vec<Vec<f64>> = signals.iter().map(output).collect();
    let drives = on_drive(&signals, &outputs);
    Push { outputs, whole: drives.clone(), drives }
}

/// How far a push on `w` is from that of the whole table, over the units, relative to the latter, by frequency.
fn distance(push: &Push, table: &Push) -> Vec<f64> {
    let one = |frequency: usize| {
        let (mut apart, mut size) = (0.0, 0.0);
        for (own, whole) in push.outputs.iter().zip(&table.outputs) {
            let gap = Wave::of(&difference(own, whole), frequency).amplitude;
            apart += gap * gap;
            size += Wave::of(whole, frequency).amplitude.powi(2);
        }
        (apart / size).sqrt()
    };
    (1..=FREQUENCIES).map(one).collect()
}

/// `causes push FILE.csv [CHECKPOINTS EPOCHS]`: the pushes of the four halves at the first weights of the design's starts, and whether their
/// differences foretell those of the winners in FILE; with a folder of `runs/race/seeds/ckpt`, how far apart the
/// pushes are at the epochs of the comma list.
pub fn push(file: &str, later: Option<(&str, &str)>) -> Result<()> {
    let designs = outcomes(&std::fs::read_to_string(file)?)?;
    let halves: Vec<Split> = HALVES.map(Split::new).collect();
    let table: Vec<Row> = halves[0].train.iter().chain(&halves[0].heldout).copied().collect();
    println!(
        "weights,push,distance of a half from the table (least median most),drives half with half: `w` alone (least median most),every weight"
    );
    let report = |name: &str, kind: &str, starts: &[(Push, Vec<Push>)]| {
        let mut distances: Vec<f64> =
            starts.iter().flat_map(|(whole, own)| own.iter().flat_map(|push| distance(push, whole))).collect();
        let [alone, whole] = [false, true].map(|whole| {
            let drives = |push: &Push| if whole { push.whole.clone() } else { push.drives.clone() };
            let mut alike: Vec<f64> =
                starts.iter().map(|(_, own)| correlation(&drives(&own[0]), &drives(&own[1]))).collect();
            [0.0, 0.5, 1.0].map(|part| quantile(&mut alike, part))
        });
        println!(
            "{name},{kind},{:.2?},{alone:.2?},{whole:.2?}",
            [0.0, 0.5, 1.0].map(|part| quantile(&mut distances, part))
        );
    };
    for (kind, of) in [("real", real_push as fn(&[f32], &[Row]) -> Push), ("product", product_push)] {
        let starts: Vec<(Push, Vec<Push>)> = STARTS
            .map(|start| {
                let params = data::initial(start, SHAPE.width, SHAPE.depth, SHAPE.hidden);
                (of(&params, &table), halves.iter().map(|half| of(&params, &half.train)).collect())
            })
            .collect();
        report("first", kind, &starts);
        for time in [0, 3] {
            let runs = &designs[&("plain".to_string(), time)];
            for measure in 0..3 {
                // The outcome of a start on a half, the mean of its two orders.
                let late = |start: usize, half: usize| -> Vec<f64> {
                    let of = |order: u32| {
                        let start = STARTS.start() + start as u32;
                        values(&runs[&[start, start, start, HALVES.start() + half as u32, order]], measure)
                    };
                    of(ORDERS[0]).iter().zip(of(ORDERS[1])).map(|(first, second)| (first + second) / 2.0).collect()
                };
                let (mut own, mut control) = (Vec::new(), Vec::new());
                for (start, (_, pushes)) in starts.iter().enumerate() {
                    let foretold = |other: usize| {
                        let mut found = Vec::new();
                        for first in 0..halves.len() {
                            for second in 0..first {
                                let early = difference(&pushes[first].whole, &pushes[second].whole);
                                found.push(correlation(&early, &difference(&late(other, first), &late(other, second))));
                            }
                        }
                        mean(&found)
                    };
                    own.push(foretold(start));
                    control.extend((0..starts.len()).filter(|&other| other != start).map(foretold));
                }
                println!(
                    "first {kind} push, time {time}, {}: the difference of two halves' pushes with that of their outcomes {:.3?}, with another start's outcomes {:.3}",
                    MEASURES[measure],
                    with_error(&own),
                    mean(&control)
                );
            }
        }
    }
    let Some((folder, epochs)) = later else { return Ok(()) };
    for epoch in epochs.split(',') {
        let mut starts = Vec::new();
        for start in STARTS {
            let run = format!("bounded-6-w128-d1-h128-s{start}-0.001_0.01_1e-8/e{:05}.bin", epoch.parse::<usize>()?);
            let params = State::load(&Path::new(folder).join(run))?.params;
            // Two halves on which the run was not trained.
            starts.push((
                real_push(&params, &table),
                halves[..2].iter().map(|half| real_push(&params, &half.train)).collect(),
            ));
        }
        report(&format!("epoch {epoch}"), "real", &starts);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(winners: &[usize]) -> Outcome {
        let mut wins = vec![0.0; FREQUENCIES];
        winners.iter().for_each(|&frequency| wins[frequency - 1] = 1.0);
        Outcome { shares: wins.clone(), drives: wins.clone(), sizes: wins.clone(), wins }
    }

    /// Two starts, two halves, two orders: the winners are set by the start on one half and by start and half on the other measure.
    #[test]
    fn classes_are_taken_by_start() {
        let mut runs = Runs::new();
        for start in [1, 2] {
            for half in [3, 4] {
                for order in [5, 6] {
                    let first = (10 * start + half) as usize;
                    runs.insert([start, start, start, half, order], outcome(&[first, start as usize]));
                }
            }
        }
        for [other_cells, same_cells, nothing] in by_start(&runs, 0, 48) {
            // One of two winners is shared: (1/48 − 4/48²) / (2/48 − 4/48²).
            assert!((other_cells - 44.0 / 92.0).abs() < 1e-12);
            assert!((same_cells - 1.0).abs() < 1e-12 && nothing < 0.0);
        }
        let (middle, error) = with_error(&[1.0, 2.0, 3.0]);
        assert!((middle - 2.0).abs() < 1e-12 && (error - (1.0f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!(ratio(&[2.0, 4.0], &[1.0, 2.0]), [2.0, 2.0, 2.0]);
    }

    /// A run that wins with one of the first run's two own waves and with the second's only own one.
    #[test]
    fn a_changed_run_follows_the_waves_of_one_side() {
        let [first, second, run] = [vec![1, 2, 3], vec![3, 4], vec![2, 3, 4, 9]].map(|winners| outcome(&winners));
        assert_eq!(followed(&run, &first, &second), [[1, 2], [1, 1]]);
    }

    #[test]
    fn the_shared_networks_are_named_by_their_seed() -> Result<()> {
        let row = "bounded-6-w128-d1-h128-s1041-0.001_0.01_1e-8,300,2,0.5,0,0,0,0,0,1";
        let text = renamed(&format!("{}\n{row}\n", waves::HEADER)).ok_or("the run has a seed")?;
        assert_eq!(outcomes(&text)?[&("seeds".to_string(), 0)][&[1041; 5]].wins[1], 1.0);
        Ok(())
    }

    /// On the whole table the product pushes a wave of `w` only by the same waves of `u` and `v`, a half leaks the others in
    /// by about as much; and the step along `w` agrees with the drive's own formula.
    #[test]
    fn a_half_leaks_as_much_as_a_wave_pushes_itself() {
        let params = data::initial(1001, SHAPE.width, SHAPE.depth, SHAPE.hidden);
        let split = Split::new(301);
        let table: Vec<Row> = split.train.iter().chain(&split.heldout).copied().collect();
        let (whole, half) = (product_push(&params, &table), product_push(&params, &split.train));
        let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
        let signals = neurons::signals(&weights, SHAPE);
        for frequency in [1, 7, 30] {
            let [one, two] = [0, 1].map(|role| Wave::of(&signals[3][role], frequency));
            let pushed = Wave::of(&whole.outputs[3], frequency);
            // `cos cos` halves, and so do `u v / 2` and the 96 answers in the mean over cells.
            assert!((pushed.amplitude - one.amplitude * two.amplitude / 4.0 / 96.0).abs() < 1e-9);
        }
        let middle = quantile(&mut distance(&half, &whole), 0.5);
        assert!((0.8..1.25).contains(&middle), "{middle}");
    }

    /// The push of the real gradient on `w` alone is part of the push of all weights, and both raise what they push.
    #[test]
    fn the_real_push_is_the_descent_direction() {
        let params = data::initial(1002, SHAPE.width, SHAPE.depth, SHAPE.hidden);
        let split = Split::new(301);
        let push = real_push(&params, &split.train[..512]);
        assert_eq!((push.outputs.len(), push.outputs[0].len(), push.whole.len()), (128, 96, FREQUENCIES));
        // `Down` alone: move it by hand along the push and read the drive.
        let gradient = Host::new(SHAPE, params.clone()).gradient(&split.train[..512]);
        let norm = |values: &[f32]| values.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt();
        let step = 1e-2 * norm(&params) / norm(&gradient);
        let moved = |sign: f32| {
            let mut there = params.clone();
            there[SHAPE.down(0)..]
                .iter_mut()
                .zip(&gradient[SHAPE.down(0)..])
                .for_each(|(weight, slope)| *weight -= sign * step as f32 * slope);
            waves::strengths(&there, SHAPE)
        };
        for ((plus, minus), expected) in moved(1.0).iter().zip(moved(-1.0)).zip(&push.drives) {
            let actual = (plus.drive - minus.drive) / (2.0 * step);
            assert!((actual - expected).abs() < 1e-2 * expected.abs().max(1e-2), "{actual} {expected}");
        }
    }
}
