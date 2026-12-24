//! The tables of `waves/timeline.md`. The unit is a network: each statistic is first taken inside one, and
//! then its median and its range from the 5th to the 95th percentile over the networks are printed.

use super::{FREQUENCIES, Race, Reading, Tone};
use crate::data::{HALF, P, Random};

/// Updates in an epoch.
const EPOCH: f64 = 10.0;

pub(super) fn quantile(values: &[f64], part: f64) -> f64 {
    let mut values: Vec<f64> = values.iter().copied().filter(|value| !value.is_nan()).collect();
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    let place = part * (values.len() - 1) as f64;
    let (low, high) = (values[place.floor() as usize], values[place.ceil() as usize]);
    if low == high { low } else { low + (high - low) * place.fract() }
}

pub(super) fn median(values: &[f64]) -> f64 {
    quantile(values, 0.5)
}

pub(super) fn figure(value: f64) -> String {
    match value.abs() {
        size if size == 0.0 || size >= 100.0 => format!("{value:.0}"),
        size if size >= 10.0 => format!("{value:.1}"),
        size if size >= 0.1 => format!("{value:.2}"),
        size if size >= 0.001 => format!("{value:.4}"),
        _ => format!("{value:.1e}"),
    }
}

/// `median [5th, 95th percentile]`.
pub(super) fn spread(values: &[f64]) -> String {
    format!("{} [{}, {}]", figure(median(values)), figure(quantile(values, 0.05)), figure(quantile(values, 0.95)))
}

pub(super) fn share_of(values: &[f64], holds: impl Fn(f64) -> bool) -> f64 {
    values.iter().filter(|&&value| holds(value)).count() as f64 / values.len().max(1) as f64
}

/// The chance that a winner's value is larger than a loser's: 0.5 when the names say nothing.
pub(super) fn separation(values: &[f64], winners: &[bool]) -> f64 {
    let of = |wanted: bool| {
        values.iter().zip(winners).filter(move |(_, winner)| **winner == wanted).map(|(&value, _)| value)
    };
    let (mut above, mut pairs) = (0.0, 0.0);
    for winner in of(true) {
        for loser in of(false) {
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

/// The medians of a value over the winners and over the losers of a reading.
fn halves(reading: &Reading, winners: &[bool], value: impl Fn(&Tone) -> f64) -> [f64; 2] {
    [true, false].map(|wanted| {
        let kept: Vec<f64> = reading
            .tones
            .iter()
            .zip(winners)
            .filter(|(_, winner)| **winner == wanted)
            .map(|(tone, _)| value(tone))
            .collect();
        median(&kept)
    })
}

pub(super) fn alignment(tone: &Tone) -> f64 {
    tone.drive / tone.size
}

/// The first time, in epochs, at which `reached` holds of the straight line between two readings, from which
/// on it holds at every reading when `stays`.
pub(super) fn crossing(times: &[f64], values: &[f64], level: f64, stays: bool) -> f64 {
    let mut found = f64::NAN;
    for place in 0..values.len() {
        if values[place] >= level {
            if found.is_nan() {
                found = if place == 0 {
                    times[0]
                } else {
                    let part = (level - values[place - 1]) / (values[place] - values[place - 1]);
                    times[place - 1] + part * (times[place] - times[place - 1])
                };
                if !stays {
                    return found;
                }
            }
        } else {
            found = f64::NAN;
        }
    }
    found
}

pub(super) fn times(race: &Race) -> Vec<f64> {
    race.readings.iter().map(|reading| reading.update as f64 / EPOCH).collect()
}

pub(super) fn history(race: &Race, place: usize, value: impl Fn(&Tone) -> f64) -> Vec<f64> {
    race.readings.iter().map(|reading| value(&reading.tones[place])).collect()
}

pub(super) fn places(race: &Race, wanted: bool) -> Vec<usize> {
    (0..FREQUENCIES).filter(|&place| race.winners[place] == wanted).collect()
}

/// When a value is halfway, in the logarithm, between its first and its last reading.
fn halfway(race: &Race, place: usize, value: impl Fn(&Tone) -> f64) -> f64 {
    let logarithms: Vec<f64> = history(race, place, value).iter().map(|value| value.max(1e-12).ln()).collect();
    let level = (logarithms[0] + logarithms[logarithms.len() - 1]) / 2.0;
    crossing(&times(race), &logarithms, level, true)
}

/// The slope of `y` on `x` once each group's means are taken off both.
pub(super) fn slope(groups: &[Vec<[f64; 2]>]) -> f64 {
    let (mut product, mut square) = (0.0, 0.0);
    for group in groups.iter().filter(|group| group.len() > 1) {
        let mean = [0, 1].map(|side| group.iter().map(|point| point[side]).sum::<f64>() / group.len() as f64);
        for [x, y] in group {
            product += (x - mean[0]) * (y - mean[1]);
            square += (x - mean[0]).powi(2);
        }
    }
    product / square
}

type Value = (&'static str, fn(&Tone) -> f64);

const VALUES: [Value; 4] = [
    ("share", |tone| tone.share),
    ("drive", |tone| tone.drive),
    ("size", |tone| tone.size),
    ("table before the norm", |tone| tone.raw),
];

fn over_time(races: &[Race]) {
    let first = &races[0];
    let shown: Vec<usize> = (0..first.readings.len())
        .filter(|&place| {
            let update = first.readings[place].update;
            [0, 10, 20, 30, 50, 80, 120, 200, 300, 450, 700, 1000, 1500, 2000, 3000].contains(&update)
        })
        .collect();
    let mut random = Random(17);
    let each = |place: usize, value: &dyn Fn(&Race, &Reading) -> f64| -> Vec<f64> {
        races.iter().map(|race| value(race, &race.readings[place])).collect()
    };
    println!(
        "\nepoch | train loss | train right % | held-out right % | rows' norm over the first | constant's share % | winners' share % together"
    );
    for &place in &shown {
        println!(
            "{} | {} | {} | {} | {} | {} | {}",
            first.readings[place].update as f64 / EPOCH,
            spread(&each(place, &|_, reading| reading.loss[0])),
            spread(&each(place, &|_, reading| 100.0 * reading.right[0] as f64 / HALF as f64)),
            spread(&each(place, &|_, reading| 100.0 * reading.right[1] as f64 / HALF as f64)),
            spread(&each(place, &|race, reading| reading.row_norm / race.readings[0].row_norm)),
            spread(&each(place, &|_, reading| 100.0 * reading.constant)),
            spread(&each(place, &|race, reading| {
                100.0 * places(race, true).iter().map(|&place| reading.tones[place].share).sum::<f64>()
            })),
        );
    }
    println!("\nThe median winner / the median loser of a network, median over networks");
    println!(
        "epoch | share % | table before the norm, over the first | gain numerator | gain divisor | gain candidate | alignment | drive | pull"
    );
    for &place in &shown {
        let pair = |value: &dyn Fn(&Race, usize, &Tone) -> f64| {
            let [winner, loser] = [true, false].map(|wanted| {
                median(
                    &races
                        .iter()
                        .map(|race| {
                            let tones = &race.readings[place].tones;
                            median(&places(race, wanted).iter().map(|&k| value(race, k, &tones[k])).collect::<Vec<_>>())
                        })
                        .collect::<Vec<_>>(),
                )
            });
            format!("{} / {}", figure(winner), figure(loser))
        };
        println!(
            "{} | {} | {} | {} | {} | {} | {} | {} | {}",
            first.readings[place].update as f64 / EPOCH,
            pair(&|_, _, tone| 100.0 * tone.share),
            pair(&|race, k, tone| tone.raw / race.readings[0].tones[k].raw),
            pair(&|_, _, tone| tone.gains[0]),
            pair(&|_, _, tone| tone.gains[1]),
            pair(&|_, _, tone| tone.gains[2]),
            pair(&|_, _, tone| alignment(tone)),
            pair(&|_, _, tone| tone.drive),
            pair(&|_, _, tone| tone.pull),
        );
    }
    println!(
        "\nThe chance that a winner is above a loser; dealt: the winners' names dealt at random; missed: winners not among the n largest shares"
    );
    println!(
        "epoch | share | drive | size | before the norm | share, dealt | networks with every winner above every loser, share | missed"
    );
    for &place in &shown {
        let mut line = format!("{}", first.readings[place].update as f64 / EPOCH);
        for (_, value) in VALUES {
            let all = each(place, &|race, reading| {
                separation(&reading.tones.iter().map(value).collect::<Vec<_>>(), &race.winners)
            });
            line += &format!(" | {}", spread(&all));
        }
        let dealt: Vec<f64> = races
            .iter()
            .map(|race| {
                let mut names = race.winners.clone();
                random.shuffle(&mut names);
                separation(&history_at(&race.readings[place], |tone| tone.share), &names)
            })
            .collect();
        let whole = each(place, &|race, reading| separation(&history_at(reading, |tone| tone.share), &race.winners));
        let missed =
            each(place, &|race, reading| missed(&history_at(reading, |tone| tone.share), &race.winners) as f64);
        println!("{line} | {} | {:.2} | {}", spread(&dealt), share_of(&whole, |value| value == 1.0), spread(&missed));
    }
}

pub(super) fn history_at(reading: &Reading, value: impl Fn(&Tone) -> f64) -> Vec<f64> {
    reading.tones.iter().map(value).collect()
}

/// How many of the `n` winners are not among the `n` largest values.
fn missed(values: &[f64], winners: &[bool]) -> usize {
    let count = winners.iter().filter(|&&winner| winner).count();
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&x, &y| values[y].total_cmp(&values[x]));
    order[..count].iter().filter(|&&place| !winners[place]).count()
}

/// The law of growth across the frequencies: `ΔX/Δt ∝ X^p` inside an interval of one network.
fn law(races: &[Race]) {
    println!(
        "\nThe exponent p of ΔX/Δt ∝ X^p over the winners that grow, epochs 5 on, until their median X is half of its last value"
    );
    println!(
        "X | p over networks | networks with p > 1 | the slope of the growth rate Δln X/Δt on ln X over all 48, in the same intervals, epochs⁻¹ | networks with a positive slope"
    );
    let mut values = VALUES.to_vec();
    values.push(("gains' product", |tone| tone.gains.iter().product()));
    for (name, value) in values {
        let (mut exponents, mut rates) = (Vec::new(), Vec::new());
        for race in races {
            let (mut growing, mut all) = (Vec::new(), Vec::new());
            let last = halves(race.readings.last().expect("a race has readings"), &race.winners, value)[0];
            for (before, after) in race.steps(5.0) {
                if before.update < 50 || halves(after, &race.winners, value)[0] > last / 2.0 {
                    continue;
                }
                let time = (after.update - before.update) as f64 / EPOCH;
                let pairs =
                    || before.tones.iter().zip(&after.tones).map(|(x, y)| (value(x), value(y))).zip(&race.winners);
                growing.push(
                    pairs()
                        .filter(|((x, y), winner)| **winner && *x > 0.0 && y > x)
                        .map(|((x, y), _)| [x.ln(), ((y - x) / time).ln()])
                        .collect(),
                );
                all.push(
                    pairs()
                        .filter(|((x, y), _)| *x > 0.0 && *y > 0.0)
                        .map(|((x, y), _)| [x.ln(), (y / x).ln() / time])
                        .collect(),
                );
            }
            exponents.push(slope(&growing));
            rates.push(slope(&all));
        }
        println!(
            "{name} | {} | {:.2} | {} | {:.2}",
            spread(&exponents),
            share_of(&exponents, |value| value > 1.0),
            spread(&rates),
            share_of(&rates, |value| value > 0.0)
        );
    }
}

impl Race {
    /// The readings in pairs at least `least` epochs apart, or the next one when readings are rarer.
    fn steps(&self, least: f64) -> Vec<(&Reading, &Reading)> {
        let mut pairs = Vec::new();
        let mut before = &self.readings[0];
        for after in &self.readings[1..] {
            if (after.update - before.update) as f64 >= least * EPOCH {
                pairs.push((before, after));
                before = after;
            }
        }
        pairs
    }
}

/// How long a winner takes to double, at different heights: equal times are an exponential, times that double
/// a straight line, times that shorten faster than either.
fn doublings(races: &[Race]) {
    println!(
        "\nEpochs a winner takes from one level to twice it, the levels as parts of its largest value; the last column over all winners' own ratio of the time 1/4 → 1/2 to the time 1/8 → 1/4 (1 exponential, 2 straight, below 1 faster)"
    );
    println!("X | 1/64 → 1/32 | 1/32 → 1/16 | 1/16 → 1/8 | 1/8 → 1/4 | 1/4 → 1/2 | 1/2 → 0.9 | ratio");
    for (name, value) in VALUES {
        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 7];
        for race in races {
            let mut inside: Vec<Vec<f64>> = vec![Vec::new(); 7];
            for place in places(race, true) {
                let values = history(race, place, value);
                let top = values.iter().copied().fold(0.0, f64::max);
                let levels = [1.0 / 64.0, 1.0 / 32.0, 1.0 / 16.0, 0.125, 0.25, 0.5, 0.9];
                let reached = levels.map(|level| {
                    if values[0] >= level * top { f64::NAN } else { crossing(&times(race), &values, level * top, true) }
                });
                for step in 0..6 {
                    inside[step].push(reached[step + 1] - reached[step]);
                }
                inside[6].push((reached[5] - reached[4]) / (reached[4] - reached[3]));
            }
            columns.iter_mut().zip(inside).for_each(|(column, inside)| column.push(median(&inside)));
        }
        let cells: Vec<String> = columns.iter().map(|column| spread(column)).collect();
        println!("{name} | {}", cells.join(" | "));
    }
}

/// What makes a loser's share fall: `Δln share = 2 Δln(its amplitude before the norm) − 2 Δln(rows' norm) + rest`.
fn losers(races: &[Race]) {
    println!("\nLosers between two epochs: medians over a network's losers");
    println!(
        "from → to | share falls × | own amplitude before the norm × | rows' norm × | part of the fall of ln share by the norm | power before the norm the winners add, over the first total | the losers | the constant"
    );
    let total = |reading: &Reading| reading.row_norm.powi(2);
    for (from, to) in [(0.0, 300.0), (0.0, 12.0), (12.0, 45.0), (45.0, 100.0), (100.0, 300.0), (12.0, 300.0)] {
        if races.iter().any(|race| times(race)[race.readings.len() - 1] < to) {
            continue;
        }

        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 7];
        for race in races {
            let at = |epoch: f64| {
                let place = times(race).iter().position(|&time| time >= epoch).expect("the epoch was reached");
                &race.readings[place]
            };
            let (before, after) = (at(from), at(to));
            let over = |value: fn(&Tone) -> f64| {
                let ratios: Vec<f64> =
                    places(race, false).iter().map(|&k| value(&after.tones[k]) / value(&before.tones[k])).collect();
                median(&ratios)
            };
            let norm = after.row_norm / before.row_norm;
            let share = over(|tone| tone.share);
            let first = total(&race.readings[0]);
            let added = |wanted: bool| {
                let sum =
                    |reading: &Reading| places(race, wanted).iter().map(|&k| reading.tones[k].raw.powi(2)).sum::<f64>();
                (sum(after) - sum(before)) / first
            };
            let whole = (total(after) - total(before)) / first;
            let entries =
                [1.0 / share, over(|tone| tone.raw), norm, 2.0 * norm.ln() / -share.ln(), added(true), added(false)];
            columns.iter_mut().zip(entries).for_each(|(column, entry)| column.push(entry));
            columns[6].push(whole - entries[4] - entries[5]);
        }
        let cells: Vec<String> = columns.iter().map(|column| spread(column)).collect();
        println!("{from} → {to} | {}", cells.join(" | "));
    }
}

/// When the winners of a network arrive, and whether they come in steps.
fn arrivals(races: &[Race]) {
    let mut random = Random(23);
    let all: Vec<Vec<f64>> = races
        .iter()
        .map(|race| {
            let mut times: Vec<f64> = places(race, true)
                .iter()
                .map(|&place| halfway(race, place, |tone| tone.share))
                .filter(|time| !time.is_nan())
                .collect();
            times.sort_by(f64::total_cmp);
            times
        })
        .collect();
    let gap = |times: &[f64]| times.windows(2).map(|pair| (pair[1] / pair[0]).ln()).fold(0.0, f64::max);
    let ratio = |times: &[f64]| times[times.len() - 1] / times[0];
    let pool: Vec<f64> = all.iter().flatten().copied().collect();
    let dealt: Vec<Vec<f64>> = all
        .iter()
        .map(|times| {
            let mut times: Vec<f64> =
                times.iter().map(|_| pool[(random.unit() * pool.len() as f64) as usize]).collect();
            times.sort_by(f64::total_cmp);
            times
        })
        .collect();
    let of = |all: &[Vec<f64>], value: &dyn Fn(&[f64]) -> f64| -> Vec<f64> {
        all.iter().filter(|times| times.len() > 1).map(|times| value(times)).collect()
    };
    println!("\nArrivals: a winner's share halfway in the logarithm");
    println!(
        "winners in a network | {}",
        spread(&races.iter().map(|race| places(race, true).len() as f64).collect::<Vec<_>>())
    );
    println!("first | {}", spread(&of(&all, &|times| times[0])));
    println!("median | {}", spread(&of(&all, &|times| median(times))));
    println!("last | {}", spread(&of(&all, &|times| times[times.len() - 1])));
    println!("last over first | {}   dealt from the pool: {}", spread(&of(&all, &ratio)), spread(&of(&dealt, &ratio)));
    println!("largest gap, ln | {}   dealt from the pool: {}", spread(&of(&all, &gap)), spread(&of(&dealt, &gap)));
    // Does the place at the start tell the time of arrival?
    for (name, value) in VALUES {
        let ranks: Vec<f64> = races
            .iter()
            .map(|race| {
                let winners = places(race, true);
                let start: Vec<f64> = winners.iter().map(|&k| -value(&race.readings[0].tones[k])).collect();
                let arrival: Vec<f64> = winners.iter().map(|&k| halfway(race, k, |tone| tone.share)).collect();
                rank_correlation(&start, &arrival)
            })
            .collect();
        println!("rank correlation of arrival with the smallness of the {name} at epoch 0 | {}", spread(&ranks));
    }
}

fn rank_correlation(first: &[f64], second: &[f64]) -> f64 {
    let ranks = |values: &[f64]| -> Vec<f64> {
        values.iter().map(|value| values.iter().filter(|other| *other < value).count() as f64).collect()
    };
    correlation(&ranks(first), &ranks(second))
}

pub(super) fn correlation(first: &[f64], second: &[f64]) -> f64 {
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let (centre, middle) = (mean(first), mean(second));
    let sum = |x: &[f64], a: f64, y: &[f64], b: f64| x.iter().zip(y).map(|(x, y)| (x - a) * (y - b)).sum::<f64>();
    sum(first, centre, second, middle)
        / (sum(first, centre, first, centre) * sum(second, middle, second, middle)).sqrt()
}

/// The time table: each event's epoch in each network.
fn events(races: &[Race]) {
    let mut table: Vec<(&str, Vec<f64>)> = Vec::new();
    let mut add =
        |name: &'static str, value: &dyn Fn(&Race) -> f64| table.push((name, races.iter().map(value).collect()));
    let winner = |race: &Race, event: &dyn Fn(usize) -> f64| {
        median(&places(race, true).iter().map(|&k| event(k)).collect::<Vec<_>>())
    };
    fn level(race: &Race, value: &dyn Fn(&Reading) -> f64, level: f64) -> f64 {
        crossing(&times(race), &race.readings.iter().map(value).collect::<Vec<_>>(), level, true)
    }
    fn separated(race: &Race, value: fn(&Tone) -> f64, part: f64) -> f64 {
        level(race, &|reading| separation(&history_at(reading, value), &race.winners), part)
    }
    add("training loss under ln 97", &|race| level(race, &|reading| -reading.loss[0], -(97.0f64).ln()));
    add("training loss under 1", &|race| level(race, &|reading| -reading.loss[0], -1.0));
    add("training loss under 0.1", &|race| level(race, &|reading| -reading.loss[0], -0.1));
    for (name, part) in [("training cells right 10%", 0.1), ("50%", 0.5), ("99%", 0.99)] {
        add(name, &|race| level(race, &|reading| reading.right[0] as f64 / HALF as f64, part));
    }
    for (name, part) in [("held-out cells right 5%", 0.05), ("10%", 0.1), ("50%", 0.5), ("90%", 0.9)] {
        add(name, &|race| level(race, &|reading| reading.right[1] as f64 / HALF as f64, part));
    }
    for (name, value) in VALUES {
        let label: &'static str = match name {
            "share" => "0.75 of the pairs in order, by share",
            "drive" => "0.75, by drive",
            "size" => "0.75, by size",
            _ => "0.75, before the norm",
        };
        add(label, &|race| separated(race, value, 0.75));
    }
    add("0.9 of the pairs in order, by share", &|race| separated(race, |tone| tone.share, 0.9));
    add("0.9, by drive", &|race| separated(race, |tone| tone.drive, 0.9));
    add("0.99, by share", &|race| separated(race, |tone| tone.share, 0.99));
    add("0.99, by drive", &|race| separated(race, |tone| tone.drive, 0.99));
    add("winner: alignment past 0.5 for good", &|race| {
        winner(race, &|k| crossing(&times(race), &history(race, k, alignment), 0.5, true))
    });
    add("winner: alignment past 0.8 for good", &|race| {
        winner(race, &|k| crossing(&times(race), &history(race, k, alignment), 0.8, true))
    });
    add("winner: gain numerator halfway", &|race| winner(race, &|k| halfway(race, k, |tone| tone.gains[0])));
    add("winner: gain divisor halfway", &|race| winner(race, &|k| halfway(race, k, |tone| tone.gains[1])));
    add("winner: gain candidate halfway", &|race| winner(race, &|k| halfway(race, k, |tone| tone.gains[2])));
    add("winner: table before the norm halfway", &|race| winner(race, &|k| halfway(race, k, |tone| tone.raw)));
    add("winner: share halfway", &|race| winner(race, &|k| halfway(race, k, |tone| tone.share)));
    add("winner: size halfway", &|race| winner(race, &|k| halfway(race, k, |tone| tone.size)));
    println!("\nThe time table, epochs");
    println!("event | epoch over networks | networks in which it happened");
    for (name, values) in &table {
        println!("{name} | {} | {:.2}", spread(values), share_of(values, |value| !value.is_nan()));
    }
    let of = |name: &str| &table.iter().find(|(other, _)| *other == name).expect("the event is listed").1;
    let before = |first: &str, second: &str| {
        let (x, y) = (of(first), of(second));
        let pairs: Vec<bool> =
            x.iter().zip(y).filter(|(x, y)| !x.is_nan() || !y.is_nan()).map(|(x, y)| y.is_nan() || x < y).collect();
        println!(
            "{first} BEFORE {second}: {} of {} networks",
            pairs.iter().filter(|&&holds| holds).count(),
            pairs.len()
        );
    };
    println!();
    before("0.9 of the pairs in order, by share", "10%");
    before("0.9 of the pairs in order, by share", "50%");
    before("0.9, by drive", "0.9 of the pairs in order, by share");
    before("winner: alignment past 0.5 for good", "winner: gain numerator halfway");
    before("winner: gain numerator halfway", "winner: share halfway");
    before("winner: gain candidate halfway", "winner: gain numerator halfway");
    before("winner: gain numerator halfway", "winner: table before the norm halfway");
}

/// `P_k/S_k` past the block (the tax) and through it, less the mean `Σ_j P_j` over all frequencies.
fn fitness(reading: &Reading) -> (Vec<f64>, Vec<f64>, f64) {
    let mean =
        reading.constant_forces.iter().sum::<f64>() + reading.tones.iter().flat_map(|tone| tone.forces).sum::<f64>();
    let part = |path: usize| reading.tones.iter().map(|tone| tone.forces[path] / tone.share).collect();
    (part(0), part(1), mean)
}

/// What the training loss asks of the table at each checkpoint, and whether the table does it.
fn fitnesses(races: &[Race]) {
    let races: Vec<&Race> = races.iter().filter(|race| race.readings[0].tones[0].forces != [0.0; 2]).collect();
    if races.is_empty() {
        return;
    }
    println!(
        "\nFitness P_k/S_k over the training loss: past the block (the tax), through it, whole; medians over networks of the median winner / the median loser; then the mean over the whole table and the constant's own"
    );
    println!(
        "epoch | past, share of frequencies below 0 | past, deviation over mean | past, winner / loser | through, winner / loser | whole, winner / loser | mean Σ P | constant | whole fitness, chance that a winner is above a loser | winners above the mean, share | losers above the mean, share"
    );
    for place in 0..races[0].readings.len() {
        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 13];
        for race in &races {
            let reading = &race.readings[place];
            let (past, through, mean) = fitness(reading);
            let unit = reading.loss[0];
            let whole: Vec<f64> = past.iter().zip(&through).map(|(x, y)| x + y).collect();
            let average = past.iter().sum::<f64>() / past.len() as f64;
            let deviation =
                (past.iter().map(|value| (value - average).powi(2)).sum::<f64>() / past.len() as f64).sqrt();
            let of = |values: &[f64], wanted: bool| {
                median(&places(race, wanted).iter().map(|&k| values[k] / unit).collect::<Vec<_>>())
            };
            let above = |wanted: bool| {
                share_of(&places(race, wanted).iter().map(|&k| whole[k]).collect::<Vec<_>>(), |value| value > mean)
            };
            let entries = [
                share_of(&past, |value| value < 0.0),
                deviation / average.abs(),
                of(&past, true),
                of(&past, false),
                of(&through, true),
                of(&through, false),
                of(&whole, true),
                of(&whole, false),
                mean / unit,
                reading.constant_forces.iter().sum::<f64>() / reading.constant / unit,
                separation(&whole, &race.winners),
                above(true),
                above(false),
            ];
            columns.iter_mut().zip(entries).for_each(|(column, entry)| column.push(entry));
        }
        let m: Vec<String> = columns.iter().map(|column| figure(median(column))).collect();
        println!(
            "{} | {} | {} | {} / {} | {} / {} | {} / {} | {} | {} | {} | {} | {}",
            races[0].readings[place].update as f64 / EPOCH,
            m[0],
            spread(&columns[1]),
            m[2],
            m[3],
            m[4],
            m[5],
            m[6],
            m[7],
            m[8],
            m[9],
            spread(&columns[10]),
            spread(&columns[11]),
            spread(&columns[12]),
        );
    }
    println!(
        "\nRank correlation over the 48 frequencies of Δ ln share in an interval with what was there at its start"
    );
    println!("epochs | whole fitness | through the block | past it | drive over share | drive | share | alignment");
    for place in 0..races[0].readings.len() - 1 {
        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 7];
        for race in &races {
            let (before, after) = (&race.readings[place], &race.readings[place + 1]);
            let change: Vec<f64> =
                before.tones.iter().zip(&after.tones).map(|(x, y)| (y.share / x.share).ln()).collect();
            let (past, through, _) = fitness(before);
            let whole: Vec<f64> = past.iter().zip(&through).map(|(x, y)| x + y).collect();
            let entries = [
                whole,
                through,
                past,
                history_at(before, |tone| tone.drive / tone.share),
                history_at(before, |tone| tone.drive),
                history_at(before, |tone| tone.share),
                history_at(before, alignment),
            ];
            columns.iter_mut().zip(entries).for_each(|(column, entry)| column.push(rank_correlation(&entry, &change)));
        }
        let cells: Vec<String> = columns.iter().map(|column| spread(column)).collect();
        let time = |place: usize| races[0].readings[place].update as f64 / EPOCH;
        println!("{} → {} | {}", time(place), time(place + 1), cells.join(" | "));
    }
}

/// The straight line `y = a + b x` of least squares, and the share of `y` it explains.
pub(super) fn line(points: &[[f64; 2]]) -> [f64; 3] {
    let count = points.len() as f64;
    let mean = [0, 1].map(|side| points.iter().map(|point| point[side]).sum::<f64>() / count);
    let sum = |x: usize, y: usize| points.iter().map(|point| (point[x] - mean[x]) * (point[y] - mean[y])).sum::<f64>();
    let slope = sum(0, 1) / sum(0, 0);
    [mean[1] - slope * mean[0], slope, sum(0, 1).powi(2) / (sum(0, 0) * sum(1, 1))]
}

/// The line `d ln(power of a wave in the table)/dt = interest · D/S − common loss` across the frequencies of a network,
/// frequency 48 left out: its drive counts four times over (`waves.rs`). The common loss is a fitted intercept, not
/// the tax of `fitnesses`.
fn interest(races: &[Race]) {
    println!("\nΔ ln(raw²)/Δt = interest · D/S − common loss over the frequencies 1..=47 of a network, epochs⁻¹");
    println!(
        "epochs | interest | common loss | explained | D/S of the median winner | of the median loser | winners with interest over the loss, share | losers"
    );

    let first = &races[0];
    for place in 0..first.readings.len() - 1 {
        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 7];
        for race in races {
            let (before, after) = (&race.readings[place], &race.readings[place + 1]);
            let time = (after.update - before.update) as f64 / EPOCH;
            let ratios = history_at(before, |tone| tone.drive / tone.share);
            let points: Vec<[f64; 2]> = (0..FREQUENCIES - 1)
                .map(|k| [ratios[k], 2.0 * (after.tones[k].raw / before.tones[k].raw).ln() / time])
                .collect();
            let [constant, slope, explained] = line(&points);
            let of = |wanted: bool| places(race, wanted).iter().map(|&k| ratios[k]).collect::<Vec<_>>();
            let above = |wanted: bool| share_of(&of(wanted), |ratio| slope * ratio + constant > 0.0);
            let entries =
                [slope, -constant, explained, median(&of(true)), median(&of(false)), above(true), above(false)];
            columns.iter_mut().zip(entries).for_each(|(column, entry)| column.push(entry));
        }
        let cells: Vec<String> = columns.iter().map(|column| spread(column)).collect();
        let time = |place: usize| first.readings[place].update as f64 / EPOCH;
        if place < 15 || place % 10 == 0 {
            println!("{} → {} | {}", time(place), time(place + 1), cells.join(" | "));
        }
    }
}

/// The epoch at which the training loss first passes `ln 97`, and the constant's share of the rows' power then.
pub(super) fn at_uniform(race: &Race) -> [f64; 2] {
    let level = (P as f64).ln();
    let place = race.readings.iter().position(|reading| reading.loss[0] < level);
    place.filter(|&place| place > 0).map_or([f64::NAN; 2], |place| {
        let (before, after) = (&race.readings[place - 1], &race.readings[place]);
        let part = (before.loss[0] - level) / (before.loss[0] - after.loss[0]);
        let between = |x: f64, y: f64| x + part * (y - x);
        [between(before.update as f64, after.update as f64) / EPOCH, between(before.constant, after.constant)]
    })
}

fn constant_at_uniform(races: &[Race]) {
    let of = |side: usize| spread(&races.iter().map(|race| at_uniform(race)[side]).collect::<Vec<_>>());
    println!("\nWhen the training loss first passes ln 97: epoch {} | the constant's share {}", of(0), of(1));
}

pub fn print(races: &[Race]) {
    println!("{} networks", races.len());
    over_time(races);
    events(races);
    law(races);
    doublings(races);
    losers(races);
    arrivals(races);
    fitnesses(races);
    interest(races);
    constant_at_uniform(races);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made race: `X` grows as `dX/dt = X^p / 50` for the winners, the losers stand still.
    fn made(exponent: f64) -> Race {
        let start = |place: usize| 0.2 + place as f64 / 300.0;
        let mut values: Vec<f64> = (0..FREQUENCIES).map(start).collect();
        let winners: Vec<bool> = (0..FREQUENCIES).map(|place| place >= 40).collect();
        let mut readings = Vec::new();
        for update in 0..=1500 {
            if update % 10 == 0 {
                let tones = values.iter().map(|&x| Tone {
                    raw: x,
                    share: x,
                    gains: [x; 3],
                    size: x,
                    drive: x,
                    ..Tone::default()
                });
                readings.push(Reading { update, tones: tones.collect(), row_norm: 1.0, ..Reading::default() });
            }
            for (value, _) in values.iter_mut().zip(&winners).filter(|(_, winner)| **winner) {
                *value += value.powf(exponent) / 500.0;
            }
        }
        Race { run: "made".into(), readings, winners }
    }

    /// The slope inside an interval gives back the exponent of the law.
    #[test]
    fn the_exponent_is_found() {
        for exponent in [0.0, 1.0, 1.5] {
            let race = made(exponent);
            let groups: Vec<Vec<[f64; 2]>> = race
                .steps(5.0)
                .iter()
                .map(|(before, after)| {
                    places(&race, true)
                        .iter()
                        .map(|&k| [before.tones[k].raw.ln(), (after.tones[k].raw - before.tones[k].raw).ln()])
                        .collect()
                })
                .collect();
            assert!((slope(&groups) - exponent).abs() < 0.12, "{exponent}: {}", slope(&groups));
        }
    }

    #[test]
    fn a_line_is_found() {
        let points: Vec<[f64; 2]> = (0..5).map(|x| [f64::from(x), 3.0 - 2.0 * f64::from(x)]).collect();
        let [constant, slope, explained] = line(&points);
        assert!((constant - 3.0).abs() < 1e-12 && (slope + 2.0).abs() < 1e-12 && (explained - 1.0).abs() < 1e-12);
    }

    #[test]
    fn order_and_crossings() {
        assert_eq!(separation(&[3.0, 1.0, 2.0, 0.0], &[true, false, true, false]), 1.0);
        assert_eq!(separation(&[1.0, 1.0], &[true, false]), 0.5);
        assert_eq!(missed(&[3.0, 1.0, 2.0, 0.0], &[true, true, false, false]), 1);
        assert_eq!(crossing(&[0.0, 1.0, 2.0, 3.0], &[0.0, 2.0, 0.0, 2.0], 1.0, false), 0.5);
        assert_eq!(crossing(&[0.0, 1.0, 2.0, 3.0], &[0.0, 2.0, 0.0, 2.0], 1.0, true), 2.5);
        assert!((rank_correlation(&[1.0, 2.0, 3.0], &[9.0, 8.0, 7.0]) + 1.0).abs() < 1e-12);
        assert_eq!(quantile(&[4.0, 0.0, 2.0], 0.25), 1.0);
    }
}
