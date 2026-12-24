//! The tables of the fourth round of `waves/timeline.md`, after the review: what winners do to losers, which
//! numbers tell the growth of a wave, and the law along a winner's own time.

use super::report::{
    alignment, at_uniform, correlation, crossing, figure, history, history_at, line, median, places, separation,
    share_of, slope, spread, times,
};

use super::{FREQUENCIES, Race, Reading, Silenced, Tone};
use crate::data::{HALF, Random};

fn reading_at(race: &Race, epoch: usize) -> Option<&Reading> {
    race.readings.iter().find(|reading| reading.update == epoch * 10)
}

type Predictor = (&'static str, fn(&Tone) -> f64);

const PREDICTORS: [Predictor; 6] = [
    ("D/S", |tone| tone.drive / tone.share),
    ("size/S", |tone| tone.size / tone.share),
    ("D", |tone| tone.drive),
    ("size", |tone| tone.size),
    ("ln S", |tone| tone.share.ln()),
    ("alignment", alignment),
];

/// How much of the differences between frequencies 1..=47 in `Δ ln(raw²)` one straight line on one number explains.
fn rivals(races: &[Race]) {
    println!("\nPart of the differences in Δ ln(raw²) between two checkpoints that a line on one number explains");
    println!("epochs | {}", PREDICTORS.map(|(name, _)| name).join(" | "));
    let marks = [0, 12, 20, 30, 45, 70, 100, 150, 200, 300];
    for pair in marks.windows(2) {
        let cells = PREDICTORS.map(|(_, value)| {
            let explained: Vec<f64> = races
                .iter()
                .filter_map(|race| Some((reading_at(race, pair[0])?, reading_at(race, pair[1])?)))
                .map(|(before, after)| {
                    let points: Vec<[f64; 2]> = (0..FREQUENCIES - 1)
                        .map(|k| [value(&before.tones[k]), 2.0 * (after.tones[k].raw / before.tones[k].raw).ln()])
                        .collect();
                    line(&points)[2]
                })
                .collect();
            spread(&explained)
        });
        println!("{} → {} | {}", pair[0], pair[1], cells.join(" | "));
    }
}

/// Epochs between the samples of a drive.
const STEP: usize = 5;

/// The exponent of `D' ∝ D^p` along one winner's own rise between two heights, parts of its top; and the growth
/// rate of `D'` in the later half of that rise over the rate in the earlier half. A steady background in `D` raises
/// the first above 1 for an exponential, but leaves the second at 1.
fn own_law(times: &[f64], drive: &[f64], (from, to): (f64, f64)) -> [f64; 2] {
    let top = drive.iter().copied().fold(0.0, f64::max);
    let [start, end] = [from, to].map(|level| crossing(times, drive, level * top, true));
    let inside: Vec<usize> = (0..times.len()).filter(|&at| times[at] >= start && times[at] <= end).collect();
    let samples: Vec<[f64; 3]> = inside
        .windows(STEP + 1)
        .map(|window| (window[0], window[STEP]))
        .filter(|&(low, high)| drive[high] > drive[low] && drive[low] > 0.0)
        .map(|(low, high)| {
            let rise = (drive[high] - drive[low]) / (times[high] - times[low]);
            [(drive[low] * drive[high]).sqrt().ln(), rise.ln(), (times[low] + times[high]) / 2.0]
        })
        .collect();
    if samples.len() < 8 {
        return [f64::NAN; 2];
    }
    let of = |samples: &[[f64; 3]], x: usize| slope(&[samples.iter().map(|sample| [sample[x], sample[1]]).collect()]);
    let (early, late) = samples.split_at(samples.len() / 2);
    [of(&samples, 0), of(late, 2) / of(early, 2)]
}

/// The exponent of `D' ∝ D^p` across the winners of a network at one time, in one phase of the training: the slope inside
/// intervals of `STEP` epochs. The law of `report` takes all phases together.
fn across_winners(race: &Race, (from, to): (usize, usize)) -> f64 {
    let intervals: Vec<Vec<[f64; 2]>> = (from..to)
        .step_by(STEP)
        .filter_map(|epoch| Some((reading_at(race, epoch)?, reading_at(race, epoch + STEP)?)))
        .map(|(before, after)| {
            places(race, true)
                .iter()
                .map(|&k| [before.tones[k].drive, after.tones[k].drive])
                .filter(|[low, high]| *low > 0.0 && high > low)
                .map(|[low, high]| [(low * high).sqrt().ln(), ((high - low) / STEP as f64).ln()])
                .collect()
        })
        .collect();
    slope(&intervals)
}

fn along_time(races: &[Race]) {
    // Networks read after every epoch only.
    let dense = |race: &&Race| race.readings.len() > 250;
    let races: Vec<Race> = races
        .iter()
        .filter(dense)
        .map(|race| Race {
            readings: race.readings.iter().filter(|reading| reading.update % 10 == 0).cloned().collect(),
            ..race.clone()
        })
        .collect();
    if races.is_empty() {
        return;
    }
    println!("\nThe drive of the median winner along its own time, {} networks", races.len());
    println!(
        "heights, parts of its top | exponent p of D' ∝ D^p | networks with p > 1 | growth rate of D', later half over earlier half | networks above 1"
    );
    for (name, heights) in
        [("1/64 → 1/8", (1.0 / 64.0, 0.125)), ("1/32 → 1/4", (1.0 / 32.0, 0.25)), ("1/8 → 3/4", (0.125, 0.75))]
    {
        let laws: Vec<[f64; 2]> = races
            .iter()
            .map(|race| {
                let own: Vec<[f64; 2]> = places(race, true)
                    .iter()
                    .map(|&k| own_law(&times(race), &history(race, k, |tone| tone.drive), heights))
                    .collect();
                [0, 1].map(|side| median(&own.iter().map(|law| law[side]).collect::<Vec<_>>()))
            })
            .collect();
        let of = |side: usize| laws.iter().map(|law| law[side]).collect::<Vec<_>>();
        println!(
            "{name} | {} | {:.2} | {} | {:.2}",
            spread(&of(0)),
            share_of(&of(0), |value| value > 1.0),
            spread(&of(1)),
            share_of(&of(1), |value| value > 1.0)
        );
    }
    println!("Across the winners of a network at one time: epochs | exponent p of D' ∝ D^p | networks with p > 1");
    for phase in [(45, 70), (70, 110), (110, 150), (150, 200), (200, 300)] {
        let exponents: Vec<f64> = races.iter().map(|race| across_winners(race, phase)).collect();
        println!(
            "{} → {} | {} | {:.2}",
            phase.0,
            phase.1,
            spread(&exponents),
            share_of(&exponents, |value| value > 1.0)
        );
    }
    let level = 0.5;
    let arrivals: Vec<Vec<f64>> = races
        .iter()
        .map(|race| {
            let mut all: Vec<f64> = places(race, true)
                .iter()
                .map(|&k| crossing(&times(race), &history(race, k, |tone| tone.drive), level, true))
                .filter(|time| !time.is_nan())
                .collect();
            all.sort_by(f64::total_cmp);
            all
        })
        .filter(|all: &Vec<f64>| all.len() > 2)
        .collect();
    steps(&arrivals);
}

/// The largest gap between arrivals in a row, over the whole range in the logarithm: near 1 for two crowds.
fn largest_gap(arrivals: &[f64]) -> f64 {
    let range = (arrivals[arrivals.len() - 1] / arrivals[0]).ln();
    arrivals.windows(2).map(|pair| (pair[1] / pair[0]).ln()).fold(0.0, f64::max) / range
}

/// Whether winners come in crowds, and how many networks would have to have two crowds for this to be seen.
fn steps(arrivals: &[Vec<f64>]) {
    let mut random = Random(29);
    let pool: Vec<f64> = arrivals.iter().flatten().copied().collect();
    let mut deal = |crowds: f64| -> f64 {
        let gaps: Vec<f64> = arrivals
            .iter()
            .map(|own| {
                let mut draw = || pool[(random.unit() * pool.len() as f64) as usize];
                let centres = [draw(), draw()];
                let mut dealt: Vec<f64> = own.iter().map(|_| draw()).collect();
                if random.unit() < crowds {
                    for (place, time) in dealt.iter_mut().enumerate() {
                        *time = centres[place % 2] * (1.0 + 0.1 * (random.unit() - 0.5));
                    }
                }
                dealt.sort_by(f64::total_cmp);
                largest_gap(&dealt)
            })
            .collect();
        median(&gaps)
    };
    let sets: Vec<f64> = (0..2000).map(|_| deal(0.0)).collect();
    let bound = super::report::quantile(&sets, 0.95);
    println!(
        "Arrivals, the drive passing 0.5: largest gap over the whole range, median network {} | dealt sets {}",
        figure(median(&arrivals.iter().map(|own| largest_gap(own)).collect::<Vec<_>>())),
        spread(&sets)
    );
    for crowds in [0.25, 0.5, 0.75, 1.0] {
        let found: Vec<f64> = (0..2000).map(|_| deal(crowds)).collect();
        println!(
            "  with two crowds in {crowds} of the networks: seen with chance {:.2}",
            share_of(&found, |gap| gap > bound)
        );
    }
}

/// Inside a network: does the loss ask more for winners than for losers?
fn pulls(races: &[Race]) {
    println!(
        "\nThe chance that a winner's pull is above a loser's of its network; and the largest over the smallest pull"
    );
    for epoch in [0, 12, 30, 45, 70, 100, 150] {
        let readings: Vec<(&Race, &Reading)> =
            races.iter().filter_map(|race| Some((race, reading_at(race, epoch)?))).collect();
        let chance: Vec<f64> = readings
            .iter()
            .map(|(race, reading)| separation(&history_at(reading, |tone| tone.pull), &race.winners))
            .collect();
        let range: Vec<f64> = readings
            .iter()
            .map(|(_, reading)| {
                let pulls = history_at(reading, |tone| tone.pull);
                pulls.iter().copied().fold(f64::MIN, f64::max) / pulls.iter().copied().fold(f64::MAX, f64::min)
            })
            .collect();
        println!("{epoch} | {} | {}", spread(&chance), spread(&range));
    }
}

/// The tax itself, not over the loss: how it falls, and how many waves do not pay it.
fn taxes(races: &[Race]) {
    let races: Vec<&Race> = races.iter().filter(|race| race.readings[0].tones[0].forces != [0.0; 2]).collect();
    if races.is_empty() {
        return;
    }
    println!(
        "\nThe force past the block over the share, mean over the frequencies; waves that do not pay; networks with one; mean fitness Σ P of the table below 0 in networks"
    );
    for place in 0..races[0].readings.len() {
        let readings: Vec<&Reading> = races.iter().map(|race| &race.readings[place]).collect();
        let means: Vec<f64> = readings
            .iter()
            .map(|reading| {
                history_at(reading, |tone| tone.forces[0] / tone.share).iter().sum::<f64>() / FREQUENCIES as f64
            })
            .collect();
        let free: Vec<usize> =
            readings.iter().map(|reading| reading.tones.iter().filter(|tone| tone.forces[0] >= 0.0).count()).collect();
        let whole = |reading: &Reading| {
            reading.constant_forces.iter().sum::<f64>() + reading.tones.iter().flat_map(|tone| tone.forces).sum::<f64>()
        };
        println!(
            "{} | {} | {} of {} | {} of {} | {}",
            readings[0].update / 10,
            spread(&means),
            free.iter().sum::<usize>(),
            FREQUENCIES * races.len(),
            free.iter().filter(|&&count| count > 0).count(),
            races.len(),
            readings.iter().filter(|reading| whole(reading) < 0.0).count()
        );
    }
}

/// The epochs of the time table from the curves of `train`, which hold every epoch and need no line between
/// checkpoints.
pub fn print_curves(text: &str) {
    let mut runs: Vec<(&str, Vec<[f64; 4]>)> = Vec::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        if runs.last().is_none_or(|(seed, _)| *seed != fields[3]) {
            runs.push((fields[3], Vec::new()));
        }
        let number = |place: usize| fields[place].parse().unwrap_or(f64::NAN);
        runs.last_mut().expect("a run was pushed").1.push([number(7), number(8), number(9), number(10)]);
    }
    println!("{} networks, every epoch", runs.len());
    let events: [(&str, usize, f64); 7] = [
        ("training loss under ln 97", 2, -(97.0f64).ln()),
        ("training loss under 0.1", 2, -0.1),
        ("training cells right 50%", 1, 0.5),
        ("training cells right 99%", 1, 0.99),
        ("held-out cells right 10%", 3, 0.1),
        ("held-out cells right 50%", 3, 0.5),
        ("held-out cells right 90%", 3, 0.9),
    ];
    for (name, column, level) in events {
        let scale = if column == 2 { -1.0 } else { 1.0 / HALF as f64 };
        let found: Vec<f64> = runs
            .iter()
            .map(|(_, rows)| {
                let [times, values] = [(0, 1.0), (column, scale)]
                    .map(|(place, scale)| rows.iter().map(|row| scale * row[place]).collect::<Vec<_>>());
                crossing(&times, &values, level, true)
            })
            .collect();
        println!("{name} | {} | {:.2}", spread(&found), share_of(&found, |epoch| !epoch.is_nan()));
    }
}

pub fn print(races: &[Race]) {
    taxes(races);

    pulls(races);
    rivals(races);
    along_time(races);
}

const COMPARED: [&str; 14] = [
    "the constant's share %",
    "amplitude of its own losers, 300 over 0",
    "amplitude of the base's losers, 300 over the epoch",
    "the same waves in the base's run",
    "winners",
    "of them losers of the base",
    "drive of the median winner",
    "held-out cells right %",
    "training cells right %",
    "correlation of the final sizes with the base's",
    "chance that a new winner's share at the epoch is above a remaining loser's",
    "amplitude of the new winners, 300 over the epoch",
    "the same waves in the base's run",
    "the constant's share % when the loss passes ln 97",
];

/// Whether a wave was held at zero at the end of a training.
fn held(tone: &Tone) -> bool {
    tone.raw < 1e-5
}

/// One training beside `base`, the same seed trained in another way, since the epoch at which something was changed.
/// Amplitudes are those of the table before the norm; a wave held at zero in either is left out of every ratio.
fn beside(base: &Race, race: &Race, since: usize) -> [f64; COMPARED.len()] {
    let at = |race: &'_ Race, epoch: usize| reading_at(race, epoch).expect("the epoch was read").tones.clone();
    let (first, from, last) = (at(race, 0), at(race, since), at(race, 300));
    let (base_from, base_last) = (at(base, since), at(base, 300));
    let there = |k: &usize| !held(&last[*k]) && !held(&base_last[*k]);
    let ratio = |after: &[Tone], before: &[Tone], waves: &[usize]| {
        median(&waves.iter().filter(|k| there(k)).map(|&k| after[k].raw / before[k].raw).collect::<Vec<_>>())
    };
    let (own, losers) = (places(race, true), places(base, false));
    let new: Vec<usize> = own.iter().copied().filter(|k| losers.contains(k)).collect();
    let end = reading_at(race, 300).expect("the epoch was read");
    let sizes = |tones: &[Tone]| (0..FREQUENCIES).filter(there).map(|k| tones[k].size).collect::<Vec<_>>();
    let left: Vec<usize> = losers.iter().copied().filter(there).collect();
    [
        100.0 * end.constant,
        ratio(&last, &first, &places(race, false)),
        ratio(&last, &from, &losers),
        ratio(&base_last, &base_from, &losers),
        own.len() as f64,
        new.len() as f64,
        median(&own.iter().map(|&k| last[k].drive).collect::<Vec<_>>()),
        100.0 * end.right[1] as f64 / HALF as f64,
        100.0 * end.right[0] as f64 / HALF as f64,
        correlation(&sizes(&last), &sizes(&base_last)),
        separation(
            &left.iter().map(|&k| from[k].share).collect::<Vec<_>>(),
            &left.iter().map(|&k| race.winners[k]).collect::<Vec<_>>(),
        ),
        ratio(&last, &from, &new),
        ratio(&base_last, &base_from, &new),
        100.0 * at_uniform(race)[1],
    ]
}

/// Other trainings of the same seeds beside `base`, at epoch 300.
pub fn compare(base: &[Race], others: &[(String, Vec<Race>)], since: usize) {
    let mut lines: Vec<String> = COMPARED.iter().map(|name| name.replace("the epoch", &since.to_string())).collect();
    let mut counts = String::from("all winners; common with the base, by chance, of the base's; networks above chance");
    let mut head = String::from("at epoch 300");
    let mut show = |name: &str, races: &[Race]| {
        let pairs: Vec<(&Race, &Race)> =
            races.iter().filter_map(|race| Some((base.iter().find(|other| other.run == race.run)?, race))).collect();
        let entries: Vec<_> = pairs.iter().map(|(base, race)| beside(base, race, since)).collect();
        for (place, line) in lines.iter_mut().enumerate() {
            *line += &format!(" | {}", spread(&entries.iter().map(|entries| entries[place]).collect::<Vec<_>>()));
        }
        let common =
            |(base, race): &(&Race, &Race)| places(race, true).iter().filter(|&&k| base.winners[k]).count() as f64;
        let count = |race: &Race| places(race, true).len() as f64;
        // A wave held at zero cannot win, so chance deals the winners to the others.
        let chance = |(base, race): &(&Race, &Race)| {
            let end = &reading_at(race, 300).expect("the epoch was read").tones;
            let open: Vec<usize> = (0..FREQUENCIES).filter(|&k| !held(&end[k])).collect();
            count(race) * open.iter().filter(|&&k| base.winners[k]).count() as f64 / open.len() as f64
        };
        counts += &format!(
            " | {}; {}, {:.1}, {}; {} of {}",
            pairs.iter().map(|(_, race)| count(race)).sum::<f64>(),
            pairs.iter().map(common).sum::<f64>(),
            pairs.iter().map(chance).sum::<f64>(),
            pairs.iter().map(|(base, _)| count(base)).sum::<f64>(),
            pairs.iter().filter(|pair| common(pair) > chance(pair)).count(),
            pairs.len()
        );
        head += &format!(" | {name}");
    };
    show("base", base);
    others.iter().for_each(|(name, races)| show(name.rsplit('/').next().unwrap_or(name), races));
    println!("{head}\n{counts}\n{}", lines.join("\n"));
}

/// What silencing the winners does at once to the forces on the losers. `all` holds a network's row of an epoch.
pub fn print_silence(all: &[(usize, Vec<(Race, Silenced)>)]) {
    println!(
        "Forces P_k/S_k on the median loser, medians over networks; the strongest losers, which the third row silences, are left out of all three"
    );
    println!(
        "epoch | silenced | training loss | past the block | through it | both | mean over the table | loser less the mean | losers above the mean, share | losers whose force the silence raised, share"
    );
    for (epoch, networks) in all {
        for (row, name) in ["nothing", "the winners", "as many losers"].into_iter().enumerate() {
            let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 8];
            for (race, silenced) in networks {
                let reading = reading_at(race, *epoch).expect("the epoch was read");
                let kept: Vec<usize> = places(race, false).into_iter().filter(|&k| !silenced.removed[2][k]).collect();
                let share = |k: usize| reading.tones[k].share;
                let force = |row: usize, path: usize, k: usize| silenced.forces[row][k + 1][path] / share(k);
                let whole = |row: usize, k: usize| force(row, 0, k) + force(row, 1, k);
                let left: f64 = 1.0 - (0..FREQUENCIES).filter(|&k| silenced.removed[row][k]).map(share).sum::<f64>();
                let mean = silenced.forces[row].iter().flatten().sum::<f64>() / left;
                let of = |value: &dyn Fn(usize) -> f64| kept.iter().map(|&k| value(k)).collect::<Vec<_>>();
                let both = median(&of(&|k| whole(row, k)));
                let entries = [
                    silenced.loss[row],
                    median(&of(&|k| force(row, 0, k))),
                    median(&of(&|k| force(row, 1, k))),
                    both,
                    mean,
                    both - mean,
                    share_of(&of(&|k| whole(row, k) - mean), |value| value > 0.0),
                    share_of(&of(&|k| whole(row, k) - whole(0, k)), |value| value > 0.0),
                ];
                columns.iter_mut().zip(entries).for_each(|(column, entry)| column.push(entry));
            }
            let cells: Vec<String> = columns.iter().map(|column| spread(column)).collect();
            println!("{epoch} | {name} | {}", cells.join(" | "));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `X' = X^p / 40` from `X = 0.02`, with a steady background, read every epoch until `X` is 1, then held.
    fn made(exponent: f64, background: f64) -> [f64; 2] {
        let (mut value, mut drive) = (0.02f64, Vec::new());
        for _ in 0..400 {
            drive.push(value + background);
            for _ in 0..100 {
                value = (value + value.powf(exponent) / 4000.0).min(1.0);
            }
        }
        let times: Vec<f64> = (0..drive.len()).map(|epoch| epoch as f64).collect();
        own_law(&times, &drive, (1.0 / 32.0, 0.25))
    }

    /// The exponent is found without a background; with one, only the second number still tells an exponential.
    #[test]
    fn a_background_does_not_pass_for_a_faster_law() {
        for exponent in [1.0, 1.3] {
            assert!((made(exponent, 0.0)[0] - exponent).abs() < 0.02, "{:?}", made(exponent, 0.0));
        }
        let [exponent, ratio] = made(1.0, 0.02);
        assert!(exponent > 1.1 && (ratio - 1.0).abs() < 0.02, "{exponent} {ratio}");
        assert!(made(1.3, 0.02)[1] > 1.2);
    }

    /// A race of `amplitudes` before the norm, at the first reading and at the last; the first two waves win.
    fn raced(amplitudes: [[f64; 4]; 2]) -> Race {
        let reading = |update: usize, few: [f64; 4]| Reading {
            update,
            tones: (0..FREQUENCIES)
                .map(|k| few.get(k).copied().unwrap_or(1.0 + k as f64 / 100.0))
                .map(|raw| Tone { raw, share: raw, size: raw, drive: raw, ..Tone::default() })
                .collect(),
            ..Reading::default()
        };
        let [first, last] = amplitudes;
        let readings = vec![reading(0, first), reading(450, first), reading(3000, last)];
        Race {
            run: "1".into(),
            readings,
            winners: (0..FREQUENCIES).map(|k| last.get(k).is_some_and(|&x| x > 5.0)).collect(),
        }
    }

    /// The new winner is the one that won when the first was held at zero, and no ratio counts a wave held at zero.
    #[test]
    fn a_training_stands_beside_its_base() {
        let base = raced([[2.0, 2.0, 1.5, 1.0], [10.0, 8.0, 0.75, 0.5]]);
        let other = raced([[2.0, 2.0, 1.5, 1.0], [0.0, 8.0, 6.0, 0.5]]);
        let found = beside(&base, &other, 45);
        assert_eq!([found[4], found[5]], [2.0, 1.0]);
        assert!((found[11] - 4.0).abs() < 1e-12 && (found[12] - 0.5).abs() < 1e-12, "{found:?}");
        assert_eq!(found[10], 1.0);
        assert!((beside(&base, &base, 45)[9] - 1.0).abs() < 1e-12);
    }

    /// Across waves that grow by `D' = D^p` the exponent is found from one interval on.
    #[test]
    fn the_exponent_across_winners_is_found() {
        let mut race = raced([[1.0, 1.2, 1.4, 1.6], [6.0; 4]]);
        let first = race.readings[0].tones.clone();
        race.readings = vec![race.readings[0].clone(), Reading { update: 50, ..race.readings[0].clone() }];
        race.readings[1]
            .tones
            .iter_mut()
            .zip(&first)
            .for_each(|(tone, first)| tone.drive += 0.01 * first.drive.powf(1.4));
        assert!((across_winners(&race, (0, 5)) - 1.4).abs() < 0.02, "{}", across_winners(&race, (0, 5)));
    }

    #[test]
    fn two_crowds_leave_one_gap() {
        assert!(largest_gap(&[10.0, 10.1, 30.0, 30.2]) > 0.9);
        assert!(largest_gap(&[10.0, 20.0, 40.0, 80.0]) < 0.34);
    }
}
