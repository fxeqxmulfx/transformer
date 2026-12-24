//! S16 of `task.md`: how much of the choice of the winners a number table carries into another network, and
//! what of the table carries it (`waves/swap.md`). `causes train swap OUT` and `causes train swap-powers OUT`
//! train the networks, `causes swap FOLDER` compares them.

use super::score::{self, Scale};
use super::*;
use crate::explain::Spectrum;
use crate::model;

/// The starts of the design, in a ring: each table also meets the matrices of the start after it.
const RING: std::ops::RangeInclusive<u32> = 1001..=1024;
/// A start and the one so many places on give each other's waves their powers.
const STRANGER: u32 = 100;
/// The starts on which the rule from a wave's power to its winning is fitted; none of them is in a comparison.
const FITTED: std::ops::RangeInclusive<u32> = 1053..=1200;
/// The starts of the comparisons.
const COMPARED: std::ops::RangeInclusive<u32> = 1001..=1052;

fn after(start: u32) -> u32 {
    if start == *RING.end() { *RING.start() } else { start + 1 }
}

fn matrices(job: &mut Job, start: u32) {
    (job.parts[1], job.parts[2]) = (start, start);
}

/// Every start whole, and every table with the matrices of the next start; on a half and on the whole table.
pub fn jobs() -> Vec<Job> {
    let mut jobs = Vec::new();
    for (cells, sample) in [("half", Sample::Half), ("all", Sample::Table)] {
        for start in RING {
            for mixed in [false, true] {
                let label = format!("{cells}-{}", if mixed { "mixed" } else { "plain" });
                let mut job = Job::plain(&label, start, *HALVES.start(), ORDERS[0]);
                matrices(&mut job, if mixed { after(start) } else { start });
                job.sample = sample;
                jobs.push(job);
            }
        }
    }
    jobs
}

/// The whole table in a second batch order. `all-order`: the starts that `causes` did not train so.
/// `all-powers`: of a table only the powers of its waves, on the directions of a stranger, with the matrices of
/// the next start. `all-fit`: the directions of a start's waves with its own matrices, the powers a stranger's.
pub fn power_jobs() -> Vec<Job> {
    let job = |label: &str, start: u32| {
        let mut job = Job::plain(label, start, *HALVES.start(), ORDERS[1]);
        job.sample = Sample::Table;
        job
    };
    let orders = (*STARTS.end() + 1..=*RING.end()).map(|start| job("all-order", start));
    let powers = RING.map(|start| {
        let mut job = job("all-powers", start + STRANGER);
        matrices(&mut job, after(start));
        job.powers = Some(start);
        job
    });
    let fit = RING.map(|start| Job { powers: Some(start + STRANGER), ..job("all-fit", start) });
    orders.chain(powers).chain(fit).collect()
}

/// The directions of a start's waves with its own matrices and the powers of a stranger, on the half.
pub fn half_jobs() -> Vec<Job> {
    RING.map(|start| Job {
        powers: Some(start + STRANGER),
        ..Job::plain("half-fit", start, *HALVES.start(), ORDERS[1])
    })
    .collect()
}

fn rows(params: &[f32], normalized: bool) -> Vec<Vec<f64>> {
    let row = |number: usize| -> Vec<f64> {
        let row: Vec<f64> = params[number * 128..][..128].iter().copied().map(f64::from).collect();
        if normalized { model::rms_norm(&row) } else { row }
    };
    (0..P).map(row).collect()
}

/// The share of the constant and of each frequency in the power of the normalized rows.
pub fn row_powers(params: &[f32]) -> Vec<f64> {
    Spectrum::of(&rows(params, true)).shares()
}

/// The weights with the powers of the waves of the number table changed to `target`, their directions kept.
/// The rows are normalized after a wave is scaled, which moves the powers again, so the gains are found by
/// repetition.
pub fn with_powers(mut params: Vec<f32>, target: &[f64]) -> Vec<f32> {
    let spectrum = Spectrum::of(&rows(&params, false));
    let mut gains = vec![1.0; target.len()];
    for _ in 0..12 {
        let table = spectrum.table(|frequency| (gains[frequency], 0));
        params.iter_mut().zip(table.iter().flatten()).for_each(|(weight, &value)| *weight = value as f32);
        for ((gain, target), power) in gains.iter_mut().zip(target).zip(row_powers(&params)) {
            *gain *= (target / power).sqrt();
        }
    }
    params
}

/// The power of each frequency in the random table of a start.
fn lengths(start: u32) -> Vec<f64> {
    row_powers(&data::initial(start, 128, 1, 128))[1..].to_vec()
}

/// The correlation with the winners of as many frequencies of the greatest power as there are winners, 48
/// counted twice, since it has one pattern where the others have two.
fn foretold(lengths: &[f64], outcome: &Outcome) -> f64 {
    let winners = outcome.wins.iter().filter(|&&win| win > 0.0).count();
    let length = |place: usize| lengths[place] * if place + 1 == FREQUENCIES { 2.0 } else { 1.0 };
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by(|&first, &second| length(second).total_cmp(&length(first)));
    let mut picks = vec![0.0; lengths.len()];
    order[..winners].iter().for_each(|&place| picks[place] = 1.0);
    correlation(&picks, &outcome.wins)
}

/// The mean and its standard error.
fn estimate(values: &[f64]) -> (f64, f64) {
    let (count, center) = (values.len() as f64, mean(values));
    let variance = values.iter().map(|value| (value - center).powi(2)).sum::<f64>() / (count - 1.0);
    (center, (variance / count).sqrt())
}

fn shown(values: &[f64]) -> String {
    let (value, error) = estimate(values);
    format!("{value:.3} ± {error:.3}")
}

/// Values of mean 0 and mean square 1.
fn standard(values: &[f64]) -> Vec<f64> {
    let center = mean(values);
    let spread = mean(&values.iter().map(|value| (value - center).powi(2)).collect::<Vec<f64>>()).sqrt();
    values.iter().map(|value| (value - center) / spread).collect()
}

/// What of an outcome is compared.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Measure {
    /// The winners.
    Winners,
    /// The winners among 1 to 47: 48 wins in half of all networks, whatever their start.
    WithoutTaste,
    /// The strength of the units at 1 to 47, without a threshold.
    Strengths,
}

const MEASURES: [Measure; 3] = [Measure::Winners, Measure::WithoutTaste, Measure::Strengths];

impl Measure {
    fn of(self, outcome: &Outcome) -> &[f64] {
        match self {
            Self::Winners => &outcome.wins,
            Self::WithoutTaste => &outcome.wins[..FREQUENCIES - 1],
            Self::Strengths => &outcome.sizes[..FREQUENCIES - 1],
        }
    }

    fn overlap(self, first: &Outcome, second: &Outcome) -> f64 {
        correlation(self.of(first), self.of(second))
    }
}

/// Outcomes by the start that names them.
type Set = BTreeMap<u32, Outcome>;

/// The overlap of `first[s]` with `second[partner(s)]` by `s`, and the mean over all other pairs.
fn pairs(first: &Set, second: &Set, partner: fn(u32) -> u32, measure: Measure) -> (BTreeMap<u32, f64>, f64) {
    let (mut own, mut others) = (BTreeMap::new(), Vec::new());
    for (&start, run) in first {
        for (&other, against) in second {
            let value = measure.overlap(run, against);
            if other == partner(start) {
                own.insert(start, value);
            } else {
                others.push(value);
            }
        }
    }
    (own, mean(&others))
}

/// How an outcome depends on the power of a wave: its mean in each bin of half a standard deviation of the
/// power within a network, from -2 to 3.
struct Rule([f64; 12]);

impl Rule {
    fn bin(deviation: f64) -> usize {
        ((deviation + 2.0) * 2.0 + 1.0).clamp(0.0, 11.0) as usize
    }

    fn fit(lengths: &BTreeMap<u32, Vec<f64>>, census: &Set, measure: Measure) -> Self {
        let mut bins = [(0.0, 0.0); 12];
        for start in FITTED {
            let deviations = standard(&lengths[&start][..FREQUENCIES - 1]);
            for (deviation, value) in deviations.iter().zip(standard(measure.of(&census[&start]))) {
                let bin = &mut bins[Self::bin(*deviation)];
                *bin = (bin.0 + value, bin.1 + 1.0);
            }
        }
        Self(bins.map(|(sum, count): (f64, f64)| sum / count.max(1.0)))
    }

    /// The outcome of 1 to 47 foretold from the powers in the first table.
    fn guess(&self, lengths: &[f64]) -> Vec<f64> {
        let guess: Vec<f64> =
            standard(&lengths[..FREQUENCIES - 1]).iter().map(|&deviation| self.0[Self::bin(deviation)]).collect();
        let center = mean(&guess);
        guess.iter().map(|value| value - center).collect()
    }
}

/// The mean product of two series.
fn product(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(first, second)| first * second).sum::<f64>() / first.len() as f64
}

/// The part of the variance of an outcome that the guess takes away; the guess was fitted on other networks.
fn explained(guess: &[f64], outcome: &[f64]) -> f64 {
    2.0 * product(guess, &standard(outcome)) - product(guess, guess)
}

/// What two outcomes have in common beside the guess.
fn remainder(guess: &[f64], first: &[f64], second: &[f64]) -> f64 {
    let less = |values: &[f64]| -> Vec<f64> {
        standard(values).iter().zip(guess).map(|(value, guess)| value - guess).collect()
    };
    product(&less(first), &less(second))
}

/// The outcomes of `waves` for networks of `train`, by the seed of their start.
fn by_seed(file: &Path) -> Result<Set> {
    let mut set = Set::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let seed = fields[0].split('-').find_map(|part| part.strip_prefix('s')).ok_or("a run names its seed")?;
        set.entry(seed.parse()?).or_insert_with(Outcome::empty).read(&fields)?;
    }
    Ok(set)
}

/// The networks that the hidden score is read from.
struct Compared<'a> {
    lengths: &'a BTreeMap<u32, Vec<f64>>,
    census: &'a Set,
    half: &'a Set,
    half_table: &'a Set,
    transplanted: &'a Set,
    plain: &'a Set,
    mixed: &'a Set,
    order: &'a Set,
    powers: &'a Set,
    fit: &'a Set,
    equal: &'a Set,
    untouched: &'a Set,
    shuffled: &'a Set,
}

const RESAMPLES: usize = 2000;

/// A value of several lists of overlaps, and its standard error over lists drawn anew from the same starts.
/// Lists of one length are of the same starts and are drawn together.
fn resampled(lists: &[&[f64]], value: impl Fn(&[f64]) -> f64) -> String {
    let whole: Vec<f64> = lists.iter().map(|list| mean(list)).collect();
    let mut random = Random(0x7363_6f72_6531);
    let drawn: Vec<f64> = (0..RESAMPLES)
        .map(|_| {
            let mut places: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            let means: Vec<f64> = lists
                .iter()
                .map(|list| {
                    let count = list.len();
                    let places = places
                        .entry(count)
                        .or_insert_with(|| (0..count).map(|_| (random.next() % count as u64) as usize).collect());
                    places.iter().map(|&place| list[place]).sum::<f64>() / count as f64
                })
                .collect();
            value(&means)
        })
        .collect();
    let center = mean(&drawn);
    let error = (drawn.iter().map(|value| (value - center).powi(2)).sum::<f64>() / RESAMPLES as f64).sqrt();
    format!("{:.3} ± {error:.3}", value(&whole))
}

/// The winners as the top of a sum of two hidden parts, the powers and the fit (`score.rs`).
fn hidden_score(sets: &Compared, half_fit: &Set) {
    let winning =
        sets.census.values().map(|run| mean(Measure::WithoutTaste.of(run))).sum::<f64>() / sets.census.len() as f64;
    let scale = Scale::new(winning);
    println!("\nthe hidden score: {:.4} of the waves 1 to 47 win", winning);
    let points: Vec<(f64, bool)> = FITTED
        .flat_map(|start| {
            let wins = Measure::WithoutTaste.of(&sets.census[&start]);
            standard(&sets.lengths[&start][..FREQUENCIES - 1]).into_iter().zip(wins.iter().map(|&win| win > 0.0))
        })
        .collect();
    let [constant, slope] = score::line(&points);
    let by_line = slope * slope / (1.0 + slope * slope);
    println!(
        "  P(win) = Phi({constant:.3} + {slope:.3} z), z the power in standard deviations: the powers are {by_line:.3} of the score"
    );
    for bin in 0..12 {
        let inside: Vec<&(f64, bool)> = points.iter().filter(|(place, _)| Rule::bin(*place) == bin).collect();
        let count = inside.len() as f64;
        let place = inside.iter().map(|(place, _)| place).sum::<f64>() / count;
        let seen = inside.iter().filter(|(_, wins)| *wins).count() as f64 / count;
        let foretold =
            inside.iter().map(|(place, _)| 1.0 - score::above(constant + slope * place)).sum::<f64>() / count;
        println!("  z {place:+.2}: {count} waves, {:.1}% win, {:.1}% by the line", 100.0 * seen, 100.0 * foretold);
    }
    let same = |start: u32| start;
    let list = |first: &Set, second: &Set, partner: fn(u32) -> u32| -> Vec<f64> {
        pairs(first, second, partner, Measure::WithoutTaste).0.into_values().collect()
    };
    let far = |start: u32| start + STRANGER;
    let both = |first: Vec<f64>, second: Vec<f64>| -> Vec<f64> {
        first.iter().zip(&second).map(|(first, second)| (first + second) / 2.0).collect()
    };
    let start = list(sets.plain, sets.order, same);
    let powers = both(list(sets.powers, sets.plain, same), list(sets.mixed, sets.order, same));
    let fit = list(sets.fit, sets.plain, same);
    println!(
        "  whole table: overlaps and shares of the score, the powers from both the powers' and the table's networks"
    );
    for (name, values) in [("the start", &start), ("the powers", &powers), ("the fit", &fit)] {
        println!("    {name}: {}, share {}", shown(values), resampled(&[values], |means| scale.shared(means[0])));
    }
    let rest = |means: &[f64]| scale.shared(means[0]) - scale.shared(means[1]);
    let forecast = |means: &[f64]| score::overlap(rest(means), winning);
    println!(
        "    start less powers: share {}, overlap {}",
        resampled(&[&start, &powers], rest),
        resampled(&[&start, &powers], forecast)
    );
    println!(
        "    start less powers less fit: share {}",
        resampled(&[&start, &powers, &fit], |means| rest(means) - scale.shared(means[2]))
    );
    let start = list(sets.half, sets.census, same);
    let table = list(sets.half_table, sets.census, same);
    let transplanted = list(sets.transplanted, sets.census, same);
    println!("  half");
    for (name, values) in [("the start", &start), ("the table", &table), ("the powers", &transplanted)] {
        println!("    {name}: {}, share {}", shown(values), resampled(&[values], |means| scale.shared(means[0])));
    }
    println!(
        "    start less table: share {}, overlap {}",
        resampled(&[&start, &table], rest),
        resampled(&[&start, &table], forecast)
    );
    println!(
        "    start less the line's powers: overlap {:.3}",
        score::overlap(scale.shared(mean(&start)) - by_line, winning)
    );
    if !half_fit.is_empty() {
        let fit = list(half_fit, sets.census, same);
        println!("    the fit: {}, share {}", shown(&fit), resampled(&[&fit], |means| scale.shared(means[0])));
        println!("    the fit, other starts: {:.3}", pairs(half_fit, sets.census, same, Measure::WithoutTaste).1);
        println!("    the stranger's powers: {}", shown(&list(half_fit, sets.census, far)));
        println!(
            "    start less table less fit: overlaps {}, shares {}",
            resampled(&[&start, &table, &fit], |means| means[0] - means[1] - means[2]),
            resampled(&[&start, &table, &fit], |means| rest(means) - scale.shared(means[2]))
        );
    }
    let start = scale.shared(mean(&start));
    // Without its powers a score has the variance `1 - by_line`.
    let left = (1.0 - by_line).sqrt();
    println!("  all 47 powers made equal or shuffled (`equations`), half and batches of the untouched network");
    for (name, first, second, forecast) in [
        ("untouched and original", sets.untouched, sets.census, start),
        ("equal and untouched", sets.equal, sets.untouched, left),
        ("equal and original", sets.equal, sets.census, (start - by_line) / left),
        ("shuffled and original", sets.shuffled, sets.census, start - by_line),
        ("shuffled and untouched", sets.shuffled, sets.untouched, 1.0 - by_line),
        ("shuffled and equal", sets.shuffled, sets.equal, left),
    ] {
        let values = list(first, second, same);
        println!(
            "    {name}: {} of {}, forecast {:.3}",
            shown(&values),
            values.len(),
            score::overlap(forecast, winning)
        );
    }
}

/// `causes swap FOLDER`: the tables of `waves/swap.md`, from `all.csv` and `powers.csv` (`causes read`),
/// `whole-table-order.csv` (the rows of that label in the track `causes`), and from `waves` for the networks of
/// `runs/race/seeds` (`census.csv`) and of the review (`review-table.csv`, `review-power.csv`), and of the arms of `equations`
/// (`equal.csv`, `untouched.csv`, `shuffled.csv`).
pub fn compare(folder: &Path) -> Result<()> {
    let mut all = BTreeMap::new();
    for file in ["all.csv", "powers.csv", "whole-table-order.csv"] {
        all.extend(outcomes(&std::fs::read_to_string(folder.join(file))?)?);
    }
    // By the seed of the table, `less` a constant; of each run its last checkpoint.
    let runs = |label: &str, less: u32| -> Set {
        let last = all.iter().filter(|((name, _), _)| name == label).next_back();
        last.into_iter().flat_map(|(_, runs)| runs).map(|(causes, run)| (causes[0] - less, run.clone())).collect()
    };
    let (half, half_mixed) = (runs("half-plain", 0), runs("half-mixed", 0));
    let (plain, mixed) = (runs("all-plain", 0), runs("all-mixed", 0));
    let (powers, fit) = (runs("all-powers", STRANGER), runs("all-fit", 0));
    let mut order = runs("whole-table-order", 0);
    order.extend(runs("all-order", 0));
    for (name, set) in [
        ("half", &half),
        ("half mixed", &half_mixed),
        ("all", &plain),
        ("all mixed", &mixed),
        ("order", &order),
        ("powers", &powers),
        ("fit", &fit),
    ] {
        if !set.keys().copied().eq(RING) {
            return Err(format!("the ring of starts is not complete: {name}").into());
        }
        let winners: Vec<f64> = set.values().map(|run| run.wins.iter().sum()).collect();
        println!("{name}: {} winners a network", shown(&winners));
    }
    let census = by_seed(&folder.join("census.csv"))?;
    let (table, transplanted) =
        (by_seed(&folder.join("review-table.csv"))?, by_seed(&folder.join("review-power.csv"))?);
    let lengths: BTreeMap<u32, Vec<f64>> = census.keys().map(|&start| (start, lengths(start))).collect();

    let whole = |start: u32| start;
    let next = |start: u32| start + 1;
    let far = |start: u32| start + STRANGER;
    let joined = |first: &Set, second: &Set| -> Set { first.clone().into_iter().chain(second.clone()).collect() };
    let last_out = |set: &Set| -> Set { set.clone().into_iter().filter(|(start, _)| start != RING.end()).collect() };
    let rows: [(&str, &Set, &Set, fn(u32) -> u32); 16] = [
        ("half: the start", &half, &census, whole),
        ("half: the table, batches and half too", &half_mixed, &half, whole),
        ("half: the table, 52 tables", &joined(&half_mixed, &table), &census, whole),
        ("half: the matrices, 51 starts", &joined(&last_out(&half_mixed), &table), &census, next),
        ("half: the powers, 28 tables of the review", &transplanted, &census, whole),
        ("half: the whole table, the same 28", &table, &census, whole),
        ("half: the directions, the same 28", &transplanted, &census, far),
        ("whole: the start", &plain, &order, whole),
        ("whole: the table", &mixed, &order, whole),
        ("whole: the table, batches too", &mixed, &plain, whole),
        ("whole: the matrices", &mixed, &order, after),
        ("whole: the powers", &powers, &plain, whole),
        ("whole: the directions", &fit, &mixed, whole),
        ("whole: powers and matrices", &powers, &mixed, whole),
        ("whole: directions and matrices", &fit, &plain, whole),
        ("whole, half: the powers of the stranger", &fit, &census, far),
    ];
    println!("\nshared | pairs | winners (others) | winners without 48 (others) | strengths without 48 (others)");
    for (name, first, second, partner) in rows {
        let cells = MEASURES.map(|measure| {
            let (own, others) = pairs(first, second, partner, measure);
            (own.len(), format!("{} ({others:.3})", shown(&own.into_values().collect::<Vec<f64>>())))
        });
        println!("{name} | {} | {} | {} | {}", cells[0].0, cells[0].1, cells[1].1, cells[2].1);
    }

    println!("\nthe parts of the start on the whole table, each start's own differences");
    for measure in MEASURES {
        let list = |first: &Set, second: &Set, partner: fn(u32) -> u32| -> Vec<f64> {
            pairs(first, second, partner, measure).0.into_values().collect()
        };
        let [start, table, power, direction, matrix, power_matrix, direction_matrix] = [
            list(&plain, &order, whole),
            list(&mixed, &order, whole),
            list(&powers, &plain, whole),
            list(&fit, &mixed, whole),
            list(&mixed, &order, after),
            list(&powers, &mixed, whole),
            list(&fit, &plain, whole),
        ];
        let part = |value: &dyn Fn(usize) -> f64| shown(&(0..start.len()).map(value).collect::<Vec<f64>>());
        println!("{measure:?}");
        println!("  powers alone {}", shown(&power));
        println!("  directions alone {}", shown(&direction));
        println!("  matrices alone {}", shown(&matrix));
        println!("  powers with directions {}", part(&|i| table[i] - power[i] - direction[i]));
        println!("  powers with matrices {}", part(&|i| power_matrix[i] - power[i] - matrix[i]));
        println!("  directions with matrices {}", part(&|i| direction_matrix[i] - direction[i] - matrix[i]));
        let three = |i: usize| {
            start[i] - table[i] - power_matrix[i] - direction_matrix[i] + power[i] + direction[i] + matrix[i]
        };
        println!("  all three {}", part(&three));
        println!("  the start {}", shown(&start));
        println!("  start less table {}", part(&|i| start[i] - table[i]));
        println!("  table less powers {}", part(&|i| table[i] - power[i]));
    }

    println!("\nthe rule from the powers to the outcome, fitted on {} networks", FITTED.count());
    for measure in [Measure::WithoutTaste, Measure::Strengths] {
        let rule = Rule::fit(&lengths, &census, measure);
        println!("{measure:?}: mean outcome by bins {:.2?}", rule.0);
        let sets: [(&str, &Set, u32); 7] = [
            ("census 1001 to 1052", &COMPARED.map(|start| (start, census[&start].clone())).collect(), 0),
            ("whole table, plain", &plain, 0),
            ("whole table, mixed", &mixed, 0),
            ("whole table, the powers' network", &powers, 0),
            ("whole table, the fit's network, by the stranger's powers", &fit, STRANGER),
            ("whole table, the fit's network, by its directions' first powers", &fit, 0),
            ("half, the review's transplants", &transplanted, 0),
        ];
        for (name, set, shift) in sets {
            let values: Vec<f64> = set
                .iter()
                .map(|(start, run)| explained(&rule.guess(&lengths[&(start + shift)]), measure.of(run)))
                .collect();
            println!("  explained in {name}: {} of {} networks", shown(&values), values.len());
        }
        let shares: [(&str, &Set, &Set); 5] = [
            ("the table, half, 52 tables", &joined(&half_mixed, &table), &census),
            ("the table, whole table", &mixed, &order),
            (
                "the table, both",
                &joined(&mixed, &table),
                &joined(
                    &order,
                    &census
                        .iter()
                        .filter(|(start, _)| !RING.contains(start))
                        .map(|(start, run)| (*start, run.clone()))
                        .collect(),
                ),
            ),
            ("the start, half", &half, &census),
            ("the start, whole table", &plain, &order),
        ];
        for (name, first, second) in shares {
            let values: Vec<f64> = first
                .iter()
                .map(|(start, run)| {
                    remainder(&rule.guess(&lengths[start]), measure.of(run), measure.of(&second[start]))
                })
                .collect();
            println!("  left beside the rule in {name}: {} of {}", shown(&values), values.len());
        }
    }

    hidden_score(
        &Compared {
            lengths: &lengths,
            census: &census,
            half: &half,
            half_table: &joined(&half_mixed, &table),
            transplanted: &transplanted,
            plain: &plain,
            mixed: &mixed,
            order: &order,
            powers: &powers,
            fit: &fit,
            equal: &by_seed(&folder.join("equal.csv"))?,
            untouched: &by_seed(&folder.join("untouched.csv"))?,
            shuffled: &by_seed(&folder.join("shuffled.csv"))?,
        },
        &runs("half-fit", 0),
    );

    println!("\nas many waves of the greatest power as there are winners");
    let pick = |set: &Set| -> Vec<f64> { set.iter().map(|(start, run)| foretold(&lengths[start], run)).collect() };
    println!("  census: {} of {}", shown(&pick(&census)), census.len());
    for (name, first, second) in [("half", &half, &half_mixed), ("whole table", &plain, &mixed)] {
        let (plain, mixed) = (pick(first), pick(second));
        let both: Vec<f64> = plain.iter().zip(&mixed).map(|(first, second)| (first + second) / 2.0).collect();
        let difference: Vec<f64> = plain.iter().zip(&mixed).map(|(first, second)| first - second).collect();
        println!(
            "  {name}: plain {}, mixed {}, both {}, plain less mixed {}",
            shown(&plain),
            shown(&mixed),
            shown(&both),
            shown(&difference)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_table_meets_its_own_matrices_and_the_next() {
        let jobs = jobs();
        let folders: BTreeSet<PathBuf> = jobs.iter().map(|job| job.folder(Path::new("out"))).collect();
        assert_eq!((jobs.len(), folders.len()), (96, 96));
        for start in RING {
            let mixed: Vec<&Job> =
                jobs.iter().filter(|job| job.label == "all-mixed" && job.parts[0] == start).collect();
            assert_eq!((mixed.len(), mixed[0].parts), (1, [start, after(start), after(start)]));
        }
    }

    #[test]
    fn powers_and_directions_come_from_two_starts() {
        let jobs = power_jobs();
        let folders: BTreeSet<PathBuf> = jobs.iter().map(|job| job.folder(Path::new("out"))).collect();
        assert_eq!((jobs.len(), folders.len()), (64, 64));
        for job in jobs {
            let [table, up, down] = job.parts;
            assert_eq!(up, down);
            match job.label.as_str() {
                "all-order" => assert!(job.powers.is_none() && table == up && !STARTS.contains(&table)),
                "all-powers" => assert!(job.powers == Some(table - STRANGER) && up == after(table - STRANGER)),
                _ => assert!(job.powers == Some(table + STRANGER) && table == up),
            }
        }
    }

    /// The table gets the powers of another one, every wave keeps its direction, and the matrices and the row
    /// of 0 stay as they were.
    #[test]
    fn powers_move_and_directions_stay() {
        let (giver, taker) = (data::initial(1001, 128, 1, 128), data::initial(1002, 128, 1, 128));
        let target = row_powers(&giver);
        let made = with_powers(taker.clone(), &target);
        for (power, target) in row_powers(&made).iter().zip(&target) {
            assert!((power / target - 1.0).abs() < 1e-5, "{power} {target}");
        }
        assert_eq!(made[P * 128..], taker[P * 128..]);
        assert_eq!(made[..128], taker[..128]);
        let wave = |params: &[f32], frequency: usize| -> Vec<f64> {
            Spectrum::of(&rows(params, false)).table(|other| (f64::from(u8::from(other == frequency)), 0))[1..].concat()
        };
        for frequency in [1, 20, 48] {
            let (made, taken) = (wave(&made, frequency), wave(&taker, frequency));
            assert!((correlation(&made, &taken) - 1.0).abs() < 1e-6, "{frequency}");
        }
    }

    /// A rule fitted on outcomes that the powers decide foretells them, and leaves nothing in common.
    #[test]
    fn the_rule_finds_what_the_powers_decide() {
        let mut random = Random(5);
        let (mut lengths, mut census) = (BTreeMap::new(), Set::new());
        for start in FITTED {
            let power: Vec<f64> = (0..FREQUENCIES).map(|_| random.unit()).collect();
            let wins: Vec<f64> = power.iter().map(|&power| f64::from(u8::from(power > 0.8))).collect();
            census.insert(start, Outcome { shares: wins.clone(), drives: wins.clone(), sizes: wins.clone(), wins });
            lengths.insert(start, power);
        }
        let rule = Rule::fit(&lengths, &census, Measure::WithoutTaste);
        let start = *FITTED.start();
        let (guess, outcome) = (rule.guess(&lengths[&start]), Measure::WithoutTaste.of(&census[&start]));
        assert!(explained(&guess, outcome) > 0.8, "{}", explained(&guess, outcome));
        assert!(remainder(&guess, outcome, outcome) < 0.2);
    }

    /// Lengths that rank the winners first foretell them fully, those that rank them last not at all.
    #[test]
    fn the_longest_waves_are_picked() {
        let wins: Vec<f64> = (0..FREQUENCIES).map(|place| f64::from(u8::from(place < 6))).collect();
        let outcome = Outcome { shares: wins.clone(), drives: wins.clone(), sizes: wins.clone(), wins };
        let falling: Vec<f64> = (0..FREQUENCIES).map(|place| 1.0 / (1.0 + place as f64)).collect();
        let rising: Vec<f64> = (0..FREQUENCIES).map(|place| 1.0 + place as f64).collect();
        assert!((foretold(&falling, &outcome) - 1.0).abs() < 1e-12);
        assert!((foretold(&rising, &outcome) + 1.0 / 7.0).abs() < 1e-12);
    }
}
