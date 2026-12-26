//! An intervention on the sums `k1 ± k2 ± k3 = 0`: three starts that differ only in which waves of the number
//! table are doubled (`waves/census.md`, "Planted sums").

use super::*;

/// One arm: its name, the six waves it doubles, and the waves whose coefficients it exchanges first, so that the
/// three arms double the same six random coefficients.
pub struct Arm {
    pub name: &'static str,
    pub waves: [usize; 6],
    pub exchanged: &'static [(usize, usize)],
}

/// Three waves of gcd 1 and three of gcd 2 each. The first two hold three sums each; the least gap of the first is
/// 0.200, that of the other two is 0.317. An exchange within a class leaves the law of the Gaussian rows as it is, and
/// by the power maps one planted wave of a class is as good as another: the arms differ in their arithmetic alone.
pub const ARMS: [Arm; 3] = [
    Arm { name: "sums-narrow", waves: [5, 17, 29, 22, 34, 46], exchanged: &[] },
    Arm { name: "sums-wide", waves: [5, 17, 19, 22, 2, 14], exchanged: &[(29, 19), (34, 2), (46, 14)] },
    Arm { name: "free", waves: [5, 17, 29, 26, 2, 14], exchanged: &[(22, 26), (34, 2), (46, 14)] },
];

/// The weights `params` with the arm's coefficients exchanged and its six waves doubled in the number table.
pub fn plant(params: &[f32], shape: Shape, arm: &Arm) -> Vec<f32> {
    let (_, log) = discrete_log();
    let mut planted = params.to_vec();
    let source = |frequency: usize| {
        let pair = arm.exchanged.iter().find(|pair| pair.0 == frequency || pair.1 == frequency);
        pair.map_or(frequency, |pair| pair.0 + pair.1 - frequency)
    };
    let mut touched: Vec<usize> = arm.exchanged.iter().flat_map(|pair| [pair.0, pair.1]).chain(arm.waves).collect();
    touched.sort_unstable();
    touched.dedup();
    let angle = |frequency: usize, number: usize| TAU * (frequency * log[number] % ORDER) as f64 / ORDER as f64;
    for channel in 0..shape.width {
        let value = |number: usize| f64::from(params[number * shape.width + channel]);
        let coefficients = |frequency: usize| {
            (1..P).fold((0.0, 0.0), |sum, number| {
                let turn = angle(frequency, number);
                (sum.0 + value(number) * turn.cos() / 48.0, sum.1 + value(number) * turn.sin() / 48.0)
            })
        };
        let changes: Vec<(usize, (f64, f64))> = touched
            .iter()
            .map(|&frequency| {
                let (old, new) = (coefficients(frequency), coefficients(source(frequency)));
                let gain = if arm.waves.contains(&frequency) { 2.0 } else { 1.0 };
                (frequency, (gain * new.0 - old.0, gain * new.1 - old.1))
            })
            .collect();
        for number in 1..P {
            let change = |&(frequency, (even, odd)): &(usize, (f64, f64))| {
                let turn = angle(frequency, number);
                even * turn.cos() + odd * turn.sin()
            };
            planted[number * shape.width + channel] = (value(number) + changes.iter().map(change).sum::<f64>()) as f32;
        }
    }
    planted
}

/// Writes `DIR/ARM-SEED.bin` for every arm: the start of `train --start`, with fresh moments.
pub fn write_starts(shape: Shape, folder: &std::path::Path, seeds: &[u32]) -> Result<()> {
    std::fs::create_dir_all(folder)?;
    for &seed in seeds {
        let first = crate::data::initial(seed, shape.width, shape.depth, shape.hidden);
        for arm in &ARMS {
            let params = plant(&first, shape, arm);
            let zeros = vec![0.0; params.len()];
            let state = State { params, moments: zeros.clone(), variances: zeros, maxima: Vec::new(), step: 0 };
            state.save(&folder.join(format!("{}-{seed}.bin", arm.name)))?;
        }
    }
    Ok(())
}

/// Two-sided p of the mean of `differences` under free signs.
fn flipped(differences: &[f64], random: &mut Random) -> f64 {
    let seen = differences.iter().sum::<f64>().abs() - 1e-9;
    let draws = 200_000;
    let beyond = (0..draws)
        .filter(|_| {
            let signs = random.next();
            let flip = |(place, value): (usize, &f64)| if signs >> (place % 64) & 1 == 1 { *value } else { -*value };
            differences.iter().enumerate().map(flip).sum::<f64>().abs() >= seen
        })
        .count();
    (beyond + 1) as f64 / f64::from(draws + 1)
}

/// The median, of two middle values their mean.
fn middle(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.0
}

/// What the networks of one arm did, by seed.
struct Outcome {
    /// The planted waves that hold 5% of the units' strength at the epochs `READ`.
    held: [Vec<bool>; 3],
    strangers: f64,
    /// The share of the units' strength that the planted waves hold at the last epoch.
    share: f64,
    /// The heights of the planted waves in the mean logits at the last epoch.
    heights: Vec<f64>,
    /// The planted waves with 5% of the summed heights at the last epoch, in the network and after the flow.
    high: [Vec<bool>; 2],
    /// The first epoch with 90% of the held-out cells right; one past the last if there is none.
    learned: f64,
    right: f64,
}

/// The epochs at which the planted waves are counted.
const READ: [usize; 3] = [100, 150, 300];

fn outcomes(folder: &std::path::Path, arm: &Arm) -> Result<BTreeMap<u32, Outcome>> {
    let file = |name: String| folder.join(name).to_string_lossy().into_owned();
    let pulls = read_pulls(&file(format!("{}-pull.csv", arm.name)))?;
    let curves = read_curves(&file(format!("{}/bounded-6-w128-d1-h128-curves.csv", arm.name)))?;
    let plain: Vec<usize> = (1..=FREQUENCIES).collect();
    let mut all = BTreeMap::new();
    for (&seed, curve) in &curves {
        let at = |epoch: usize| pulls.get(&(seed, epoch)).ok_or("a planted network lacks an epoch");
        let planted = |holds: &dyn Fn(usize) -> bool| arm.waves.iter().map(|&k| holds(k)).collect::<Vec<bool>>();
        let mut held = [const { Vec::new() }; 3];
        for (held, epoch) in held.iter_mut().zip(READ) {
            let pulls = at(epoch)?;
            *held = planted(&|k| pulls[k - 1].strength >= 0.05);
        }
        let heights = |epoch: usize| -> Result<Vec<f64>> { Ok(at(epoch)?.iter().map(|pull| pull.height).collect()) };
        let (start, end) = (heights(READ[0])?, heights(READ[2])?);
        let total: f64 = end.iter().map(|height| height.max(0.0)).sum();
        let grown = grown(&start, total, &plain);
        let last = at(READ[2])?;
        let strangers = (1..=FREQUENCIES).filter(|k| !arm.waves.contains(k) && last[k - 1].strength >= 0.05).count();
        all.insert(
            seed,
            Outcome {
                held,
                strangers: strangers as f64,
                heights: arm.waves.iter().map(|&k| end[k - 1]).collect(),
                share: arm.waves.iter().map(|&k| last[k - 1].strength).sum(),
                high: [&end, &grown].map(|heights| planted(&|k| heights[k - 1] >= 0.05 * total)),
                learned: crossing(curve, 0.9).unwrap_or(curve.len() + 1) as f64,
                right: curve.last().ok_or("an empty curve")?.1 as f64,
            },
        );
    }
    Ok(all)
}

/// The three arms side by side, and their differences seed by seed. `folder` holds for each arm `ARM/` as `train` wrote
/// it and `ARM-pull.csv` of `census pressure`.
pub fn report(folder: &str) -> Result<String> {
    let folder = std::path::Path::new(folder);
    let arms: Vec<BTreeMap<u32, Outcome>> = ARMS.iter().map(|arm| outcomes(folder, arm)).collect::<Result<_>>()?;
    let mut random = Random(0x706c616e74);
    let mut text = String::new();
    let count = |planted: &[bool]| planted.iter().filter(|&&won| won).count() as f64;
    type Read<'a> = (&'a str, &'a dyn Fn(&Outcome) -> f64);
    let reads: [Read; 10] = [
        ("planted winners at 100", &|outcome| count(&outcome.held[0])),
        ("planted winners at 150", &|outcome| count(&outcome.held[1])),
        ("planted winners at 300", &|outcome| count(&outcome.held[2])),
        ("of these gcd 1", &|outcome| count(&outcome.held[2][..3])),
        ("of these gcd 2", &|outcome| count(&outcome.held[2][3..])),
        ("other winners at 300", &|outcome| outcome.strangers),
        ("share of the strength in planted waves at 300", &|outcome| outcome.share),
        ("planted waves with 5% of the heights at 300", &|outcome| count(&outcome.high[0])),
        ("the same after the flow from 100", &|outcome| count(&outcome.high[1])),
        ("first epoch with 90% held out", &|outcome| outcome.learned),
    ];
    let right: Read = ("held-out cells right at the end", &|outcome| outcome.right);
    writeln!(text, "arm  networks  what: mean, median (10% to 90%)")?;
    for (arm, outcomes) in ARMS.iter().zip(&arms) {
        for (name, read) in reads.iter().chain([&right]) {
            let values: Vec<f64> = outcomes.values().map(read).collect();
            writeln!(text, "{}  {}  {name}: {:.2}, {}", arm.name, values.len(), mean(&values), spread(&values))?;
        }
        let waves: Vec<String> = arm
            .waves
            .iter()
            .enumerate()
            .map(|(place, k)| format!("{k}: {}", outcomes.values().filter(|outcome| outcome.held[2][place]).count()))
            .collect();
        writeln!(text, "{}  wins at 300 by wave  {}", arm.name, waves.join(", "))?;
        // The pull of one softmax on each of the six, all equally high, beside the heights they reached.
        let pulls = checks::even_pulls(&arm.waves, 1.0);
        let height = |place: usize| mean(&outcomes.values().map(|outcome| outcome.heights[place]).collect::<Vec<_>>());
        let beside: Vec<String> =
            (0..6).map(|place| format!("{}: {:.3} {:.2}", arm.waves[place], pulls[place], height(place))).collect();
        writeln!(text, "{}  pull on equal waves of height 1, mean height at 300  {}", arm.name, beside.join(", "))?;
        let within: Vec<f64> =
            outcomes.values().map(|outcome| correlation(&ranks(&pulls), &ranks(&outcome.heights))).collect();
        writeln!(text, "{}  their rank correlation within a network: {}", arm.name, spread(&within))?;
    }
    writeln!(
        text,
        "\ndifference seed by seed: mean (standard error), median, networks below / alike / above, p of free signs"
    )?;
    for (one, two) in [(0, 2), (1, 2), (0, 1)] {
        for (name, read) in reads.iter().chain([&right]) {
            let differences: Vec<f64> = arms[one]
                .iter()
                .filter_map(|(seed, outcome)| Some(read(outcome) - read(arms[two].get(seed)?)))
                .collect();
            let side = |sign: f64| differences.iter().filter(|&&value| value * sign > 0.0).count();
            let (below, above) = (side(-1.0), side(1.0));
            writeln!(
                text,
                "{} less {}  {name}: {:+.2} ({:.2}), {:+.1}, {below} / {} / {above}, p {:.5}",
                ARMS[one].name,
                ARMS[two].name,
                mean(&differences),
                deviation(&differences) / (differences.len() as f64).sqrt(),
                middle(&differences),
                differences.len() - below - above,
                flipped(&differences, &mut random)
            )?;
        }
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explain::Spectrum;

    #[test]
    fn the_middle_of_an_even_count_lies_between() {
        assert_eq!([middle(&[4.0, 1.0, 3.0]), middle(&[4.0, 1.0, 3.0, 2.0])], [3.0, 2.5]);
    }

    /// The arms are what the notes say: sums, least gaps, and a class for a class.
    #[test]
    fn the_arms_differ_in_their_sums_and_gaps() {
        let read = |arm: &Arm| {
            let set = Set::of(arm.waves);
            (triples(set).iter().filter(|triple| triple.1).count(), (even_gap(set) * 1000.0).round() as usize)
        };
        assert_eq!(ARMS.each_ref().map(read), [(3, 200), (3, 317), (0, 317)]);
        for arm in &ARMS {
            for (place, &wave) in arm.waves.iter().enumerate() {
                assert_eq!(greatest_common_divisor(wave, ORDER), if place < 3 { 1 } else { 2 });
            }
            for &(left, right) in arm.exchanged {
                assert_eq!(greatest_common_divisor(left, ORDER), greatest_common_divisor(right, ORDER));
            }
        }
    }

    /// Every arm doubles the same six coefficients, moves the others whole and leaves the units alone.
    #[test]
    fn the_arms_share_their_coefficients() {
        let shape = Shape::new(12, 1, 16);
        let first = crate::data::initial(11, 12, 1, 16);
        let power = |params: &[f32], frequency: usize| -> f64 {
            let rows = (0..P).map(|x| params[x * 12..][..12].iter().map(|&v| f64::from(v)).collect()).collect();
            let shares = Spectrum::of(&rows).shares();
            let total: f64 = params[12..P * 12].iter().map(|&v| f64::from(v).powi(2)).sum();
            shares[frequency] * total
        };
        let before: Vec<f64> = [5, 17, 29, 22, 34, 46].iter().map(|&k| power(&first, k)).collect();
        for arm in &ARMS {
            let planted = plant(&first, shape, arm);
            assert_eq!(planted[P * 12..], first[P * 12..]);
            assert_eq!(planted[..12], first[..12]);
            for (&wave, old) in arm.waves.iter().zip(&before) {
                assert!((power(&planted, wave) / old - 4.0).abs() < 1e-4, "{} {wave}", arm.name);
            }
            assert!((power(&planted, 7) / power(&first, 7) - 1.0).abs() < 1e-4);
        }
    }
}
