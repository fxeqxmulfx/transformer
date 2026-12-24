//! How well readings of the first weights foretell the winners, and how far a changed network keeps them:
//! with means and errors, against the row power, against the matrices of other seeds, against a reference.

use super::{
    Complex, FREQUENCIES, HIDDEN, MAIN_SHARE, Network, REAL, Recipe, TABLE, ThreeWaves, WIDTH, conjugate, data, hits,
    least, main_waves, median, order, power, powers_of, ranking, recipes, rows_of, small_race, spread, times,
    unit_waves,
};
use std::fmt::Write;

/// One number for each frequency, under a name.
pub type Reading = (&'static str, Vec<f64>);

/// The steps of the race of small logits before it is read, fixed before any was compared with a winner.
const RACE_STEPS: usize = 100;

/// Mean and its standard error.
pub fn mean(values: &[f64]) -> String {
    let values: Vec<f64> = values.iter().copied().filter(|value| value.is_finite()).collect();
    if values.is_empty() {
        return "-".into();
    }
    let count = values.len() as f64;
    let middle = values.iter().sum::<f64>() / count;
    let squares: f64 = values.iter().map(|value| (value - middle).powi(2)).sum();
    format!("{middle:.3} ± {:.3}", (squares / (count - 1.0).max(1.0) / count).sqrt())
}

pub fn correlation(one: &[f64], two: &[f64]) -> f64 {
    let middle = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let (first, second) = (middle(one), middle(two));
    let sum = |left: &[f64], left_middle: f64, right: &[f64], right_middle: f64| {
        left.iter().zip(right).map(|(x, y)| (x - left_middle) * (y - right_middle)).sum::<f64>()
    };
    sum(one, first, two, second) / (sum(one, first, one, first) * sum(two, second, two, second)).sqrt()
}

/// One over the sum of the squared shares: as many waves as this, equally strong, would be as spread.
pub fn effective_number(shares: &[f64]) -> f64 {
    shares.iter().map(|share| share * share).sum::<f64>().recip()
}

/// How many units have their least time on each wave, a tie between counts going to the earlier one.
fn counts(times: &[Vec<f64>]) -> Vec<f64> {
    let mut counts = vec![0.0; FREQUENCIES];
    times.iter().for_each(|unit| counts[least(unit)] += 1.0);
    for (place, count) in counts.iter_mut().enumerate() {
        *count += 1e-3 / (1.0 + times.iter().map(|unit| unit[place]).fold(f64::INFINITY, f64::min));
    }
    counts
}

/// The waves of the units once the answer `a` is cancelled (`waves/ideal.md`, equation 5): the odd half of the
/// activation lets `û − ŵ` grow and `û + ŵ` die, so `û* = −ŵ* = (û − ŵ)/√2`, and `v̂` stays.
fn cancelled(&[read, divide, write]: &[Complex; 3]) -> [Complex; 3] {
    let half = 0.5_f64.sqrt();
    let mode = (half * (read.0 - write.0), half * (read.1 - write.1));
    [mode, divide, (-mode.0, -mode.1)]
}

/// What tied weights say of each frequency by formulas alone. `û`, `v̂` and `ŵ` carry the length of `R_k`, a blow-up
/// time one over it, so the readings "without row power" have it divided out. "Cancelled" ones start from equation (5).
pub fn readings(weights: &[f32]) -> Vec<Reading> {
    let network = Network { recipe: REAL, weights: weights.to_vec(), write_scale: 1.0 };
    let powers = powers_of(&rows_of(&weights[..TABLE], true).0);
    let waves = unit_waves(&network.functions());
    let after: Vec<Vec<[Complex; 3]>> = waves.iter().map(|units| units.iter().map(cancelled).collect()).collect();
    let by_power = |values: Vec<f64>, factor: fn(f64) -> f64| -> Vec<f64> {
        values.iter().zip(&powers).map(|(value, power)| value * factor(*power)).collect()
    };
    let sum = |waves: &[Vec<[Complex; 3]>], of_unit: fn(&[Complex; 3]) -> f64| -> Vec<f64> {
        waves.iter().map(|units| units.iter().map(of_unit).sum()).collect()
    };
    let drive = |waves: &[Vec<[Complex; 3]>]| {
        sum(waves, |&[read, divide, write]| times(read, conjugate(times(divide, write))).0)
    };
    let pairs = |waves: &[Vec<[Complex; 3]>]| {
        sum(waves, |waves| {
            let [read, divide, write] = waves.map(power);
            divide * write + read * write + read * divide
        })
    };
    let blow_ups = |waves: &[Vec<[Complex; 3]>], factor: fn(f64) -> f64| {
        let time = |unit: usize, place: usize| {
            let [read, divide, write] = waves[place][unit];
            ThreeWaves::new(read, divide, write).time(f64::INFINITY, 1.0) * factor(powers[place])
        };
        let of_unit = |unit: usize| (0..FREQUENCIES).map(|place| time(unit, place)).collect();
        counts(&(0..HIDDEN).map(of_unit).collect::<Vec<Vec<f64>>>())
    };
    vec![
        ("row power", powers.clone()),
        ("drive", drive(&waves)),
        ("S", by_power(pairs(&waves), |power| power)),
        ("S without row power", by_power(pairs(&waves), |power| power.powi(-2))),
        ("units by T", blow_ups(&waves, |_| 1.0)),
        ("units by T, tied rate", blow_ups(&waves, f64::recip)),
        ("units by T, tied rate and rows' motion", blow_ups(&waves, |power| (power + 4.0 / 3.0).recip())),
        ("units by T without row power", blow_ups(&waves, f64::sqrt)),
        (
            "minus self copy, without row power",
            by_power(sum(&waves, |&[read, _, write]| -times(read, conjugate(write)).0), f64::recip),
        ),
        ("cancelled drive", drive(&after)),
        ("cancelled S", by_power(pairs(&after), |power| power)),
        ("cancelled S without row power", by_power(pairs(&after), |power| power.powi(-2))),
        ("units by cancelled T, tied rate", blow_ups(&after, f64::recip)),
        ("units by cancelled T without row power", blow_ups(&after, f64::sqrt)),
    ]
}

/// The readings of the first weights of `start` and, if asked for, the three slow races of small logits from them.
fn scores(seed: u32, start: Recipe, races: bool) -> Vec<Reading> {
    let weights = Network::new(seed, start).weights;
    if !races {
        return readings(&weights);
    }
    let race = |normalized: bool, adam: bool| small_race(&weights, normalized, adam, RACE_STEPS);
    let mut all = readings(&weights);
    all.push(("race", race(false, false)));
    all.push(("race, rows normalized", race(true, false)));
    all.push(("race, normalized, Adam", race(true, true)));
    all
}

/// The same table with `Up` and `Down` of three other seeds of 1001 to 1200: what a reading owes to the table alone.
fn foreign(seed: u32, start: Recipe) -> Vec<Vec<Reading>> {
    let own = Network::new(seed, start).weights;
    let other = |shift: u32| {
        let mut weights = own.clone();
        let other = data::initial(1001 + (seed - 1001 + shift) % 200, WIDTH, 1, HIDDEN);
        weights[TABLE..].copy_from_slice(&other[TABLE..]);
        readings(&weights)
    };
    [37, 71, 113].map(other).to_vec()
}

/// A trained network: the name of its recipe, its seed, the shares of the 48 waves.
pub type Trained = (String, u32, Vec<f64>);

pub fn parse(text: &str) -> Vec<Trained> {
    let line = |line: &str| {
        let fields: Vec<&str> = line.split(',').collect();
        (fields[0].into(), fields[1].parse().unwrap(), fields[4..].iter().map(|field| field.parse().unwrap()).collect())
    };
    text.lines().filter(|line| !line.is_empty()).map(line).collect()
}

/// Reads lines of `ladder`: for each recipe, how well each score of the first weights ranks its own winners,
/// how many waves it keeps, and how many of the winners of `reference` from the same first weights are its own.
pub fn judge(text: &str, reference: &str, scored: bool, races: bool) -> String {
    let mut networks: Vec<Trained> = Vec::new();
    for network in parse(text) {
        if !networks.iter().any(|known| known.0 == network.0 && known.1 == network.1) {
            networks.push(network);
        }
    }
    // The recipes that do not change the first weights are scored from the real ones.
    let start = |name: &str| {
        let recipe = recipes().into_iter().find(|(known, _)| *known == name).map_or(REAL, |(_, recipe)| recipe);
        let Recipe { other_table, other_units, first_table, matrices, .. } = recipe;
        Recipe { other_table, other_units, first_table, matrices, ..REAL }
    };
    let mut starts: Vec<(u32, Recipe)> = Vec::new();
    for (name, seed, _) in &networks {
        if !starts.contains(&(*seed, start(name))) {
            starts.push((*seed, start(name)));
        }
    }
    let known = if scored {
        spread(&starts, |&(seed, start)| (scores(seed, start, races), foreign(seed, start)))
    } else {
        Vec::new()
    };
    let readings_of =
        |name: &str, seed: u32| &known[starts.iter().position(|other| *other == (seed, start(name))).unwrap()];
    let mut names: Vec<&String> = Vec::new();
    networks.iter().for_each(|network| {
        if !names.contains(&&network.0) {
            names.push(&network.0);
        }
    });
    let find = |name: &str, seed: u32| networks.iter().find(|network| network.0 == name && network.1 == seed);
    let mut out = String::new();
    for name in names {
        let own: Vec<_> = networks.iter().filter(|network| &network.0 == name).collect();
        writeln!(out, "\n{name}: {} networks", own.len()).unwrap();
        let count = |least: f64| median(own.iter().map(|n| n.2.iter().filter(|&&share| share > least).count() as f64));
        writeln!(out, "  waves with 0.1% of the strength {}, main {}", count(0.001), count(MAIN_SHARE)).unwrap();
        let effective: Vec<f64> = own.iter().map(|network| effective_number(&network.2)).collect();
        let strong = |network: &&Trained| network.2.iter().filter(|&&share| share >= MAIN_SHARE).sum::<f64>();
        let held: Vec<f64> = own.iter().map(strong).collect();
        writeln!(
            out,
            "  effective number of waves {}, mean {}; strength of the main waves {}",
            median(effective.iter().copied()),
            mean(&effective),
            mean(&held)
        )
        .unwrap();
        let (mut kept, mut chance, mut same, mut graded) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (_, seed, shares) in &own {
            if let Some((.., strengths)) = find(reference, *seed) {
                let (real, mine) = (main_waves(strengths), main_waves(shares));
                let both = real.iter().zip(&mine).filter(|(one, two)| **one && **two).count() as f64;
                let wins = |waves: &[bool]| waves.iter().filter(|&&wins| wins).count() as f64;
                kept.push(both / wins(&real));
                chance.push(wins(&mine) / FREQUENCIES as f64);
                same.push(ranking(shares, &real));
                graded.push(correlation(shares, strengths));
            }
        }
        writeln!(
            out,
            "  against `{reference}`: winners kept {}, mean {}, by chance {}; correlation of the strengths {}; AUC of these shares {}",
            median(kept.iter().copied()),
            mean(&kept),
            mean(&chance),
            mean(&graded),
            mean(&same)
        )
        .unwrap();
        let scores = known.first().map_or(0, |known| known.0.len());
        for score in 0..scores {
            let label = known[0].0[score].0;
            let own_reading = |network: &&Trained| &readings_of(&network.0, network.1).0[score].1;
            let area = |network: &&Trained| ranking(own_reading(network), &main_waves(&network.2));
            let follows = |network: &&Trained| correlation(own_reading(network), &network.2);
            let areas: Vec<f64> = own.iter().map(area).collect();
            let top = own.iter().map(|network| hits(own_reading(network), &main_waves(&network.2))).collect::<Vec<_>>();
            let against_power = |of: &dyn Fn(&[f64], &Trained) -> f64| -> Vec<f64> {
                let powers = |network: &Trained| &readings_of(&network.0, network.1).0[0].1;
                own.iter().map(|network| of(own_reading(network), network) - of(powers(network), network)).collect()
            };
            writeln!(
                out,
                "  {label}: AUC {}, mean {}; correlation with the strengths {}; winners at the top {}",
                median(areas.iter().copied()),
                mean(&areas),
                mean(&own.iter().map(follows).collect::<Vec<_>>()),
                mean(&top)
            )
            .unwrap();
            let mut more = format!(
                "less the row power's: AUC {}, correlation {}",
                mean(&against_power(&|scores, network| ranking(scores, &main_waves(&network.2)))),
                mean(&against_power(&|scores, network| correlation(scores, &network.2)))
            );
            if score < known[0].1[0].len() {
                let others = |network: &&Trained| {
                    let winners = main_waves(&network.2);
                    let of = |other: &Vec<Reading>| ranking(&other[score].1, &winners);
                    readings_of(&network.0, network.1).1.iter().map(of).sum::<f64>() / 3.0
                };
                write!(more, "; other seeds' matrices {}", mean(&own.iter().map(others).collect::<Vec<_>>())).unwrap();
            }
            // A cancelled reading against the plain one.
            let twin = known[0].0.iter().position(|(other, _)| *other == label.replace("cancelled ", ""));
            if let Some(twin) = twin.filter(|&twin| twin != score) {
                let plain = |network: &Trained| &readings_of(&network.0, network.1).0[twin].1;
                let gain = |network: &&Trained| area(network) - ranking(plain(network), &main_waves(&network.2));
                write!(more, "; less the plain one's {}", mean(&own.iter().map(gain).collect::<Vec<_>>())).unwrap();
            }
            let pairs: Vec<f64> =
                own.iter().filter_map(|n| find(reference, n.1).map(|real| area(n) - area(&real))).collect();
            write!(more, "; less `{reference}`'s {}", mean(&pairs)).unwrap();
            let mut wins = [0; 6];
            for network in &own {
                let winners = main_waves(&network.2);
                let ranks = order(own_reading(network));
                ranks.iter().enumerate().for_each(|(rank, &place)| wins[rank / 8] += usize::from(winners[place]));
            }
            let rates = wins.map(|wins| format!("{:.2}", f64::from(wins as u32) / (8 * own.len()) as f64)).join(" ");
            writeln!(out, "      {more}; won by eights {rates}").unwrap();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{FirstTable, distance};
    use super::*;

    fn reading(readings: &[Reading], name: &str) -> Vec<f64> {
        readings.iter().find(|reading| reading.0 == name).unwrap().1.clone()
    }

    #[test]
    fn a_negated_table_turns_the_drives_and_nothing_else() {
        let plain = readings(&Network::new(5, REAL).weights);
        let turned = readings(&Network::new(5, Recipe { first_table: FirstTable::Negated, ..REAL }).weights);
        for name in ["row power", "S", "minus self copy, without row power"] {
            let (one, two) = (reading(&plain, name), reading(&turned, name));
            assert!(one.iter().zip(&two).all(|(one, two)| (one - two).abs() < 1e-9 * one.abs().max(1e-3)), "{name}");
        }
        let (one, two) = (reading(&plain, "drive"), reading(&turned, "drive"));
        assert!(one.iter().zip(&two).all(|(one, two)| (one + two).abs() < 1e-9));
    }

    #[test]
    fn the_powers_are_evened_or_kept_by_changes_of_one_size() {
        let of = |first_table| Network::new(6, Recipe { first_table, ..REAL }).weights;
        let (own, even, kept) = (of(FirstTable::Drawn), of(FirstTable::EqualPowers), of(FirstTable::KeptPowers));
        let rows = |weights: &[f32]| rows_of(&weights[..TABLE], true).0;
        let powers = [&own, &even, &kept].map(|weights| powers_of(&rows(weights)));
        let far = |one: &[f64], two: &[f64]| one.iter().zip(two).map(|(x, y)| (x / y - 1.0).abs()).fold(0.0, f64::max);
        assert!(far(&powers[0], &powers[2]) < 1e-3, "{}", far(&powers[0], &powers[2]));
        assert!(far(&powers[1], &[powers[1][0]; FREQUENCIES]) < 1e-3);
        assert!(far(&powers[0], &powers[1]) > 0.1);
        let size = |weights: &[f32]| distance(&rows(&own), &rows(weights));
        assert!((size(&kept) / size(&even) - 1.0).abs() < 0.02, "{} {}", size(&kept), size(&even));
        assert_eq!(own[TABLE..], kept[TABLE..]);
    }

    /// The square of the mode that is left holds the self copy.
    #[test]
    fn the_cancelled_waves_hold_the_copy() {
        let waves = [(0.3, -0.2), (0.5, 0.1), (-0.4, 0.7)];
        let [read, divide, write] = cancelled(&waves);
        let copy = times(waves[0], conjugate(waves[2])).0;
        assert!((power(read) - (power(waves[0]) + power(waves[2])) / 2.0 + copy).abs() < 1e-12);
        assert_eq!((divide, write), (waves[1], (-read.0, -read.1)));
    }

    #[test]
    fn graded_measures() {
        assert!((effective_number(&[0.25; 4]) - 4.0).abs() < 1e-12);
        assert!((correlation(&[1.0, 2.0, 4.0], &[-2.0, -4.0, -8.0]) + 1.0).abs() < 1e-12);
        assert_eq!(mean(&[1.0, 3.0]), "2.000 ± 1.000");
    }
}
