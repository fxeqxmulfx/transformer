//! Interventions on the first weights: even starts whose self copies are shuffled among the waves, whose waves are
//! turned to cosines or to sines, or in which six waves are given both advantages.

use super::learn::{LOGARITHMIC, area, estimate, product, solve, standardized};
use super::quantities::{NAMES, Waves};
use super::*;

/// The waves compared: all but 48.
const COUNT: usize = FREQUENCIES - 1;
/// How many waves are given both advantages.
const CHOSEN: usize = 6;

/// The waves in a random order that depends on the start.
fn order(seed: u32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..COUNT).collect();
    data::Random(u64::from(seed) ^ 0x706c616e74000001).shuffle(&mut order);
    order
}

/// The waves whose sign or angle the arm changes, and those it leaves alone.
pub fn changed(arm: Arm, seed: u32) -> (Vec<usize>, Vec<usize>) {
    let mut order = order(seed);
    match arm {
        Arm::Partly | Arm::PartlyWhole => {
            let alone = order.split_off(COUNT / 2);
            (order, alone)
        }
        Arm::SignsWhole => {
            let alone = order.split_off(COUNT.div_ceil(2));
            (order, alone)
        }
        // The wave `k` stands at the place `k - 1`.
        Arm::ReversedWhole => (0..COUNT).partition(|place| place % 2 == 0),
        _ => (order, Vec::new()),
    }
}

pub fn column(weights: &[f32], name: &str) -> Vec<f64> {
    let place = NAMES.iter().position(|known| *known == name).expect("a known quantity");
    let waves = Waves::of(weights);
    (1..=COUNT).map(|frequency| waves.quantities(frequency)[place]).collect()
}

/// Gives the waves `k` the self copies `Re Σ_i u_i w̄_i = wanted[k - 1]` by the least change of `Down`.
fn set_copies(weights: &mut [f32], wanted: &[f64]) {
    let (waves, now) = (Waves::of(weights), column(weights, "copy_uw"));
    // The copy of a wave is linear in `Down`; its slope there is `Re(u_i ē)`.
    let slopes: Vec<Vec<f64>> = (1..=COUNT)
        .map(|frequency| {
            let (read, wave) = (waves.read_as_first(frequency), waves.row(frequency));
            read.iter().flat_map(|unit| wave.iter().map(move |row| unit.0 * row.0 + unit.1 * row.1)).collect()
        })
        .collect();
    let dot = |first: &[f64], second: &[f64]| first.iter().zip(second).map(|(first, second)| first * second).sum();
    let matrix: Vec<Vec<f64>> =
        slopes.iter().map(|first| slopes.iter().map(|second| dot(first, second)).collect()).collect();
    let side: Vec<f64> = wanted.iter().zip(&now).map(|(wanted, now)| wanted - now).collect();
    let factors = solve(&matrix, &side, 0.0);
    let down = &mut weights[shape().down(0)..];
    for (factor, slope) in factors.iter().zip(&slopes) {
        down.iter_mut().zip(slope).for_each(|(weight, slope)| *weight += (factor * slope) as f32);
    }
}

/// The waves `1..=48` of the normalized rows.
fn row_waves(table: &[f32]) -> Vec<Vec<Complex>> {
    let rows: Vec<Vec<f64>> = table
        .chunks_exact(WIDTH)
        .map(|row| crate::model::rms_norm(&row.iter().map(|&value| f64::from(value)).collect::<Vec<_>>()))
        .collect();
    let ordered: Vec<f64> = numbers_by_logarithm().iter().flat_map(|&number| rows[number].iter().copied()).collect();
    amplitudes(&ordered, WIDTH).split_off(1)
}

/// Turns the wave `k` by the angle `angles[k - 1]`: `e_k → e^{iθ} e_k`. The raw lengths of the rows stay and the powers are
/// made equal again.
fn rotate(weights: &mut [f32], angles: &[f64]) {
    let table = &mut weights[..P * WIDTH];
    let (numbers, circle, waves) = (numbers_by_logarithm(), circle(), row_waves(table));
    let mut rows: Vec<Vec<f64>> = table
        .chunks_exact(WIDTH)
        .map(|row| crate::model::rms_norm(&row.iter().map(|&value| f64::from(value)).collect::<Vec<_>>()))
        .collect();
    for ((wave, angle), frequency) in waves.iter().zip(angles).zip(1..) {
        for (time, &number) in numbers.iter().enumerate() {
            let (cosine, sine) = circle[frequency * time % ORDER];
            // Re(e (e^{iθ} − 1) ω^{kt}).
            let factor =
                ((angle.cos() - 1.0) * cosine - angle.sin() * sine, (angle.cos() - 1.0) * sine + angle.sin() * cosine);
            rows[number].iter_mut().zip(wave).for_each(|(value, wave)| *value += wave.0 * factor.0 - wave.1 * factor.1);
        }
    }
    for (raw, row) in table.chunks_exact_mut(WIDTH).zip(&rows) {
        let length = |sum: f64| (sum / WIDTH as f64).sqrt();
        let scale = length(raw.iter().map(|&value| f64::from(value).powi(2)).sum())
            / length(row.iter().map(|value| value * value).sum());
        raw.iter_mut().zip(row).for_each(|(raw, row)| *raw = (row * scale) as f32);
    }
    equalize(table);
}

/// Turns each wave whose `wanted` is given by the least angle that makes `e·e` real, positive for `true`, so that the wave
/// is as much of a cosine as it can be, and a sine for `false`. Its power and its copies stay.
fn turn(weights: &mut [f32], wanted: &[Option<bool>]) {
    let angles: Vec<f64> = row_waves(&weights[..P * WIDTH])
        .iter()
        .zip(wanted)
        .map(|(wave, wanted)| {
            let Some(cosine) = wanted else { return 0.0 };
            let own = wave.iter().fold((0.0, 0.0), |sum, value| {
                (sum.0 + value.0 * value.0 - value.1 * value.1, sum.1 + 2.0 * value.0 * value.1)
            });
            let aim = if *cosine { 0.0 } else { std::f64::consts::PI };
            let angle = (aim - f64::atan2(own.1, own.0)) / 2.0;
            angle - std::f64::consts::PI * (angle / std::f64::consts::PI).round()
        })
        .collect();
    rotate(weights, &angles);
}

/// `turn`, repeated: the rows are normalized after each turn, which disturbs the waves a little.
fn settle(weights: &mut [f32], wanted: &[Option<bool>]) {
    (0..5).for_each(|_| turn(weights, wanted));
}

/// By how much the logarithm is shifted: 1 to 95 in `Shifted`; 48 in `Reversed`, for `5^48 = −1`.
fn shift(arm: Arm, seed: u32) -> usize {
    if arm == Arm::ReversedWhole {
        return ORDER / 2;
    }
    1 + data::Random(u64::from(seed) ^ 0x7368696674000001).next() as usize % (ORDER - 1)
}

/// `|⟨first, second⟩|` of two waves of length one: 1 if they differ by a phase.
fn closeness(first: &[Complex], second: &[Complex]) -> f64 {
    let sum = first.iter().zip(second).fold((0.0, 0.0), |sum, (first, second)| {
        (sum.0 + first.0 * second.0 + first.1 * second.1, sum.1 + first.1 * second.0 - first.0 * second.1)
    });
    sum.0.hypot(sum.1) / (power(first) * power(second)).sqrt()
}

/// The start of an arm.
pub fn start(arm: Arm, seed: u32) -> Vec<f32> {
    if matches!(arm, Arm::Twin | Arm::Natural) {
        return data::initial(seed, WIDTH, 1, HIDDEN);
    }
    let (mut weights, order) = (even_start(seed), order(seed));
    match arm {
        Arm::First | Arm::Second | Arm::Whole | Arm::Again | Arm::Twin | Arm::Natural => {}
        Arm::Partly | Arm::PartlyWhole => {
            let mut random = data::Random(u64::from(seed) ^ 0x706172746c790001);
            let mut angles = vec![0.0; COUNT];
            let tau = std::f64::consts::TAU;
            order[..COUNT / 2].iter().for_each(|&place| angles[place] = tau * random.unit());
            let copies = column(&weights, "copy_uw");
            rotate(&mut weights, &angles);
            set_copies(&mut weights, &copies);
        }
        Arm::AllTurnedWhole | Arm::SignsWhole => {
            let mut random = data::Random(u64::from(seed) ^ 0x616c6c7475726e01);
            let pi = std::f64::consts::PI;
            let mut angles = vec![0.0; COUNT];
            for place in changed(arm, seed).0 {
                angles[place] = if arm == Arm::SignsWhole { pi } else { 2.0 * pi * random.unit() };
            }
            let copies = column(&weights, "copy_uw");
            rotate(&mut weights, &angles);
            set_copies(&mut weights, &copies);
        }
        Arm::NegatedWhole => weights[..P * WIDTH].iter_mut().for_each(|value| *value = -*value),
        Arm::Copies => {
            let copies = column(&weights, "copy_uw");
            let wanted: Vec<f64> = order.iter().map(|&place| copies[place]).collect();
            set_copies(&mut weights, &wanted);
        }
        Arm::Turned => {
            let mut wanted = vec![None; COUNT];
            order.iter().enumerate().for_each(|(rank, &place)| wanted[place] = Some(rank % 2 == 0));
            // Normalizing the turned rows shifts the copies a little; `Down` puts them back.
            let copies = column(&weights, "copy_uw");
            settle(&mut weights, &wanted);
            set_copies(&mut weights, &copies);
        }
        Arm::Shifted | Arm::ShiftedWhole | Arm::ReversedWhole => {
            let numbers = numbers_by_logarithm();
            let shift = shift(arm, seed);
            let old = weights.clone();
            for (time, &number) in numbers.iter().enumerate() {
                let from = numbers[(time + shift) % ORDER];
                weights[number * WIDTH..][..WIDTH].copy_from_slice(&old[from * WIDTH..][..WIDTH]);
            }
        }
        Arm::Shaken => {
            // The share of a wave that `Partly` puts across the old one, on the waves it leaves alone.
            let (old, new) = (row_waves(&weights[..P * WIDTH]), row_waves(&start(Arm::Partly, seed)[..P * WIDTH]));
            let across = |place: usize| 1.0 - closeness(&old[place], &new[place]).powi(2);
            let alone = &order[COUNT / 2..];
            let share = alone.iter().map(|&place| across(place)).sum::<f64>() / alone.len() as f64;
            let copies = column(&weights, "copy_uw");
            let mut random = data::Random(u64::from(seed) ^ 0x7368616b65000001);
            for row in weights[..P * WIDTH].chunks_exact_mut(WIDTH) {
                let deviation = (row.iter().map(|value| value * value).sum::<f32>() / WIDTH as f32).sqrt();
                let noise = random.normals(WIDTH, f64::from(deviation) * (share / (1.0 - share)).sqrt());
                row.iter_mut().zip(noise).for_each(|(value, noise)| *value += noise);
            }
            equalize(&mut weights[..P * WIDTH]);
            set_copies(&mut weights, &copies);
        }
        Arm::Planted => {
            let mut wanted = vec![None; COUNT];
            order[..CHOSEN].iter().for_each(|&place| wanted[place] = Some(true));
            settle(&mut weights, &wanted);
            // The chosen exchange their copies with the six lowest.
            let mut copies = column(&weights, "copy_uw");
            let mut ranked: Vec<usize> = (0..COUNT).collect();
            ranked.sort_by(|&first, &second| copies[first].total_cmp(&copies[second]));
            let lowest = &ranked[..CHOSEN];
            let givers = lowest.iter().filter(|place| !order[..CHOSEN].contains(place));
            let takers = order[..CHOSEN].iter().filter(|place| !lowest.contains(place));
            givers.zip(takers).for_each(|(&giver, &taker)| copies.swap(giver, taker));
            set_copies(&mut weights, &copies);
        }
    }
    weights
}

/// `fit effects DIR FROM COUNT`: what the interventions did to the outcome at epoch 100.
pub fn effects(directory: &Path, seeds: std::ops::Range<u32>) -> Result<()> {
    let outcome = |arm: Arm, seed: u32| -> Option<Vec<f64>> {
        let weights = load(&arm.file(directory, seed, 100)).ok()?;
        Some(standardized(&column(&weights, "size").iter().map(|size| size.ln()).collect::<Vec<_>>()))
    };
    let mut lines: Vec<(&str, Vec<f64>)> = Vec::new();
    let mut note = |name: &'static str, value: f64| match lines.iter_mut().find(|line| line.0 == name) {
        Some(line) => line.1.push(value),
        None => lines.push((name, vec![value])),
    };
    for seed in seeds {
        let order = order(seed);
        let old = standardized(&column(&even_start(seed), "copy_uw"));
        let plain = outcome(Arm::First, seed);
        if let Some(plain) = &plain {
            note("untouched: correlation with its copies", product(plain, &old));
        }
        // The network on the whole table shares neither half nor batches with the others: what they have in common with it is
        // the start's.
        if let Some(whole) = outcome(Arm::Whole, seed) {
            for (arm, name) in [
                (Arm::First, "untouched: agreement with the network on the whole table"),
                (Arm::Copies, "copies shuffled: agreement with the untouched network on the whole table"),
                (Arm::Turned, "turned: agreement with the untouched network on the whole table"),
                (Arm::Partly, "partly turned: agreement with the untouched network on the whole table"),
                (Arm::Shifted, "logarithm shifted: agreement with the untouched network on the whole table"),
            ] {
                if let Some(result) = outcome(arm, seed) {
                    note(name, product(&result, &whole));
                }
            }
        }
        if let Some(result) = outcome(Arm::Copies, seed) {
            let new = standardized(&column(&start(Arm::Copies, seed), "copy_uw"));
            note("copies shuffled: correlation with the new copies", product(&result, &new));
            note("copies shuffled: correlation with the old copies", product(&result, &old));
            if let Some(plain) = &plain {
                note("copies shuffled: agreement with the untouched network", product(&result, plain));
            }
        }
        if let Some(result) = outcome(Arm::Turned, seed) {
            let cosine: Vec<f64> = (0..COUNT)
                .map(|place| f64::from(u8::from(order.iter().position(|&own| own == place).unwrap() % 2 == 0)))
                .collect();
            let group = standardized(&cosine);
            note("turned: correlation with being a cosine", product(&result, &group));
            note("turned: AUC of being a cosine", area(&group, &result) + ties(&group, &result) / 2.0);
            if let Some(plain) = &plain {
                note("turned: the same groups in the untouched network", product(plain, &group));
                note("turned: agreement with the untouched network", product(&result, plain));
            }
        }
        for (arm, name) in [
            (Arm::Shifted, "logarithm shifted: agreement with the untouched network"),
            (Arm::Shaken, "noise as in partly turned: agreement with the untouched network"),
        ] {
            if let (Some(result), Some(plain)) = (outcome(arm, seed), &plain) {
                note(name, product(&result, plain));
            }
        }
        let among = |places: &[usize], first: &[f64], second: &[f64]| {
            let part = |values: &[f64]| standardized(&places.iter().map(|&place| values[place]).collect::<Vec<_>>());
            product(&part(first), &part(second))
        };
        if let (Some(result), Some(plain)) = (outcome(Arm::Partly, seed), &plain) {
            note("partly turned: agreement with the untouched network", product(&result, plain));
            note("partly turned: the same among the turned waves", among(&order[..COUNT / 2], &result, plain));
            note("partly turned: the same among the waves left alone", among(&order[COUNT / 2..], &result, plain));
        }
        if let Some(whole) = outcome(Arm::Whole, seed) {
            if let Some(result) = outcome(Arm::ShiftedWhole, seed) {
                note(
                    "logarithm shifted, whole table: agreement with the untouched network there",
                    product(&result, &whole),
                );
            }
            if let Some(result) = outcome(Arm::PartlyWhole, seed) {
                note(
                    "partly turned, whole table: agreement among the turned waves",
                    among(&order[..COUNT / 2], &result, &whole),
                );
                note(
                    "partly turned, whole table: agreement among the waves left alone",
                    among(&order[COUNT / 2..], &result, &whole),
                );
            }
            for (arm, name) in [
                (Arm::AllTurnedWhole, "all turned, whole table: agreement with the untouched network there"),
                (Arm::NegatedWhole, "rows negated, whole table: agreement with the untouched network there"),
            ] {
                if let Some(result) = outcome(arm, seed) {
                    note(name, product(&result, &whole));
                }
            }
        }
        if let (Some(whole), Some(again)) = (outcome(Arm::Whole, seed), outcome(Arm::Again, seed)) {
            note("whole table, two orders of the batches: agreement", product(&whole, &again));
        }
        if let Some(result) = outcome(Arm::Planted, seed) {
            let top = |result: &[f64]| {
                let mut ranked: Vec<usize> = (0..COUNT).collect();
                ranked.sort_by(|&first, &second| result[second].total_cmp(&result[first]));
                ranked[..CHOSEN].iter().filter(|place| order[..CHOSEN].contains(place)).count() as f64 / CHOSEN as f64
            };
            note("planted: share of the chosen six among the six largest", top(&result));
            if let Some(plain) = &plain {
                note("planted: the same six in the untouched network", top(plain));
            }
        }
    }
    println!("measure,networks,mean,standard error");
    for (name, values) in lines {
        let (value, error) = estimate(&values);
        println!("{name},{},{value:.3},{error:.3}", values.len());
    }
    Ok(())
}

/// `fit parting DIR ARM FROM COUNT`: how a network of the arm parts from the untouched one, epoch by epoch, on the same cells: the correlation
/// of a few quantities over the waves (of their logarithms where they are positive), among all, among those that the arm changes and among those
/// it leaves alone.
pub fn parting(directory: &Path, arm: Arm, seeds: std::ops::Range<u32>) -> Result<()> {
    let names = ["size", "row_power", "copy_uw", "pace", "aligned", "drive", "fair_drive"];
    println!("quantity,waves,{}", SAVED.map(|epoch| format!("epoch {epoch}")).join(","));
    let parts = ["left alone", "changed", "all"];
    let mut lines = vec![vec![Vec::new(); SAVED.len()]; names.len() * parts.len()];
    let untouched = if arm.is_whole() { Arm::Whole } else { Arm::First };
    for seed in seeds {
        let (turned, alone) = changed(arm, seed);
        let every: Vec<usize> = (0..COUNT).collect();
        for (when, epoch) in SAVED.into_iter().enumerate() {
            let [plain, changed] = [untouched, arm].map(|arm| load(&arm.file(directory, seed, epoch)));
            let (plain, changed) = (Waves::of(&plain?), Waves::of(&changed?));
            let table =
                |waves: &Waves| -> Vec<Vec<f64>> { (1..=COUNT).map(|frequency| waves.quantities(frequency)).collect() };
            let (plain, changed) = (table(&plain), table(&changed));
            for (which, name) in names.iter().enumerate() {
                let place = NAMES.iter().position(|known| known == name).expect("a known quantity");
                let read = |value: f64| if LOGARITHMIC.contains(name) { value.ln() } else { value };
                for (part, places) in
                    [&alone, &turned, &every].into_iter().enumerate().filter(|(_, places)| !places.is_empty())
                {
                    let of = |table: &[Vec<f64>]| {
                        standardized(&places.iter().map(|&wave| read(table[wave][place])).collect::<Vec<_>>())
                    };
                    lines[parts.len() * which + part][when].push(product(&of(&plain), &of(&changed)));
                }
            }
        }
    }
    for (place, line) in lines.iter().enumerate().filter(|(_, line)| !line[0].is_empty()) {
        let cells: Vec<String> = line
            .iter()
            .map(|values| {
                let (value, error) = estimate(values);
                format!("{value:.3}±{error:.3}")
            })
            .collect();
        println!("{},{},{}", names[place / parts.len()], parts[place % parts.len()], cells.join(","));
    }
    Ok(())
}

/// `fit kept FROM COUNT`: how much of every quantity of a start an intervention leaves, as a correlation over the waves; the last two
/// columns only over the waves that `Partly` leaves alone.
pub fn kept(seeds: std::ops::Range<u32>) {
    let arms =
        [Arm::Copies, Arm::Turned, Arm::Partly, Arm::Shifted, Arm::Shaken, Arm::NegatedWhole, Arm::Partly, Arm::Shaken];
    let mut sums = vec![[0.0; 8]; NAMES.len()];
    let count = f64::from(seeds.end - seeds.start);
    for seed in seeds {
        let table = |weights: &[f32]| -> Vec<Vec<f64>> {
            let waves = Waves::of(weights).with_pulls(weights);
            (1..=COUNT).map(|frequency| waves.quantities(frequency)).collect()
        };
        let (every, alone) = ((0..COUNT).collect::<Vec<_>>(), changed(Arm::Partly, seed).1);
        let plain = table(&even_start(seed));
        for (which, arm) in arms.into_iter().enumerate() {
            let changed = table(&start(arm, seed));
            let waves = if which < 6 { &every } else { &alone };
            let of = |table: &[Vec<f64>], place: usize| {
                standardized(&waves.iter().map(|&wave| table[wave][place]).collect::<Vec<_>>())
            };
            for (place, sums) in sums.iter_mut().enumerate() {
                sums[which] += product(&of(&plain, place), &of(&changed, place)) / count;
            }
        }
    }
    println!("quantity,copies,turned,partly,shifted,shaken,negated,left alone in partly,the same waves in shaken");
    for (name, sums) in NAMES.iter().zip(&sums) {
        let cells: Vec<String> = sums.iter().map(|sum| format!("{sum:.2}")).collect();
        println!("{name},{}", cells.join(","));
    }
}

/// The share of the pairs of `area` in which the score is the same.
fn ties(score: &[f64], outcome: &[f64]) -> f64 {
    1.0 - area(score, outcome) - area(&score.iter().map(|value| -value).collect::<Vec<_>>(), outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn largest(first: &[f64], second: &[f64]) -> f64 {
        first.iter().zip(second).map(|(first, second)| (first - second).abs()).fold(0.0, f64::max)
    }

    /// Shuffled copies are the old ones in the order asked for; the table and `Up` stay, `Down` moves little.
    #[test]
    fn copies_are_shuffled_by_a_small_change() {
        let (plain, shuffled) = (even_start(7), start(Arm::Copies, 7));
        let (old, new) = (column(&plain, "copy_uw"), column(&shuffled, "copy_uw"));
        let wanted: Vec<f64> = order(7).iter().map(|&place| old[place]).collect();
        assert!(largest(&new, &wanted) < 1e-3, "{}", largest(&new, &wanted));
        let down = shape().down(0);
        assert_eq!(plain[..down], shuffled[..down]);
        let square = |values: &mut dyn Iterator<Item = f32>| values.map(|value| value * value).sum::<f32>();
        let moved = square(&mut plain[down..].iter().zip(&shuffled[down..]).map(|(first, second)| first - second));
        assert!(moved < 0.03 * square(&mut plain[down..].iter().copied()), "{moved}");
    }

    /// Waves left alone stay as they are while the others turn; copies and powers stay.
    #[test]
    fn half_of_the_waves_are_turned() {
        let (plain, partly) = (even_start(9), start(Arm::Partly, 9));
        let along = |first: &[Complex], second: &[Complex]| {
            first.iter().zip(second).fold((0.0, 0.0), |sum, (first, second)| {
                (sum.0 + first.0 * second.0 + first.1 * second.1, sum.1 + first.1 * second.0 - first.0 * second.1)
            })
        };
        let (old, new) = (row_waves(&plain[..P * WIDTH]), row_waves(&partly[..P * WIDTH]));
        let angles: Vec<f64> = order(9)
            .iter()
            .map(|&place| {
                let overlap = along(&new[place], &old[place]);
                assert!(overlap.0.hypot(overlap.1) > 0.98 * power(&old[place]), "{overlap:?}");
                overlap.1.atan2(overlap.0).abs()
            })
            .collect();
        assert!(angles[..COUNT / 2].iter().sum::<f64>() > 20.0 && angles[COUNT / 2..].iter().all(|&angle| angle < 0.1));
        let old = column(&plain, "copy_uw");
        assert!(largest(&old, &column(&partly, "copy_uw")) < 0.02 * estimate(&old).1 * (COUNT as f64).sqrt());
    }

    /// A shifted start answers as the old one would with other names: every steady column stays to the last digits, the drive of
    /// the wave `k` turns by `−kτ`; the noise of a shaken start is that of the waves left alone in a partly turned one.
    #[test]
    fn a_shift_turns_the_waves_and_nothing_else() {
        let (plain, shifted) = (even_start(13), start(Arm::Shifted, 13));
        for name in ["copy_uw", "crowd_rows", "crowd_uw", "pace", "gram_copy_uw", "gram_w", "ellipticity", "w_in_u"] {
            let (old, new) = (column(&plain, name), column(&shifted, name));
            assert!(largest(&old, &new) < 1e-4 * old.iter().map(|value| value.abs()).fold(0.0, f64::max), "{name}");
        }
        assert!(largest(&column(&plain, "drive"), &column(&shifted, "drive")) > 1e-3);
        let [old, partly, shaken] =
            [Arm::First, Arm::Partly, Arm::Shaken].map(|arm| row_waves(&start(arm, 13)[..P * WIDTH]));
        let lost = |new: &[Vec<Complex>]| {
            order(13)[COUNT / 2..].iter().map(|&place| 1.0 - closeness(&old[place], &new[place]).powi(2)).sum::<f64>()
        };
        assert!((lost(&shaken) / lost(&partly) - 1.0).abs() < 0.3, "{} {}", lost(&shaken), lost(&partly));
    }

    /// Changed signs are changed signs; `x → −x` changes those of the odd waves alone; and what the lists of columns say they see is so: a
    /// shift keeps `related`, negated rows keep every column but those with an odd number of waves in it.
    #[test]
    fn signs_change_where_they_should() {
        let plain = even_start(14);
        let old = row_waves(&plain[..P * WIDTH]);
        for arm in [Arm::SignsWhole, Arm::ReversedWhole, Arm::NegatedWhole] {
            let new = row_waves(&start(arm, 14)[..P * WIDTH]);
            let (turned, alone) = changed(arm, 14);
            assert_eq!(turned.len() + alone.len(), COUNT);
            for (places, sign) in [(turned, -1.0), (alone, 1.0)] {
                for place in places {
                    let along: f64 =
                        new[place].iter().zip(&old[place]).map(|(new, old)| new.0 * old.0 + new.1 * old.1).sum();
                    assert!((sign * along / power(&old[place]) - 1.0).abs() < 0.02, "{} {place}", arm.name());
                }
            }
        }
        let shifted = start(Arm::Shifted, 14);
        for name in NAMES {
            let kept = !super::super::learn::PHASED.contains(&name)
                && !name.starts_with("pull_")
                && !name.starts_with("step_");
            if kept || super::super::learn::RELATED.contains(&name) {
                let (old, new) = (column(&plain, name), column(&shifted, name));
                assert!(
                    largest(&old, &new) < 1e-4 * old.iter().map(|value| value.abs()).fold(1e-12, f64::max),
                    "{name}"
                );
            }
        }
        for name in ["drive", "triple_u", "doubling_u"] {
            let (old, new) = (column(&plain, name), column(&start(Arm::NegatedWhole, 14), name));
            let mirrored: Vec<f64> = new.iter().map(|value| -value).collect();
            assert!(
                largest(&old, &mirrored) < 1e-6 * old.iter().map(|value| value.abs()).fold(1e-12, f64::max),
                "{name}"
            );
        }
    }

    /// The columns called steady do not change when the waves are turned, but for the little that normalizing the rows moves.
    #[test]
    fn steady_columns_do_not_see_a_turn() {
        let plain = even_start(12);
        let mut turned = plain.clone();
        rotate(&mut turned, &(0..COUNT).map(|place| if place == 20 { 1.3 } else { 0.0 }).collect::<Vec<_>>());
        for (place, name) in NAMES.iter().enumerate() {
            if ["pull_", "step_", "triple_", "triad_"].iter().any(|part| name.starts_with(part)) {
                continue;
            }
            let [old, new] = [&plain, &turned].map(|weights| column(weights, name));
            let moved = (new[20] - old[20]).abs() / (estimate(&old).1 * (COUNT as f64).sqrt());
            let phased = super::super::learn::PHASED.contains(name);
            assert!(phased || moved < 0.6, "{name} {place} {moved}");
        }
    }

    /// Turned waves are cosines and sines, with the powers equal and the copies as before.
    #[test]
    fn turned_waves_keep_their_copies() {
        let (plain, turned) = (even_start(8), start(Arm::Turned, 8));
        let (excess, round) = (column(&turned, "cosine_excess"), column(&turned, "ellipticity"));
        for (rank, &place) in order(8).iter().enumerate() {
            assert_eq!(excess[place] > 0.0, rank % 2 == 0);
            assert!((excess[place].powi(2) / round[place] - 1.0).abs() < 0.1, "{} {}", excess[place], round[place]);
        }
        let deviation = |values: &[f64]| estimate(values).1 * (COUNT as f64).sqrt();
        let old = column(&plain, "copy_uw");
        assert!(largest(&old, &column(&turned, "copy_uw")) < 0.01 * deviation(&old));
        let powers = column(&turned, "row_power");
        assert!(deviation(&powers) < 1e-3 * powers[0]);
    }
}
