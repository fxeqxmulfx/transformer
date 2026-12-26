//! The race after epoch 70: is the size of a drive its whole state? A map without a law beside the scalar law, the growth
//! before beside the size, the sizes of two drives exchanged by hand, and the pull by path at every size.

use super::start::{plane, save_fresh, seed_in, set_powers, spread};
use super::*;
use std::collections::BTreeMap;

const KNOWN: usize = WAVES - 1;
/// The epochs of the late race.
const MARKS: [usize; 5] = [70, 100, 150, 200, 300];

fn logs(drives: &[f64]) -> Vec<f64> {
    drives[..KNOWN].iter().map(|drive| drive.max(FLOOR).ln()).collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The rival of the scalar law with as many constants and no law in it: `ln S(e₂) = c + b ln S(e₁)` on each interval, fitted to
/// the seeds up to 1050 and carried from `start` on the later ones; the lines of a closed run, for `judge`.
pub(super) fn straight(start: usize, real: &Real) -> Vec<String> {
    let marks: Vec<usize> = MARKS.into_iter().filter(|&mark| mark >= start).collect();
    let mut seeds: Vec<u32> = real.keys().filter(|key| key.1 == 300).map(|key| key.0).collect();
    seeds.sort_unstable();
    let whole = |seed: u32, epoch: usize| -> Vec<f64> {
        real[&(seed, epoch)].0.iter().map(|drive| drive.max(FLOOR).ln()).collect()
    };
    let (known, tested): (Vec<u32>, Vec<u32>) = seeds.iter().copied().partition(|&seed| seed <= 1050);
    let mut carried: Vec<Vec<f64>> = tested.iter().map(|&seed| whole(seed, start)).collect();
    let mut lines = vec!["seed,start,epoch,frequency,drive".to_string()];
    for pair in marks.windows(2) {
        let gather = |epoch: usize| -> Vec<f64> { known.iter().flat_map(|&seed| whole(seed, epoch)).collect() };
        let (before, after) = (gather(pair[0]), gather(pair[1]));
        let slope = plane(std::slice::from_ref(&before), &after).0[0];
        let constant = mean(&after) - slope * mean(&before);
        let mut errors = Vec::new();
        for (seed, line) in tested.iter().zip(&mut carried) {
            line.iter_mut().for_each(|value| *value = (constant + slope * *value).max(FLOOR.ln()));
            let drives: Vec<f64> = line.iter().map(|value| value.exp()).collect();
            errors.push(error(&drives, &real[&(*seed, pair[1])].0).sqrt());
            let row = |(place, drive): (usize, &f64)| format!("{seed},{start},{},{},{drive:.6e}", pair[1], place + 1);
            lines.extend(drives.iter().enumerate().map(row));
        }
        println!(
            "straight line, {} -> {}: slope {slope:.3}, constant {constant:.3}, fixed point {:.4}; error of ln S on {} networks, carried from {start}, {}",
            pair[0],
            pair[1],
            (constant / (1.0 - slope)).exp(),
            tested.len(),
            summary(errors)
        );
    }
    lines
}

/// The late race in `real`: where growth changes sign (the running median of 301 neighbours in size), for all networks and for
/// the thirds of them by summed drive; the plain slope of `ln S` on `ln S` among the drives above 5% of the sum; and the slopes
/// of the growth of `ln S` on its size alone, then on size and the growth of the interval before.
pub(super) fn persistence(real: &Real) -> Vec<String> {
    let mut seeds: Vec<u32> = real.keys().filter(|key| key.1 == 300).map(|key| key.0).collect();
    seeds.retain(|&seed| MARKS.iter().all(|&mark| real.contains_key(&(seed, mark))));
    seeds.sort_unstable();
    let mut lines = Vec::new();
    for pair in MARKS.windows(2) {
        let crossing = |seeds: &[u32]| -> String {
            let mut points: Vec<(f64, f64)> = Vec::new();
            for &seed in seeds {
                let (before, after) = (logs(&real[&(seed, pair[0])].0), logs(&real[&(seed, pair[1])].0));
                points.extend(before.iter().zip(&after).map(|(before, after)| (*before, after - before)));
            }
            points.sort_by(|one, two| one.0.total_cmp(&two.0));
            points
                .windows(301)
                .find(|window| median(&window.iter().map(|point| point.1).collect::<Vec<f64>>()) > 0.0)
                .map_or("nowhere".into(), |window| format!("{:.4}", window[150].0.exp()))
        };
        let mut order = seeds.clone();
        let sum = |seed: &u32| real[&(*seed, pair[0])].0[..KNOWN].iter().sum::<f64>();
        order.sort_by(|one, two| sum(one).total_cmp(&sum(two)));
        let thirds: Vec<String> = order.chunks(order.len().div_ceil(3)).map(crossing).collect();
        lines.push(format!(
            "{} -> {}, {} networks: growth changes sign at S = {}; by thirds of the summed drive {}",
            pair[0],
            pair[1],
            seeds.len(),
            crossing(&seeds),
            thirds.join(", ")
        ));
        let slopes: Vec<f64> = seeds
            .iter()
            .filter_map(|&seed| {
                let (before, after) = (&real[&(seed, pair[0])].0[..KNOWN], &real[&(seed, pair[1])].0[..KNOWN]);
                let least = before.iter().sum::<f64>() / 20.0;
                let large = |drives: &[f64]| -> Vec<f64> {
                    let kept = drives.iter().zip(before).filter(|(_, first)| **first > least);
                    kept.map(|(drive, _)| drive.max(FLOOR).ln()).collect()
                };
                (large(before).len() >= 4).then(|| plane(&[large(before)], &large(after)).0[0])
            })
            .collect();
        let below = slopes.iter().filter(|slope| **slope < 1.0).count();
        lines.push(format!(
            "  drives above 5% of the sum: plain slope of ln S below 1 in {below} of {}, {}",
            slopes.len(),
            summary(slopes)
        ));
    }
    for triple in MARKS.windows(3) {
        let mut columns = [const { Vec::new() }; 5];
        for &seed in &seeds {
            let [before, first, second] = [0, 1, 2].map(|place| logs(&real[&(seed, triple[place])].0));
            let growth = |one: &[f64], two: &[f64]| -> Vec<f64> { one.iter().zip(two).map(|(x, y)| y - x).collect() };
            let (past, next) = (growth(&before, &first), growth(&first, &second));
            let (alone, alone_explained) = plane(std::slice::from_ref(&first), &next);
            let (both, explained) = plane(&[first.clone(), past], &next);
            for (column, value) in columns.iter_mut().zip([alone[0], alone_explained, both[0], both[1], explained]) {
                column.push(value);
            }
        }
        let [alone, alone_explained, size, past, explained] = columns.map(spread);
        lines.push(format!(
            "growth {} -> {} on size alone {alone} (explains {alone_explained}); on size {size} and on the growth {} -> {} {past} (explain {explained})",
            triple[1], triple[2], triple[0], triple[1]
        ));
    }
    lines
}

/// The lines of `equations pull` in bins of the drive: the pull by path, per unit of drive.
pub(super) fn paths(file: &str) -> crate::Result<Vec<String>> {
    let mut epochs: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let values: Vec<f64> = line.split(',').map(str::parse).collect::<Result<_, _>>()?;
        if values[2] != WAVES as f64 && values[3] > FLOOR {
            epochs.entry(values[1] as usize).or_default().push(values);
        }
    }
    let mut lines = Vec::new();
    for (epoch, mut rows) in epochs {
        rows.sort_by(|one, two| one[3].total_cmp(&two[3]));
        lines.push(format!("epoch {epoch}: count, drive | clock | past a, past b, odd part, norm | these four | sum"));
        let edges = [0.0, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0].map(|edge| (edge * rows.len() as f64) as usize);
        for edge in edges.windows(2) {
            let part = &rows[edge[0]..edge[1]];
            let drive = part.iter().map(|row| row[3]).sum::<f64>();
            // The pull along `∇S_k` over the drive, both summed over the bin.
            let path = |column: usize| part.iter().map(|row| row[column] * row[6]).sum::<f64>() / drive;
            let [past_first, past_second, odd, even, scale] = [10, 11, 12, 13, 14].map(path);
            lines.push(format!(
                "  {}, {:.4} | {even:.3} | {past_first:.3} {past_second:.3} {odd:.3} {scale:.3} | {:.3} | {:.3}",
                part.len(),
                drive / part.len() as f64,
                past_first + past_second + odd + scale,
                past_first + past_second + odd + scale + even
            ));
        }
    }
    Ok(lines)
}

pub const EXCHANGE_HEADER: &str =
    "seed,strong,weak,drive_strong,drive_weak,exchanged_strong,exchanged_weak,power_strong,power_weak";

/// From a checkpoint, two starts with fresh moments, `OUT/control-sSEED` and `OUT/exchanged-sSEED`: in the second the drives in
/// places 3 and 14 have changed sizes, by scaling their waves in the table.
pub(super) fn exchange(run: &str, epoch: usize, state: &State, shape: Shape, out: &str) -> crate::Result<String> {
    let seed = seed_of(run).ok_or("a seed")?;
    let clock = Clock::new();
    let weights = Weights::of(&state.params, shape);
    let waves = Waves::of(&weights, &clock);
    let order = strongest(&waves.drives[..KNOWN], KNOWN);
    let (strong, weak) = (order[2], order[13]);
    let mut powers = waves.shares(shape.width);
    let before = [powers[strong], powers[weak]];
    // The drive is cubic in its wave.
    let factor = (waves.drives[weak] / waves.drives[strong]).powf(2.0 / 3.0);
    powers[strong] *= factor;
    powers[weak] /= factor;
    let mut exchanged = weights.clone();
    set_powers(&mut exchanged, &powers, &clock);
    save_fresh(&weights, &format!("{out}/control-s{seed}"), epoch)?;
    save_fresh(&exchanged, &format!("{out}/exchanged-s{seed}"), epoch)?;
    let after = Waves::of(&exchanged, &clock).drives;
    Ok(format!(
        "{seed},{},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
        strong + 1,
        weak + 1,
        waves.drives[strong],
        waves.drives[weak],
        after[strong],
        after[weak],
        before[0],
        before[1]
    ))
}

/// By seed, epoch and frequency: a column of the lines of `waves`.
fn drives_of(file: &str) -> crate::Result<BTreeMap<(u32, usize, usize), f64>> {
    let mut out = BTreeMap::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let words: Vec<&str> = line.split(',').collect();
        out.insert((seed_in(words[0])?, words[1].parse()?, words[2].parse()?), words[4].parse()?);
    }
    Ok(out)
}

/// The growth of `ln S` in an epoch that the true pull foretells for each line of `equations pull`: ten updates at AdamW's rate, each
/// layer's pull over the root of its noise.
fn foretold_growth(file: &str, roots: [f64; 3]) -> crate::Result<BTreeMap<(u32, usize, usize), f64>> {
    let mut out = BTreeMap::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let values: Vec<f64> = line.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let gain: f64 = values[16..19].iter().zip(roots).map(|(pull, root)| pull * root).sum();
        let key = (values[0] as u32, values[1] as usize, values[2] as usize);
        out.insert(key, RATE * UPDATES * gain / values[3]);
    }
    Ok(out)
}

/// What became of the drives that changed sizes: `EXCHANGE.csv CONTROL.csv EXCHANGED.csv [CONTROL-PULL.csv EXCHANGED-PULL.csv]`, the
/// waves of the two arms by epoch after the exchange, and the true pull on both starts.
pub(super) fn fates(files: &[String], roots: [f64; 3]) -> crate::Result<Vec<String>> {
    let [table, control, exchanged, pulls @ ..] = files else {
        return Err("equations fates:ORDERS.csv ... EXCHANGE.csv CONTROL.csv EXCHANGED.csv [PULL.csv PULL.csv]".into());
    };
    let pairs: Vec<Vec<f64>> = std::fs::read_to_string(table)?
        .lines()
        .skip(1)
        .map(|line| line.split(',').map(str::parse).collect::<Result<Vec<f64>, _>>())
        .collect::<Result<_, _>>()?;
    let (control, exchanged) = (drives_of(control)?, drives_of(exchanged)?);
    let mut epochs: Vec<usize> = control.keys().map(|key| key.1).filter(|&epoch| epoch > 0).collect();
    epochs.sort_unstable();
    epochs.dedup();
    let mut lines = Vec::new();
    for epoch in epochs {
        let mut columns = [const { Vec::new() }; 7];
        let (mut ahead, mut faster, mut count) = (0, 0, 0);
        for pair in &pairs {
            let (seed, strong, weak) = (pair[0] as u32, pair[1] as usize, pair[2] as usize);
            let read = |arm: &BTreeMap<(u32, usize, usize), f64>, place: usize| {
                arm.get(&(seed, epoch, place)).map(|drive| drive.max(FLOOR).ln())
            };
            let all = [read(&control, strong), read(&control, weak), read(&exchanged, strong), read(&exchanged, weak)];
            let [Some(large), Some(small), Some(shrunk), Some(raised)] = all else { continue };
            count += 1;
            ahead += usize::from(shrunk > raised);
            faster += usize::from(shrunk - pair[5].ln() > raised - pair[6].ln());
            let (kept, turned) = (large - small, shrunk - raised);
            let values = [
                large - pair[3].ln(),
                small - pair[4].ln(),
                shrunk - pair[5].ln(),
                raised - pair[6].ln(),
                (kept - turned) / 2.0,
                (kept + turned) / 2.0,
                (kept - turned) / 2.0 / (pair[3] / pair[4]).ln(),
            ];
            columns.iter_mut().zip(values).for_each(|(column, value)| column.push(value));
        }
        let [large, small, shrunk, raised, size, identity, ratio] = columns.map(spread);
        lines.push(format!(
            "{epoch} epochs on, {count} networks, growth of ln S: A large {large} | B small {small} | A made small {shrunk} | B made large {raised}"
        ));
        lines.push(format!(
            "  A grows faster than B though smaller in {faster}, is above B in {ahead}; of the gap, size {size}, identity {identity}; size part over the first gap {ratio}"
        ));
    }
    if let [first, second] = pulls {
        let (first, second) = (foretold_growth(first, roots)?, foretold_growth(second, roots)?);
        let mut columns = [const { Vec::new() }; 4];
        let mut faster = 0;
        for pair in &pairs {
            let key = |place: usize| (pair[0] as u32, first.keys().next().map_or(0, |key| key.1), pair[place] as usize);
            let values = [first[&key(1)], first[&key(2)], second[&key(1)], second[&key(2)]];
            faster += usize::from(values[2] > values[3]);
            columns.iter_mut().zip(values).for_each(|(column, value)| column.push(value));
        }
        let [large, small, shrunk, raised] = columns.map(spread);
        lines.push(format!(
            "growth of ln S an epoch foretold by the pull on the start: A large {large} | B small {small} | A made small {shrunk} | B made large {raised}; A above B though smaller in {faster} of {}",
            pairs.len()
        ));
    }
    Ok(lines)
}

/// Is the pull that the weights of an epoch give a better state than the size? The growth of `ln S` to the next mark on the size, on the
/// growth before and on the growth foretold by the pull, within each network of `PULL.csv`.
pub(super) fn states(file: &str, real: &Real, orders: &[Order]) -> crate::Result<Vec<String>> {
    let mut lines = Vec::new();
    for triple in MARKS.windows(3) {
        let order = Order::at(orders, triple[1] as f64);
        let foretold = foretold_growth(file, order.roots)?;
        let mut seeds: Vec<u32> = foretold.keys().filter(|key| key.1 == triple[1]).map(|key| key.0).collect();
        seeds.dedup();
        if seeds.is_empty() {
            continue;
        }
        let mut columns = [const { Vec::new() }; 7];
        for &seed in &seeds {
            let [before, first, second] = [0, 1, 2].map(|place| logs(&real[&(seed, triple[place])].0));
            let pull: Vec<f64> = (1..=KNOWN).map(|place| foretold[&(seed, triple[1], place)]).collect();
            let growth = |one: &[f64], two: &[f64]| -> Vec<f64> { one.iter().zip(two).map(|(x, y)| y - x).collect() };
            let (past, next) = (growth(&before, &first), growth(&first, &second));
            let values = [
                plane(std::slice::from_ref(&first), &next).1,
                plane(std::slice::from_ref(&past), &next).1,
                plane(std::slice::from_ref(&pull), &next).1,
                plane(&[first.clone(), past.clone()], &next).1,
                plane(&[first.clone(), pull.clone()], &next).1,
                plane(&[first, past, pull.clone()], &next).1,
                mean(&next) / mean(&pull) / (triple[2] - triple[1]) as f64,
            ];
            columns.iter_mut().zip(values).for_each(|(column, value)| column.push(value));
        }
        let names = [
            "size explains",
            "growth before explains",
            "pull explains",
            "size and growth before explain",
            "size and pull explain",
            "all three explain",
            "mean growth over the mean that the pull foretells",
        ];
        for (name, column) in names.iter().zip(&columns) {
            lines.push(format!(
                "growth {} -> {}, {} networks: {name} {}",
                triple[1],
                triple[2],
                seeds.len(),
                spread(column.clone())
            ));
        }
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// Two drives change sizes; the others keep theirs but for the rows' norm, which mixes the waves a little.
    #[test]
    fn the_exchange_changes_two_sizes() {
        let mut shape = Shape::new(64, 1, 64);
        shape.bound = Some(6.0);
        let clock = Clock::new();
        let weights = Weights::of(&data::initial(11, 64, 1, 64), shape);
        let waves = Waves::of(&weights, &clock);
        let order = strongest(&waves.drives[..KNOWN], KNOWN);
        let (strong, weak) = (order[2], order[9]);
        let mut powers = waves.shares(64);
        let factor = (waves.drives[weak] / waves.drives[strong]).powf(2.0 / 3.0);
        powers[strong] *= factor;
        powers[weak] /= factor;
        let mut exchanged = weights.clone();
        set_powers(&mut exchanged, &powers, &clock);
        let after = Waves::of(&exchanged, &clock).drives;
        for (place, (one, two)) in waves.drives.iter().zip(&after).enumerate() {
            let expected = if place == strong {
                waves.drives[weak]
            } else if place == weak {
                waves.drives[strong]
            } else {
                *one
            };
            assert!((two - expected).abs() < 0.05 * waves.drives[strong], "{place}: {two} for {expected}");
        }
    }
}
