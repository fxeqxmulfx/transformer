//! The first weights as a cloud of 128 units and its moments (`waves/fit-sufficient.md`, second ladder).
//!
//! The network does not see the order of its units, so all that a start says about them is in the sums over the
//! units of products of their weights: `Σ_i z_i ⊗ z_i`, `Σ_i z_i ⊗ z_i ⊗ z_i` and so on, `z_i` the 256 weights of unit `i`. Mixing the units by one
//! orthogonal matrix keeps all products of two. Here that matrix, or fresh weights, are moved until the sums of
//! products of two or three *readings of one wave* are those of the whole start: eight readings, `Up_i` and `Down_i` along
//! the cosine and the sine of the wave, plain and turned by `J`.

use super::*;

/// The readings of one wave.
const READINGS: usize = 8;
const ROUNDS: usize = 400;

/// Which sums over the units are to come out as those of the whole start.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Wanted {
    /// Products of two readings of one wave.
    Seconds,
    /// Products of three readings of one wave.
    Thirds,
    Both,
}

/// The columns of `Up` and `Down` readings that are multiplied together, by wave.
type Groups = Vec<[usize; READINGS]>;

/// Every wave with itself, or, for a control with as many equations, the four planes taken from four waves.
fn groups(own: bool) -> Groups {
    let shifts = if own { [0, 0, 0, 0] } else { [0, 11, 23, 37] };
    let plane = |frequency: usize, block: usize| {
        let place = (frequency + shifts[block]) % FREQUENCIES;
        2 * FREQUENCIES * block + 2 * place
    };
    (0..FREQUENCIES)
        .map(|frequency| std::array::from_fn(|reading| plane(frequency, reading / 2) + reading % 2))
        .collect()
}

/// The sums over the units of the products of two and of three readings, by group, over the root of the number of units.
fn sums(readings: &Vectors, groups: &Groups) -> (Vec<f64>, Vec<f64>) {
    let square = READINGS * READINGS;
    let (mut seconds, mut thirds) = (vec![0.0; groups.len() * square], vec![0.0; groups.len() * square * READINGS]);
    let weight = (readings.len() as f64).sqrt().recip();
    for unit in readings {
        for (place, group) in groups.iter().enumerate() {
            let own = group.map(|column| unit[column]);
            for first in 0..READINGS {
                for second in 0..READINGS {
                    let product = weight * own[first] * own[second];
                    seconds[place * square + first * READINGS + second] += product;
                    let from = (place * square + first * READINGS + second) * READINGS;
                    add_scaled(&mut thirds[from..from + READINGS], product, &own);
                }
            }
        }
    }
    (seconds, thirds)
}

/// Half the squared distance of the sums from the wanted ones, and its slope in the readings.
fn distance(readings: &Vectors, groups: &Groups, target: &(Vec<f64>, Vec<f64>), wanted: Wanted) -> (f64, Vectors) {
    let square = READINGS * READINGS;
    let (mut seconds, mut thirds) = sums(readings, groups);
    let weight = (readings.len() as f64).sqrt().recip();
    seconds.iter_mut().zip(&target.0).for_each(|(sum, target)| *sum -= target);
    thirds.iter_mut().zip(&target.1).for_each(|(sum, target)| *sum -= target);
    let (use_seconds, use_thirds) = (wanted != Wanted::Thirds, wanted != Wanted::Seconds);
    let mut slope = vec![vec![0.0; readings[0].len()]; readings.len()];
    for (unit, slope) in readings.iter().zip(&mut slope) {
        for (place, group) in groups.iter().enumerate() {
            let own = group.map(|column| unit[column]);
            for first in 0..READINGS {
                let mut sum = 0.0;
                for second in 0..READINGS {
                    let at = place * square + first * READINGS + second;
                    if use_seconds {
                        sum += 2.0 * seconds[at] * own[second];
                    }
                    if use_thirds {
                        sum += 3.0 * own[second] * dot(&thirds[at * READINGS..(at + 1) * READINGS], &own);
                    }
                }
                slope[group[first]] += weight * sum;
            }
        }
    }
    let mut value = 0.0;
    if use_seconds {
        value += dot(&seconds, &seconds) / 2.0;
    }
    if use_thirds {
        value += dot(&thirds, &thirds) / 2.0;
    }
    (value, slope)
}

fn transposed(matrix: &Vectors) -> Vectors {
    (0..matrix[0].len()).map(|column| matrix.iter().map(|row| row[column]).collect()).collect()
}

fn square_of(matrix: &Vectors) -> f64 {
    matrix.iter().map(|row| dot(row, row)).sum()
}

/// Go down `slope_at` (the value and its slope in the point) with momentum; `moved` makes the point that a step leads to. A step that
/// goes up is taken back and halved. The last value over the first.
fn descend(
    point: &mut Vectors,
    slope_at: impl Fn(&Vectors) -> (f64, Vectors),
    moved: impl Fn(&Vectors, &Vectors) -> Vectors,
) -> f64 {
    let (first, mut slope) = slope_at(point);
    let mut value = first;
    let mut pace = 0.02 * first / square_of(&slope);
    let mut velocity: Vectors = slope.iter().map(|row| vec![0.0; row.len()]).collect();
    for _ in 0..ROUNDS {
        if value < 1e-4 * first {
            break;
        }
        let next: Vectors = velocity
            .iter()
            .zip(&slope)
            .map(|(velocity, slope)| {
                velocity.iter().zip(slope).map(|(velocity, slope)| 0.9 * velocity - pace * slope).collect()
            })
            .collect();
        let candidate = moved(point, &next);
        let (found, after) = slope_at(&candidate);
        if found < value {
            (*point, value, slope, velocity) = (candidate, found, after, next);
            pace *= 1.1;
        } else {
            pace *= 0.5;
            velocity.iter_mut().flatten().for_each(|value| *value = 0.0);
        }
    }
    value / first
}

/// What the units read with `Up` and with `Down` along the directions, side by side, all of about unit size.
fn all_readings(start: &Start, both: &Vectors) -> Vectors {
    let size = (WIDTH as f64).sqrt().recip();
    let length = (both.iter().map(|direction| dot(direction, direction)).sum::<f64>() / both.len() as f64).sqrt();
    let factor = (size * length).recip();
    let (up, down) = (read_along(&start.up, both), read_along(&start.down, both));
    up.into_iter()
        .zip(down)
        .map(|(up, down)| up.into_iter().chain(down).map(|value| factor * value).collect())
        .collect()
}

/// Mix the units of `start` by one orthogonal matrix, by which every sum of products of two weights stays, down the slope of a function
/// of what the units read, `present` before the mixing. The share of its first value that is gone.
fn mix(start: &mut Start, present: &Vectors, slope_in: impl Fn(&Vectors) -> (f64, Vectors)) -> f64 {
    // The point is the matrix; its slope is taken along turns, `A Q` with `A` skew.
    let mut mixing: Vectors =
        (0..HIDDEN).map(|row| (0..HIDDEN).map(|column| f64::from(u8::from(row == column))).collect()).collect();
    let slope_at = |mixing: &Vectors| {
        let readings = times(mixing, present);
        let (value, slope) = slope_in(&readings);
        let product = read_along(&slope, &readings);
        let turned = transposed(&product);
        let skew = product
            .iter()
            .zip(&turned)
            .map(|(row, turned)| row.iter().zip(turned).map(|(value, turned)| (value - turned) / 2.0).collect())
            .collect();
        (value, skew)
    };
    let moved = |mixing: &Vectors, turn: &Vectors| {
        let mut next = times(turn, mixing);
        next.iter_mut().zip(mixing).for_each(|(next, row)| add_scaled(next, 1.0, row));
        // Newton and Schulz: back to an orthogonal matrix.
        for _ in 0..4 {
            let gram = read_along(&next, &next);
            let change = times(&gram, &next);
            for (row, change) in next.iter_mut().zip(change) {
                row.iter_mut().zip(change).for_each(|(value, change)| *value = 1.5 * *value - 0.5 * change);
            }
        }
        next
    };
    let left = descend(&mut mixing, slope_at, moved);
    (start.up, start.down) = (times(&mixing, &start.up), times(&mixing, &start.down));
    1.0 - left
}

/// Mix the units until the sums of three readings of one wave (or of four waves) are those of `whole`.
pub(super) fn mix_until(start: &mut Start, whole: &Start, both: &Vectors, own: bool) -> f64 {
    let groups = groups(own);
    let target = sums(&all_readings(whole, both), &groups);
    let present = all_readings(start, both);
    mix(start, &present, |readings| distance(readings, &groups, &target, Wanted::Thirds))
}

/// Mix the units until the sums of two readings of one wave and one of the constant are those of `whole`.
pub(super) fn mix_until_mean(start: &mut Start, whole: &Start, both: &Vectors, mean: &[f64]) -> f64 {
    let mut directions = both.clone();
    directions.push(mean.to_vec());
    let target = mean_sums(&all_readings(whole, &directions));
    let present = all_readings(start, &directions);
    mix(start, &present, |readings| mean_distance(readings, &target))
}

/// The columns of a wave's eight readings when each matrix has one direction more, the constant, after its waves.
fn beside_mean() -> Groups {
    let shift = |column: usize| column + column / (4 * FREQUENCIES);
    groups(true).into_iter().map(|group| group.map(shift)).collect()
}

/// By reading of the constant (with `Up`, with `Down`) and wave: the sums of its products with two readings of the wave.
fn mean_sums(readings: &Vectors) -> Vec<f64> {
    let (groups, square, each) = (beside_mean(), READINGS * READINGS, readings[0].len() / 2);
    let weight = (readings.len() as f64).sqrt().recip();
    let mut sums = vec![0.0; 2 * FREQUENCIES * square];
    for unit in readings {
        for side in 0..2 {
            let mean = weight * unit[(side + 1) * each - 1];
            for (place, group) in groups.iter().enumerate() {
                let own = group.map(|column| unit[column]);
                for first in 0..READINGS {
                    let from = ((side * FREQUENCIES + place) * READINGS + first) * READINGS;
                    add_scaled(&mut sums[from..from + READINGS], mean * own[first], &own);
                }
            }
        }
    }
    sums
}

/// Half the squared distance of these sums from `target`, and its slope in the readings.
fn mean_distance(readings: &Vectors, target: &[f64]) -> (f64, Vectors) {
    let (groups, each) = (beside_mean(), readings[0].len() / 2);
    let weight = (readings.len() as f64).sqrt().recip();
    let missing: Vec<f64> = mean_sums(readings).iter().zip(target).map(|(sum, target)| sum - target).collect();
    let slope = |unit: &Vec<f64>| -> Vec<f64> {
        let mut slope = vec![0.0; unit.len()];
        for side in 0..2 {
            let at = (side + 1) * each - 1;
            for (place, group) in groups.iter().enumerate() {
                let own = group.map(|column| unit[column]);
                for first in 0..READINGS {
                    let from = ((side * FREQUENCIES + place) * READINGS + first) * READINGS;
                    let along = weight * dot(&missing[from..from + READINGS], &own);
                    slope[at] += own[first] * along;
                    slope[group[first]] += 2.0 * unit[at] * along;
                }
            }
        }
        slope
    };
    (dot(&missing, &missing) / 2.0, readings.iter().map(slope).collect())
}

/// Move the weights of the units of `start`, as little as the slope leads, until the sums over the units are those of `whole`.
pub(super) fn move_until(start: &mut Start, whole: &Start, both: &Vectors, wanted: Wanted) -> f64 {
    let groups = groups(true);
    let target = sums(&all_readings(whole, both), &groups);
    let turned = transposed(both);
    let split =
        |point: &Vectors| Start { rows: Vec::new(), up: point[..HIDDEN].to_vec(), down: point[HIDDEN..].to_vec() };
    let mut point: Vectors = start.up.iter().chain(&start.down).cloned().collect();
    let slope_at = |point: &Vectors| {
        let (value, slope) = distance(&all_readings(&split(point), both), &groups, &target, wanted);
        let part = |from: usize| -> Vectors { slope.iter().map(|row| row[from..from + both.len()].to_vec()).collect() };
        // `slope · directions`, up to the common factor of `all_readings`, which the pace takes up.
        let mut all = read_along(&part(0), &turned);
        all.extend(read_along(&part(both.len()), &turned));
        (value, all)
    };
    let moved = |point: &Vectors, step: &Vectors| {
        let mut next = point.clone();
        next.iter_mut().zip(step).for_each(|(next, step)| add_scaled(next, 1.0, step));
        next
    };
    let left = descend(&mut point, slope_at, moved);
    Start { rows: _, up: start.up, down: start.down } = split(&point);
    1.0 - left
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slope of the distance against its differences.
    #[test]
    fn the_slope_is_right() {
        let mut random = Random(5);
        let mut readings: Vectors = (0..6).map(|_| gaussian(&mut random, 8 * FREQUENCIES)).collect();
        let other: Vectors = (0..6).map(|_| gaussian(&mut random, 8 * FREQUENCIES)).collect();
        for own in [true, false] {
            let groups = groups(own);
            let target = sums(&other, &groups);
            for wanted in [Wanted::Seconds, Wanted::Thirds, Wanted::Both] {
                let (_, slope) = distance(&readings, &groups, &target, wanted);
                for (unit, column) in [(0, 3), (2, 100), (5, 383)] {
                    let mut at = |change: f64| {
                        readings[unit][column] += change;
                        let value = distance(&readings, &groups, &target, wanted).0;
                        readings[unit][column] -= change;
                        value
                    };
                    let difference = (at(1e-4) - at(-1e-4)) / 2e-4;
                    assert!(
                        (difference / slope[unit][column] - 1.0).abs() < 1e-4,
                        "{difference} {}",
                        slope[unit][column]
                    );
                }
            }
        }
    }

    /// The same for the sums with the constant.
    #[test]
    fn the_slope_with_the_constant_is_right() {
        let mut random = Random(6);
        let mut readings: Vectors = (0..6).map(|_| gaussian(&mut random, 8 * FREQUENCIES + 2)).collect();
        let target = mean_sums(&(0..6).map(|_| gaussian(&mut random, 8 * FREQUENCIES + 2)).collect());
        let (_, slope) = mean_distance(&readings, &target);
        for (unit, column) in [(0, 3), (1, 192), (2, 193), (5, 385)] {
            let mut at = |change: f64| {
                readings[unit][column] += change;
                let value = mean_distance(&readings, &target).0;
                readings[unit][column] -= change;
                value
            };
            let difference = (at(1e-4) - at(-1e-4)) / 2e-4;
            assert!((difference / slope[unit][column] - 1.0).abs() < 1e-4, "{difference} {}", slope[unit][column]);
        }
    }

    /// The mixed units keep every product of two and take over the products of three, without coming near the units they imitate.
    #[test]
    fn the_sums_come_out() -> Result<()> {
        let whole = framed("equal", 9)?;
        let both = directions(&Waves::of(&whole.rows), true);
        let alike = |first: &Vectors, second: &Vectors| correlation(&flat(first), &flat(second));
        let built = build("equal", "together-and-thirds", 9, None)?;
        assert!(built.kept > 0.95, "{}", built.kept);
        let maps = |start: &Start| read_along(&transposed(&start.down), &transposed(&start.up));
        assert!(alike(&maps(&built.start), &maps(&whole)) > 0.9999);
        assert!(alike(&built.start.up, &whole.up).abs() < 0.1);
        let own = groups(true);
        let thirds = |start: &Start| sums(&all_readings(start, &both), &own).1;
        assert!(correlation(&thirds(&built.start), &thirds(&whole)) > 0.95);
        let built = build("equal", "moments-own", 9, None)?;
        assert!(built.kept > 0.99, "{}", built.kept);
        assert!(correlation(&thirds(&built.start), &thirds(&whole)) > 0.98);
        assert!(alike(&built.start.up, &whole.up).abs() < 0.1);
        Ok(())
    }
}
