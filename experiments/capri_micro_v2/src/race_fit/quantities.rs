//! The quantities of a wave that can be read off the weights of a network and that keep the symmetries of the race:
//! nothing changes when the units are put in another order or when `x → 1/x` conjugates every wave.

use super::*;
use std::io::Write;

/// The columns of `read` after the arm, the start, the epoch and the frequency.
pub const NAMES: [&str; 62] = [
    // What the network holds of the wave: its share of the rows' power, `Σ A B C / 8` and the drive.
    "row_power", "size", "drive",
    // Of the rows alone: `e·e` (more cosine than sine), its square (circle or line), `e* J e` squared, how few channels
    // hold the wave, the constant along the wave and along its quarter turn, the row of 0 along it, and the planes of
    // the doubled and of the mirrored wave.
    "cosine_excess", "ellipticity", "turn_square", "channel_peak", "constant_along", "constant_turned",
    "constant_along_square", "constant_turned_square", "zero_along", "doubled_plane", "mirrored_plane",
    // Sums over the units of powers of the amplitudes of `u`, `v`, `w`.
    "u_square", "v_square", "w_square", "u_fourth", "v_fourth", "w_fourth", "uv_square", "uw_square", "vw_square",
    "pace", "uvw_square", "participation",
    // Copies: `Re Σ u w̄` and so on, of two waves at a time, with and without conjugation.
    "copy_uw", "copy_vw", "copy_uv", "twist_uw", "twist_vw", "twist_uv", "copy_uw_side", "copy_vw_side",
    "copy_uv_side",
    // Copies weighted by the unit's constant input, which the square of the activation turns into copies.
    "bent_copy_uw", "bent_copy_vw", "bent_copy_uv",
    // The square of the activation sends the wave to its double: `Re Σ u² w̄₂`, `Re Σ v² w̄₂`, `Re Σ u v w̄₂`.
    "doubling_u", "doubling_v", "doubling_uv",
    // The drive of units weighted by one over the power of all that they read and write.
    "fair_drive",
    // Crowding: the power of the overlaps of the wave, or of its quarter turn, with the 46 others, over its own; the same
    // for what the units read and write of it (`crowd_uw`: the copies of this wave that come out in the others).
    "crowd_rows", "crowd_turned", "crowd_uu", "crowd_uv", "crowd_uw", "crowd_vu", "crowd_vv", "crowd_vw", "crowd_wu",
    "crowd_wv", "crowd_ww",
    // `Σ |u|²` over the units, weighted by the power of all that they read as `a`, as `b` and write, and so on.
    "u_in_u", "u_in_v", "u_in_w", "v_in_u", "v_in_v", "v_in_w", "w_in_u", "w_in_v", "w_in_w",
];

fn times(first: Complex, second: Complex) -> Complex {
    (first.0 * second.0 - first.1 * second.1, first.0 * second.1 + first.1 * second.0)
}

/// `first` times the conjugate of `second`.
fn against(first: Complex, second: Complex) -> Complex {
    times(first, (second.0, -second.1))
}

fn total(values: impl Iterator<Item = Complex>) -> Complex {
    values.fold((0.0, 0.0), |sum, value| (sum.0 + value.0, sum.1 + value.1))
}

fn square(value: Complex) -> f64 {
    value.0 * value.0 + value.1 * value.1
}

/// The waves of the rows and of what the units read and write.
pub struct Waves {
    /// `e_k` for `k = 0..=48`, of 128 channels.
    rows: Vec<Vec<Complex>>,
    /// The normalized row of 0.
    zero: Vec<f64>,
    /// `u`, `v` and `w` at `k = 0..=48`, of 128 units.
    roles: [Vec<Vec<Complex>>; 3],
}

/// `(J r)_c`: the pairs `(x, y)` of channels become `(−y, x)`.
fn turned(wave: &[Complex]) -> Vec<Complex> {
    wave.chunks_exact(2).flat_map(|pair| [(-pair[1].0, -pair[1].1), pair[0]]).collect()
}

impl Waves {
    pub fn of(weights: &[f32]) -> Self {
        let shape = shape();
        let row = |number: usize| {
            let row: Vec<f64> = weights[number * WIDTH..][..WIDTH].iter().map(|&value| f64::from(value)).collect();
            crate::model::rms_norm(&row)
        };
        let ordered: Vec<f64> = numbers_by_logarithm().into_iter().flat_map(row).collect();
        let rows = amplitudes(&ordered, WIDTH);
        let (up, down) = (&weights[shape.up(0)..shape.down(0)], &weights[shape.down(0)..]);
        let read = |wave: &[Complex]| {
            let mut out = vec![(0.0, 0.0); HIDDEN];
            for (value, line) in wave.iter().zip(up.chunks_exact(HIDDEN)) {
                for (sum, &weight) in out.iter_mut().zip(line) {
                    sum.0 += value.0 * f64::from(weight);
                    sum.1 += value.1 * f64::from(weight);
                }
            }
            out
        };
        let write = |wave: &[Complex]| {
            down.chunks_exact(WIDTH)
                .map(|line| {
                    total(wave.iter().zip(line).map(|(value, &weight)| {
                        let weight = f64::from(weight);
                        (value.0 * weight, value.1 * weight)
                    }))
                })
                .collect()
        };
        let roles = [
            rows.iter().map(|wave| read(wave)).collect(),
            rows.iter().map(|wave| read(&turned(wave))).collect(),
            rows.iter().map(|wave| write(wave)).collect(),
        ];
        Self { rows, zero: row(0), roles }
    }

    /// The wave `frequency` of `waves`, folded back into `0..=48` by conjugation.
    fn folded(waves: &[Vec<Complex>], frequency: usize) -> Vec<Complex> {
        let frequency = frequency % ORDER;
        if frequency <= FREQUENCIES {
            return waves[frequency].clone();
        }
        waves[ORDER - frequency].iter().map(|value| (value.0, -value.1)).collect()
    }

    /// The power of the two parts of `first` in the plane of `second`, both of length one.
    fn shared_plane(first: &[Complex], second: &[Complex]) -> f64 {
        let along = total(first.iter().zip(second).map(|(&first, &second)| against(first, second)));
        let across = total(first.iter().zip(second).map(|(&first, &second)| times(first, second)));
        (square(along) + square(across)) / (power(first) * power(second))
    }

    /// The columns `NAMES` of one frequency.
    pub fn quantities(&self, frequency: usize) -> Vec<f64> {
        let wave = &self.rows[frequency];
        let length = power(wave);
        let own = total(wave.iter().map(|&value| times(value, value)));
        let turn = total(turned(wave).iter().zip(wave).map(|(&turned, &value)| against(turned, value)));
        let along = |row: &[Complex], wave: &[Complex]| {
            total(row.iter().zip(wave).map(|(row, value)| (row.0 * value.0, row.0 * value.1)))
        };
        let constant = &self.rows[0];
        let (straight, across) = (along(constant, wave), along(constant, &turned(wave)));
        let zero: Vec<Complex> = self.zero.iter().map(|&value| (value, 0.0)).collect();
        let [u, v, w] = [0, 1, 2].map(|role| &self.roles[role][frequency]);
        let [u_rest, v_rest, _] = [0, 1, 2].map(|role| &self.roles[role][0]);
        let w_rest = &self.roles[2][0];
        let double = Self::folded(&self.roles[2], 2 * frequency);
        let units = 0..HIDDEN;
        let sum = |value: &dyn Fn(usize) -> f64| units.clone().map(value).sum::<f64>();
        let size = |unit: usize| (square(u[unit]) * square(v[unit]) * square(w[unit])).sqrt() / 8.0;
        let drive = |unit: usize| against(u[unit], times(v[unit], w[unit])).0 / 8.0;
        let sizes = sum(&size);
        let copy = |first: &[Complex], second: &[Complex]| {
            total(first.iter().zip(second).map(|(&first, &second)| against(first, second)))
        };
        let twist = |first: &[Complex], second: &[Complex]| {
            total(first.iter().zip(second).map(|(&first, &second)| times(first, second)))
        };
        let bent = |unit: usize| u_rest[unit].0 + v_rest[unit].0;
        let content = |role: usize, unit: usize| {
            self.roles[role][1..].iter().map(|wave| square(wave[unit])).sum::<f64>()
        };
        let pairs = [
            sum(&|unit| square(u[unit]) * square(v[unit])),
            sum(&|unit| square(u[unit]) * square(w[unit])),
            sum(&|unit| square(v[unit]) * square(w[unit])),
        ];
        let crowd = |own: &[Complex], waves: &[Vec<Complex>]| {
            let power_of = |other: usize| {
                let other = &waves[other];
                square(copy(own, other)) + square(twist(own, other))
            };
            (1..FREQUENCIES).filter(|&other| other != frequency).map(power_of).sum::<f64>() / power(own)
        };
        let mut values = vec![
            length,
            sizes,
            sum(&drive),
            own.0 / length,
            square(own) / (length * length),
            turn.1 * turn.1 / (length * length),
            wave.iter().map(|&value| square(value).powi(2)).sum::<f64>() / (length * length),
            straight.0,
            across.0,
            square(straight),
            square(across),
            along(&zero, wave).0,
            Self::shared_plane(wave, &Self::folded(&self.rows, 2 * frequency)),
            Self::shared_plane(wave, &Self::folded(&self.rows, FREQUENCIES + ORDER - frequency)),
            power(u),
            power(v),
            power(w),
            sum(&|unit| square(u[unit]).powi(2)),
            sum(&|unit| square(v[unit]).powi(2)),
            sum(&|unit| square(w[unit]).powi(2)),
            pairs[0],
            pairs[1],
            pairs[2],
            pairs.iter().sum(),
            sum(&|unit| size(unit).powi(2)),
            sizes * sizes / sum(&|unit| size(unit).powi(2)),
            copy(u, w).0,
            copy(v, w).0,
            copy(u, v).0,
            twist(u, w).0,
            twist(v, w).0,
            twist(u, v).0,
            copy(u, w).1.powi(2),
            copy(v, w).1.powi(2),
            copy(u, v).1.powi(2),
            sum(&|unit| bent(unit) * against(u[unit], w[unit]).0),
            sum(&|unit| bent(unit) * against(v[unit], w[unit]).0),
            sum(&|unit| w_rest[unit].0 * against(u[unit], v[unit]).0),
            sum(&|unit| against(times(u[unit], u[unit]), double[unit]).0),
            sum(&|unit| against(times(v[unit], v[unit]), double[unit]).0),
            sum(&|unit| against(times(u[unit], v[unit]), double[unit]).0),
            sum(&|unit| drive(unit) / (content(0, unit) + content(1, unit)) / content(2, unit)),
        ];
        values.extend([crowd(wave, &self.rows), crowd(&turned(wave), &self.rows)]);
        for own in 0..3 {
            values.extend((0..3).map(|other| crowd(&self.roles[own][frequency], &self.roles[other])));
        }
        for own in 0..3 {
            let own = &self.roles[own][frequency];
            values.extend((0..3).map(|other| sum(&|unit| square(own[unit]) * content(other, unit))));
        }
        assert_eq!(values.len(), NAMES.len());
        values
    }
}

/// `fit read DIR OUT.csv FROM COUNT`: the quantities of the 48 waves in every checkpoint there is of the starts.
pub fn read(directory: &Path, out: &Path, seeds: std::ops::Range<u32>) -> Result<()> {
    let mut jobs = Vec::new();
    for seed in seeds {
        for arm in ARMS {
            let start = (arm == Arm::First).then_some(0);
            let saved = arm.saved().iter().copied().chain([300]);
            let there = saved.filter(|&epoch| arm.file(directory, seed, epoch).exists());
            jobs.extend(start.into_iter().chain(there).map(|epoch| (seed, arm, epoch)));
        }
    }
    let one = |&(seed, arm, epoch): &(u32, Arm, usize)| -> Result<String> {
        let waves = Waves::of(&weights_at(directory, arm, seed, epoch)?);
        let mut text = String::new();
        for frequency in 1..=FREQUENCIES {
            let values: Vec<String> = waves.quantities(frequency).iter().map(|value| format!("{value:.4e}")).collect();
            text += &format!("{},{seed},{epoch},{frequency},{}\n", arm.name(), values.join(","));
        }
        Ok(text)
    };
    let mut output = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(output, "arm,start,epoch,frequency,{}", NAMES.join(","))?;
    for jobs in jobs.chunks(3) {
        let blocks: Vec<Result<String>> = std::thread::scope(|scope| {
            let workers: Vec<_> = jobs.iter().map(|job| scope.spawn(move || one(job))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker reads its file")).collect()
        });
        for block in blocks {
            output.write_all(block?.as_bytes())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(first: f64, second: f64) -> bool {
        (first - second).abs() <= 1e-6 * first.abs().max(second.abs()).max(1e-3)
    }

    /// The drive, the size and the roles are those of `waves.rs`.
    #[test]
    fn the_drive_is_that_of_the_first_round() {
        let weights = data::initial(3, WIDTH, 1, HIDDEN);
        let (waves, expected) = (Waves::of(&weights), crate::waves::strengths(&weights, shape()));
        for frequency in [1, 20, 47] {
            let (values, expected) = (waves.quantities(frequency), expected[frequency - 1]);
            assert!(close(values[1], expected.size) && close(values[2], expected.drive), "{frequency}");
            assert!(close(values[14], expected.roles[0].powi(2)) && close(values[16], expected.roles[2].powi(2)));
        }
    }

    /// `x → x^m` moves the quantities from the frequency `mk` to `k`; `x → 1/x` changes nothing.
    #[test]
    fn a_power_map_moves_the_quantities() {
        let weights = data::initial(4, WIDTH, 1, HIDDEN);
        let numbers = numbers_by_logarithm();
        let before = Waves::of(&weights);
        for exponent in [5, ORDER - 1] {
            let mut moved = weights.clone();
            for (time, &number) in numbers.iter().enumerate() {
                let from = numbers[exponent * time % ORDER];
                moved[number * WIDTH..][..WIDTH].copy_from_slice(&weights[from * WIDTH..][..WIDTH]);
            }
            let after = Waves::of(&moved);
            for frequency in [1, 7, 30] {
                // The new row at t is the old one at 5t: the old wave k is the new wave 5k.
                let target = exponent * frequency % ORDER;
                let target = target.min(ORDER - target);
                let (first, second) = (before.quantities(frequency), after.quantities(target));
                for ((first, second), name) in first.iter().zip(&second).zip(NAMES) {
                    assert!(close(*first, *second), "{name} {frequency}: {first} {second}");
                }
            }
        }
    }
}
