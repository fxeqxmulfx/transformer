//! S16 of `task.md`: how strong each multiplicative frequency is in a one-block network, to follow the
//! race of the frequencies from the first weights on.
//!
//! Unit `i` reads `u(a) + v(b)` and writes `w(q)` (`neurons.rs`). To second order the activation makes
//! `u v / 2` of it, so on the waves `A cos(kα + φ_u)`, `B cos(kβ + φ_v)`, `C cos(kγ + φ_w)` of frequency
//! `k` the unit adds `(A B C / 8) cos(φ_u − φ_v − φ_w)` to the clock's amplitude at `k`. The *drive* of
//! `k` is the sum of this over all units, `size` the sum of `A B C / 8` whatever the phases.

use crate::data::P;
use crate::explain::{Spectrum, Wave};
use crate::model::{self, Shape};
use crate::neurons;

const FREQUENCIES: usize = (P - 1) / 2;

/// One frequency of one checkpoint.
#[derive(Clone, Copy, Debug, Default)]
pub struct Strength {
    /// Its share of the power of the normalized rows of the 96 units, the constant included.
    pub table: f64,
    pub drive: f64,
    pub size: f64,
    /// The root of the summed squares over the units of the amplitudes of `u`, `v` and `w`.
    pub roles: [f64; 3],
}

/// The frequencies `1..=48` of a checkpoint.
pub fn strengths(params: &[f32], shape: Shape) -> Vec<Strength> {
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let rows = (0..P).map(|number| model::rms_norm(&weights[number * shape.width..][..shape.width])).collect();
    let shares = Spectrum::of(&rows).shares();
    let mut all: Vec<Strength> =
        (1..=FREQUENCIES).map(|frequency| Strength { table: shares[frequency], ..Strength::default() }).collect();
    for signals in neurons::signals(&weights, shape) {
        for (place, strength) in all.iter_mut().enumerate() {
            let waves = [0, 1, 2].map(|role| Wave::of(&signals[role], place + 1));
            let size = waves[0].amplitude * waves[1].amplitude * waves[2].amplitude / 8.0;
            strength.size += size;
            strength.drive += size * (waves[0].phase - waves[1].phase - waves[2].phase).cos();
            for (sum, wave) in strength.roles.iter_mut().zip(waves) {
                *sum += wave.amplitude * wave.amplitude;
            }
        }
    }
    for strength in &mut all {
        strength.roles = strength.roles.map(f64::sqrt);
    }
    all
}

pub const HEADER: &str = "run,epoch,frequency,table_share,drive,size,numerator,divisor,candidate,main";

/// One row for each frequency, `main` marking those with 5% of the units' strength (`explain`).
pub fn rows(run: &str, epoch: usize, params: &[f32], shape: Shape) -> Vec<String> {
    let main = crate::explain::main_frequencies(params, shape);
    let row = |(place, strength): (usize, &Strength)| {
        let Strength { table, drive, size, roles } = strength;
        let main = u8::from(main.contains(&(place + 1)));
        format!(
            "{run},{epoch},{},{table:.6e},{drive:.6e},{size:.6e},{:.6e},{:.6e},{:.6e},{main}",
            place + 1,
            roles[0],
            roles[1],
            roles[2]
        )
    };
    strengths(params, shape).iter().enumerate().map(row).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// The shares of the frequencies and of the constant add up to 1, the drive is at most the size, and
    /// it is the coefficient of `cos(2πk(i − j − l)/96)` in the sum of the units' `u v w / 2`.
    #[test]
    fn the_drive_is_the_clock_to_second_order() {
        let shape = Shape::new(12, 1, 16);
        let params = data::initial(11, 12, 1, 16);
        let all = strengths(&params, shape);
        assert!(all.iter().all(|strength| strength.drive.abs() <= strength.size));
        assert!(all.iter().map(|strength| strength.table).sum::<f64>() < 1.0);
        let weights: Vec<f64> = params.iter().map(|&value| f64::from(value)).collect();
        let signals = neurons::signals(&weights, shape);
        let order = P - 1;
        for frequency in [1, 5, 48] {
            let mut sum = 0.0;
            for i in 0..order {
                for j in 0..order {
                    for l in 0..order {
                        let offset = (frequency * (i + 2 * order - j - l)) % order;
                        let wave = (std::f64::consts::TAU * offset as f64 / order as f64).cos();
                        sum += wave * signals.iter().map(|[u, v, w]| u[i] * v[j] * w[l] / 2.0).sum::<f64>();
                    }
                }
            }
            let weight = if frequency == 48 { 1.0 } else { 2.0 };
            let coefficient = weight * sum / (order * order * order) as f64;
            // At frequency 48 the three waves are signs, and their product is not halved twice.
            let expected = if frequency == 48 { 4.0 } else { 1.0 } * all[frequency - 1].drive;
            assert!((coefficient - expected).abs() < 1e-9, "{frequency}: {coefficient} {expected}");
        }
    }
}
