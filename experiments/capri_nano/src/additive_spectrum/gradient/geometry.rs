//! Bounds in the output and parameter spaces of an addition checkpoint.
use super::{PAIRS, Profile, Wave};
use crate::Outcome;
use crate::data::P;
use std::f64::consts::TAU;

pub(super) fn norm(values: &[f64]) -> f64 {
    dot(values, values).sqrt()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter().zip(right).map(|(first, second)| first * second).sum()
}

pub(super) struct Separation {
    pub(super) signal: f64,
    pub(super) remainder: f64,
    pub(super) cosine: f64,
    pub(super) lower: f64,
}

/// Minimize the norm of signal + scale * remainder over nonnegative
/// scales. Use the minimizing vector directly to avoid subtracting
/// nearly equal squared lengths when cancellation is strong.
pub(super) fn separate(signal: &[f64], remainder: &[f64], total: &[f64]) -> Outcome<Separation> {
    let squared = dot(remainder, remainder);
    let product = dot(signal, remainder);
    let scale = if squared == 0.0 { 0.0 } else { (-product / squared).max(0.0) };
    let minimum: Vec<_> = signal.iter().zip(remainder).map(|(first, second)| first + scale * second).collect();
    let lower = norm(&minimum);
    let tolerance = 1e-10 * (1.0 + norm(total));
    if signal.len() != total.len()
        || signal.iter().zip(remainder).zip(total).any(|((first, second), gradient)| {
            !(first + second - gradient).is_finite() || (first + second - gradient).abs() > tolerance
        })
        || !lower.is_finite()
        || lower > norm(total) + tolerance
    {
        return Err("the two pullbacks do not reconstruct the gradient or its lower bound failed".into());
    }
    let signal = norm(signal);
    let remainder = squared.sqrt();
    let cosine = if signal * remainder > 0.0 { product / (signal * remainder) } else { 0.0 };
    Ok(Separation { signal, remainder, cosine, lower })
}

/// Minus the directional derivative for increasing each cosine of the
/// class offset. Normalize by the mean probability of an incorrect class.
pub(super) fn forces(average: &Profile, wrong: f64) -> Outcome<[f64; PAIRS]> {
    if !wrong.is_finite() || wrong <= 0.0 || (wrong + average[0]).abs() > 1e-12 {
        return Err("inconsistent training probability mass".into());
    }
    let mut result = [0.0; PAIRS];
    let floor = 1.0 - (TAU / P as f64).cos();
    for (index, force) in result.iter_mut().enumerate() {
        let wave = Wave::new(index + 1);
        let weighted: f64 = (1..P).map(|offset| average[offset] * (1.0 - wave.cosine[offset])).sum();
        if (weighted + P as f64 * wave.transform(average).real).abs() > 1e-12 {
            return Err("cosine derivative differs from the Fourier coefficient".into());
        }
        *force = weighted / wrong;
        if !force.is_finite() || *force < floor - 1e-12 || *force > 2.0 + 1e-12 {
            return Err("cosine derivative falls outside the character bounds".into());
        }
    }
    if (result.iter().sum::<f64>() - P as f64 / 2.0).abs() > 1e-10 {
        return Err("cosine derivatives violate the character sum identity".into());
    }
    Ok(result)
}

pub(super) struct Competition {
    pub(super) maximum: f64,
    pub(super) upper: f64,
}

/// Work with the cotangents r = probabilities - label. For each row
/// the largest rival's probability minus r[0] reaches one exactly at a
/// tie. Bound both signs of an offset by separate even and odd extrema.
pub(super) fn competition(rows: &[Profile]) -> Outcome<Competition> {
    let mut even = [0.0_f64; PAIRS];
    let mut odd = [0.0_f64; PAIRS];
    let mut maximum = 0.0_f64;
    for row in rows {
        if !row.iter().all(|value| value.is_finite()) || row.iter().sum::<f64>().abs() > 1e-12 {
            return Err("invalid score derivative".into());
        }
        for offset in 1..=PAIRS {
            let first = row[offset];
            let second = row[P - offset];
            maximum = maximum.max(first.max(second) - row[0]);
            even[offset - 1] = even[offset - 1].max(0.5 * (first + second) - row[0]);
            odd[offset - 1] = odd[offset - 1].max(0.5 * (first - second).abs());
        }
    }
    let upper = even.into_iter().zip(odd).map(|(first, second)| first + second).fold(0.0, f64::max);
    if maximum > upper + 1e-12 {
        return Err("rival probability bound failed".into());
    }
    Ok(Competition { maximum, upper })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_correlation_cancellation_and_zero_remainder() -> Outcome {
        let signal = [3.0, 4.0];
        let acute = separate(&signal, &[1.0, 0.0], &[4.0, 4.0])?;
        assert_eq!(acute.lower, 5.0);
        assert_eq!(separate(&signal, &[0.0, -1.0], &[3.0, 3.0])?.lower, 3.0);
        assert_eq!(separate(&signal, &[-3.0, -4.0], &[0.0, 0.0])?.lower, 0.0);
        assert_eq!(separate(&signal, &[0.0, 0.0], &signal)?.lower, 5.0);
        assert!(separate(&signal, &[0.0, 0.0], &[3.0, 5.0]).is_err());
        Ok(())
    }

    #[test]
    fn every_rival_gives_positive_cosine_derivatives_and_the_same_sum() -> Outcome {
        for offset in 1..P {
            let mut row = [0.0; P];
            row[0] = -0.5;
            row[offset] = 0.5;
            let values = forces(&row, 0.5)?;
            assert!(values.iter().all(|value| *value > 0.0));
            let competition = competition(&[row])?;
            assert_eq!(competition.maximum, 1.0);
            assert_eq!(competition.upper, 1.0);
        }
        let mut uniform = [1.0 / P as f64; P];
        uniform[0] -= 1.0;
        let values = forces(&uniform, -uniform[0])?;
        assert!(values.iter().all(|value| (value - P as f64 / (P - 1) as f64).abs() < 1e-12));
        Ok(())
    }
}
