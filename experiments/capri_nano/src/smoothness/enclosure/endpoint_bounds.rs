//! Lower bounds from exact-real initial and final gradients and losses.
//! No Hessian is sampled. The final column also uses off-segment points
//! and is a lower bound for an ambient gradient Lipschitz constant only.
use super::{Interval, Network, SCALE, Task, endpoints, selected_seeds, squared_norm, start};
use crate::comparison::checkpoint_epoch;
use crate::{Outcome, list};
use std::path::Path;
pub(in crate::smoothness) mod chords;

fn absolute(value: Interval) -> Interval {
    if value.lower() >= 0 {
        value
    } else if value.upper() <= 0 {
        -value
    } else {
        Interval::new(0, (-value.lower()).max(value.upper()))
    }
}

// Avoid an out-of-range squared inverse root at small arguments.
fn root_point(units: i128) -> Interval {
    assert!(units >= 0);
    if units == 0 {
        return Interval::ZERO;
    }
    let mut scaled = units;
    let mut divisor = 1_i128;
    while scaled < SCALE {
        scaled *= 4;
        divisor *= 2;
    }
    let value = Interval::point(scaled);
    (value * value.inverse_root()).divide(divisor)
}

fn root(value: Interval) -> Interval {
    Interval::new(root_point(value.lower()).lower(), root_point(value.upper()).upper())
}

#[derive(Debug)]
struct Bounds {
    secant: Interval,
    projected: Interval,
    integrated: Interval,
    ambient: Interval,
    mean: Interval,
    imbalance: Interval,
}

fn from_moments(square: Interval, change: Interval, projection: Interval, weighted: Interval) -> Outcome<Bounds> {
    if square.lower() <= 0 {
        return Err("unresolved or stationary starting gradient".into());
    }
    // Keep the denominator near one even at late checkpoints.
    let mut factor = 1_i128;
    while square.lower() * factor < SCALE / 2 {
        factor *= 2;
    }
    let inverse = square.times(factor).reciprocal();
    let distance = change.times(factor) * inverse;
    let mean = projection.times(factor) * inverse;
    let imbalance = (weighted - projection).times(factor) * inverse;
    let difference = absolute(imbalance);
    let extra = imbalance.square();
    Ok(Bounds {
        secant: root(distance),
        projected: difference + root(extra + mean.square()),
        integrated: root(distance + extra.times(3)),
        ambient: difference + root(distance + extra),
        mean,
        imbalance,
    })
}

fn bounds(first: &[Interval], second: &[Interval], loss_change: Interval) -> Outcome<Bounds> {
    assert_eq!(first.len(), second.len());
    let square = squared_norm(first);
    let mut change = Interval::ZERO;
    let mut projection = Interval::ZERO;
    for (&before, &after) in first.iter().zip(second) {
        let difference = before - after;
        change += difference.square();
        projection += before * difference;
    }
    from_moments(square, change, projection, (loss_change + square).times(2))
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<String>(arguments, "epochs", "0");
    let steps = list::<usize>(arguments, "steps", "1")[0];
    let radius = list::<i128>(arguments, "radius_units", "0")[0];
    if !(0..=SCALE).contains(&radius) || epochs.is_empty() || steps == 0 {
        return Err("expected a radius in [0,1], a starting epoch and positive steps".into());
    }
    println!(concat!(
        "seed,start_epoch,step,radius_units,scale,projected_change_lower,projected_change_upper,",
        "imbalance_lower,imbalance_upper,secant_lower,secant_upper,",
        "projected_lower,projected_upper,integrated_lower,integrated_upper,ambient_lower,ambient_upper"
    ));
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        let training = Task::Addition.split(seed).0;
        for selected in &epochs {
            let epoch = checkpoint_epoch(&folder, seed, selected)?;
            let mut weights = start(&folder, seed, epoch, radius)?;
            let mut current = Network::new(&weights).training(&training);
            for step in 0..steps {
                for (weight, &change) in weights.iter_mut().zip(&current.gradient) {
                    *weight = *weight - change;
                }
                let next = Network::new(&weights).training(&training);
                let result = bounds(&current.gradient, &next.gradient, next.loss - current.loss)?;
                println!(
                    "{seed},{epoch},{step},{radius},{SCALE},{},{},{},{},{},{}",
                    endpoints(result.mean),
                    endpoints(result.imbalance),
                    endpoints(result.secant),
                    endpoints(result.projected),
                    endpoints(result.integrated),
                    endpoints(result.ambient),
                );
                current = next;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smoothness::PARAMETERS;

    fn checks(value: Interval, expected: i128) {
        assert!(value.lower() <= expected && expected <= value.upper());
        assert!(value.upper() - value.lower() < 1000);
    }

    #[test]
    fn small_and_large_square_roots_keep_the_binary_scale() {
        for exponent in 0..=60 {
            let point = Interval::point(1 << (2 * exponent));
            let result = root(point);
            let expected = 1 << (48 + exponent);
            assert!(result.lower() <= expected && expected <= result.upper());
        }
        assert_eq!(root(Interval::ZERO), Interval::ZERO);
        let mixed = root(Interval::new(0, SCALE / 4));
        assert_eq!(mixed.lower(), 0);
        assert!(mixed.upper() >= SCALE / 2);
    }

    #[test]
    fn a_quadratic_with_constant_hessian_attains_the_secant_bound() {
        // F(x) = x² at x = 1, so the unit step moves to -1.
        let mut first = vec![Interval::ZERO; PARAMETERS];
        let mut last = first.clone();
        first[0] = Interval::ONE.times(2);
        last[0] = -first[0];
        let result = bounds(&first, &last, Interval::ZERO).unwrap();
        for value in [result.secant, result.projected, result.integrated, result.ambient] {
            checks(value, 2 * SCALE);
        }
        checks(result.imbalance, 0);
        let tiny = Interval::point(SCALE >> 60);
        let rescaled = from_moments(tiny, tiny.times(4), tiny.times(2), tiny.times(2)).unwrap();
        checks(rescaled.ambient, 2 * SCALE);
        assert!(from_moments(Interval::ZERO, tiny, tiny, tiny).is_err());
    }

    #[test]
    fn a_tent_derivative_attains_the_projected_bound_with_equal_endpoints() {
        // The gradient along the unit step is 1 - min(t, 1-t).
        // It integrates to 3/4 and its exact Lipschitz constant is one.
        let mut first = vec![Interval::ZERO; PARAMETERS];
        first[0] = Interval::ONE;
        let direct = bounds(&first, &first, -Interval::ONE.times(3).divide(4)).unwrap();
        checks(direct.secant, 0);
        checks(direct.projected, SCALE);
        checks(direct.ambient, SCALE);
        checks(direct.integrated.square(), 3 * SCALE / 4);
        let reversed = bounds(&first, &first, -Interval::ONE.times(5).divide(4)).unwrap();
        checks(reversed.projected, SCALE);
        checks(reversed.ambient, SCALE);
        checks(reversed.imbalance, -SCALE / 2);
    }

    #[test]
    fn a_change_orthogonal_to_the_step_requires_the_vector_bound() {
        let mut first = vec![Interval::ZERO; PARAMETERS];
        first[0] = Interval::ONE;
        let mut second = first.clone();
        second[1] = Interval::ONE.times(2);
        let result = bounds(&first, &second, -Interval::ONE).unwrap();
        checks(result.projected, 0);
        checks(result.secant, 2 * SCALE);
        checks(result.integrated, 2 * SCALE);
        checks(result.ambient, 2 * SCALE);
    }
}
