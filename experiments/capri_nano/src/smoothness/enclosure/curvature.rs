//! Bound changes of the full real gradient on the line from a starting
//! point to its unit GD update. All comparisons use integer endpoints.
use super::network::{line_gradient, taylor_gradient};
use super::{Interval, Network, SCALE, Task, endpoints, selected_seeds, squared_norm, start};
use crate::comparison::checkpoint_epoch;
use crate::data::Row;
use crate::{Outcome, list};
use std::path::Path;

#[derive(Debug)]
struct Curvature {
    gradient_square: Interval,
    maximum_product_square: Interval,
    maximum_quadratic: Interval,
    weighted_quadratic: Interval,
}

fn maximum(previous: Option<Interval>, next: Interval) -> Interval {
    match previous {
        Some(before) => Interval::new(before.lower().max(next.lower()), before.upper().max(next.upper())),
        None => next,
    }
}

fn enclose(weights: &[Interval], rows: &[Row], subdivisions: i128, order: usize) -> Outcome<Curvature> {
    let derivative = match order {
        1 => line_gradient,
        3 => taylor_gradient,
        _ => return Err("choose order=1 or order=3".into()),
    };
    if !(1..=1_000_000).contains(&subdivisions) {
        return Err("choose between 1 and 1000000 subdivisions".into());
    }
    let gradient = Network::new(weights).training(rows).gradient;
    let gradient_square = squared_norm(&gradient);
    if gradient_square.lower() <= 0 {
        return Err("unresolved or stationary starting gradient".into());
    }
    let direction: Vec<_> = gradient.iter().map(|value| value.divide(2 * subdivisions)).collect();
    let mut maximum_product_square = None;
    let mut maximum_quadratic = None;
    let mut weighted_quadratic = Interval::ZERO;
    for index in 0..subdivisions {
        // Local coordinate -1 goes to the later endpoint, +1 to the earlier
        // one. The derivative is therefore H g / (2 * subdivisions).
        let center: Vec<_> =
            weights.iter().zip(&direction).map(|(&weight, &change)| weight - change.times(2 * index + 1)).collect();
        let (_, slopes) = derivative(&center, &direction, rows)?;
        let mut product_square = Interval::ZERO;
        let mut quadratic = Interval::ZERO;
        for (slope, &component) in slopes.iter().zip(&gradient) {
            let product = slope.times(2 * subdivisions);
            product_square += product.square();
            quadratic += component * product;
        }
        maximum_product_square = Some(maximum(maximum_product_square, product_square));
        maximum_quadratic = Some(maximum(maximum_quadratic, quadratic));
        // Integrate twice the weight (1 - time) exactly on this subinterval.
        let numerator = 2 * (subdivisions - index) - 1;
        weighted_quadratic += quadratic.divide(subdivisions * subdivisions).times(numerator);
    }
    Ok(Curvature {
        gradient_square,
        maximum_product_square: maximum_product_square.unwrap(),
        maximum_quadratic: maximum_quadratic.unwrap(),
        weighted_quadratic,
    })
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<String>(arguments, "epochs", "terminal");
    let subdivisions = list::<i128>(arguments, "subdivisions", "1")[0];
    let order = list::<usize>(arguments, "order", "1")[0];
    let radius = list::<i128>(arguments, "radius_units", "0")[0];
    if !(0..=SCALE).contains(&radius) || epochs.is_empty() {
        return Err("expected a radius in [0,1] and at least one starting epoch".into());
    }
    println!(concat!(
        "seed,epoch,subdivisions,radius_units,scale,gradient_squared_lower,gradient_squared_upper,",
        "maximum_product_squared_lower,maximum_product_squared_upper,maximum_quadratic_lower,maximum_quadratic_upper,",
        "weighted_quadratic_lower,weighted_quadratic_upper,lipschitz_at_most_one,half_descent,strict_descent,order"
    ));
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        let training = Task::Addition.split(seed).0;
        for selected in &epochs {
            let epoch = checkpoint_epoch(&folder, seed, selected)?;
            let weights = start(&folder, seed, epoch, radius)?;
            let bounds = enclose(&weights, &training, subdivisions, order)?;
            let lower = bounds.gradient_square.lower();
            println!(
                "{seed},{epoch},{subdivisions},{radius},{SCALE},{},{},{},{},{},{},{},{order}",
                endpoints(bounds.gradient_square),
                endpoints(bounds.maximum_product_square),
                endpoints(bounds.maximum_quadratic),
                endpoints(bounds.weighted_quadratic),
                bounds.maximum_product_square.upper() <= lower,
                bounds.weighted_quadratic.upper() <= lower,
                bounds.weighted_quadratic.upper() < 2 * lower,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::initial;
    use super::*;

    #[test]
    fn the_integrated_quadratic_bounds_agree_with_independent_endpoint_losses() {
        let rows = [[0, 0, 0], [12, 5, 17], [96, 96, 95]];
        let weights: Vec<_> = initial::weights(421).into_iter().map(|value| value.times(2048)).collect();
        let start = Network::new(&weights).training(&rows);
        let end: Vec<_> = weights.iter().zip(&start.gradient).map(|(&weight, &change)| weight - change).collect();
        let finish = Network::new(&end).training(&rows);
        let recovered = (finish.loss - start.loss + squared_norm(&start.gradient)).times(2);
        for (subdivisions, order) in [(1, 1), (2, 1), (5, 1), (1, 3), (3, 3)] {
            let result = enclose(&weights, &rows, subdivisions, order).unwrap();
            let weighted = result.weighted_quadratic;
            assert!(weighted.lower() <= recovered.upper() && recovered.lower() <= weighted.upper());
            assert!(weighted.upper() <= result.maximum_quadratic.upper() + subdivisions * subdivisions);
            assert!(weighted.upper() < result.gradient_square.lower());
        }
        assert!(enclose(&weights, &rows, 0, 1).is_err());
        assert!(enclose(&weights, &rows, 1_000_001, 1).is_err());
        assert!(enclose(&weights, &rows, 1, 2).is_err());
        assert!(enclose(&vec![Interval::ZERO; weights.len()], &rows, 1, 3).is_err());
    }
}
