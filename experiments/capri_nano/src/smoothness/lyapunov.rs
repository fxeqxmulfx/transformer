//! Finite-horizon descent of the loss and a gradient-corrected energy.
use super::*;

#[derive(Clone, Copy)]
struct Point {
    loss: f64,
    scaled_gradient_square: f64,
}

struct Descent {
    violations: usize,
    smallest_drop: f64,
    weakest_ratio: f64,
    weakest_start: usize,
}

impl Descent {
    fn new() -> Self {
        Self { violations: 0, smallest_drop: f64::INFINITY, weakest_ratio: f64::INFINITY, weakest_start: 0 }
    }

    fn observe(&mut self, start: usize, drop: f64, total: f64) {
        self.violations += usize::from(drop <= 0.0);
        self.smallest_drop = self.smallest_drop.min(drop);
        if total > 0.0 && drop / total < self.weakest_ratio {
            self.weakest_ratio = drop / total;
            self.weakest_start = start;
        }
    }
}

/// For every start, E(start) > E(end) requires loss_drop > coefficient * gradient_drop.
/// Intersect the resulting open half-lines, including the constant-constraint case.
fn check(points: &[Point], horizon: usize) -> (Descent, Descent, f64, f64) {
    let mut plain = Descent::new();
    let mut corrected = Descent::new();
    let mut lower = f64::NEG_INFINITY;
    let mut upper = f64::INFINITY;
    for (start, window) in points.windows(horizon + 1).enumerate() {
        let loss_drop = window[0].loss - window[horizon].loss;
        let gradient_drop = window[0].scaled_gradient_square - window[horizon].scaled_gradient_square;
        let total = window[..horizon].iter().map(|point| point.scaled_gradient_square).sum();
        plain.observe(start, loss_drop, total);
        corrected.observe(start, loss_drop - 0.25 * gradient_drop, total);
        if gradient_drop > 0.0 {
            upper = upper.min(loss_drop / gradient_drop);
        } else if gradient_drop < 0.0 {
            lower = lower.max(loss_drop / gradient_drop);
        } else if loss_drop <= 0.0 {
            lower = f64::INFINITY;
        }
    }
    (plain, corrected, lower, upper)
}

pub(super) fn report(directory: &Path) -> Outcome {
    let mut trace = File::open(directory.join("trajectory.bin"))?;
    let mut points = Vec::with_capacity(EPOCHS + 1);
    for epoch in 0..=EPOCHS {
        let state = read_state(&mut trace, epoch)?;
        points.push(Point { loss: state.loss, scaled_gradient_square: RATE * state.norm.powi(2) });
    }
    println!(
        "horizon,windows,loss_failures,loss_minimum_drop,loss_minimum_ratio,loss_start,corrected_failures,corrected_minimum_drop,corrected_minimum_ratio,corrected_start,coefficient_lower,coefficient_upper"
    );
    let mut plain_found = false;
    let mut corrected_found = false;
    for horizon in 1..points.len() {
        let (plain, corrected, lower, upper) = check(&points, horizon);
        println!(
            "{horizon},{},{},{},{},{},{},{},{},{},{lower},{upper}",
            points.len() - horizon,
            plain.violations,
            plain.smallest_drop,
            plain.weakest_ratio,
            plain.weakest_start,
            corrected.violations,
            corrected.smallest_drop,
            corrected.weakest_ratio,
            corrected.weakest_start
        );
        plain_found |= plain.violations == 0;
        corrected_found |= corrected.violations == 0;
        if plain_found && corrected_found {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_final_window_can_rule_out_a_coefficient() {
        let points = [(5.0, 1.0), (6.0, 6.0), (4.0, 1.0)]
            .map(|(loss, scaled_gradient_square)| Point { loss, scaled_gradient_square });
        let (plain, corrected, lower, upper) = check(&points, 1);
        assert_eq!((plain.violations, corrected.violations), (1, 0));
        assert_eq!((lower, upper), (0.2, 0.4));
        assert_eq!(corrected.smallest_drop, 0.25);
        assert_eq!(corrected.weakest_ratio, 0.75 / 6.0);
        assert_eq!(corrected.weakest_start, 1);
        assert_eq!(check(&points, 2).0.violations, 0);
    }

    #[test]
    fn equal_endpoints_cannot_give_strict_descent() {
        let point = Point { loss: 2.0, scaled_gradient_square: 1.0 };
        let (plain, corrected, lower, upper) = check(&[point; 3], 2);
        assert_eq!((plain.violations, corrected.violations), (1, 1));
        assert!(lower >= upper);
    }
}
