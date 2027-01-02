//! Numerical certificates for global_bounds.md. The lower bounds use only
//! the forward pass at three raw weight vectors, without a Hessian estimate.
use super::network::WIDTH;
use super::{Interval, Network, PARAMETERS, SCALE};
use crate::data::P;
use crate::smoothness::Objective;

const COMMON: usize = 94;
const DISTANCE_SCALE: i128 = 1_000_000_000_000_000;

fn sign(channel: usize, period: usize) -> Interval {
    if channel % period < period / 2 { Interval::ONE } else { -Interval::ONE }
}

/// R, its quarter turn S, and V are orthogonal sign vectors. The first
/// matrix is time times V Sᵀ / 32, a line of unit Frobenius speed.
fn witness(time: Interval) -> Vec<Interval> {
    let mut weights = Vec::with_capacity(PARAMETERS);
    for token in 0..P {
        for channel in 0..WIDTH {
            let readout = sign(channel, 4);
            let rotated = -sign(channel, 2) * readout;
            weights.push(if token < COMMON {
                readout + rotated
            } else {
                (rotated.times(11522) - readout.times(8200)).divide(10000)
            });
        }
    }
    for layer in 0..4 {
        for input in 0..WIDTH {
            let rotated = -sign(input, 2) * sign(input, 4);
            for output in 0..WIDTH {
                weights.push(match layer {
                    0 => (time * sign(output, 8) * rotated).divide(WIDTH as i128),
                    1 => sign(output, 4) * sign(input, 8),
                    _ => sign(output, 4) * sign(input, 4),
                });
            }
        }
    }
    assert_eq!(weights.len(), PARAMETERS);
    weights
}

fn losses(network: &Network, left: u32, right: u32) -> [Interval; 2] {
    let scores = network.logits([left, right, 0]);
    let peak = Interval::point(scores.iter().map(|score| score.upper()).max().unwrap());
    let total = scores.iter().fold(Interval::ZERO, |sum, &score| sum + (peak - score).decay());
    let partition = peak + total.logarithm();
    [partition - scores[0], partition - scores[COMMON]]
}

/// Assign the three least frequent operands to the second group.
/// Together they occur in at most 6/97 of the rows, counting both slots.
fn mean_difference_lower(distance: i128) -> i128 {
    let radius = Interval::ONE.times(distance).divide(DISTANCE_SCALE);
    let networks = [-radius, Interval::ZERO, radius].map(|time| Network::new(&witness(time)));
    let mut common = i128::MAX;
    let mut other = i128::MAX;
    for left in [0, COMMON as u32] {
        for right in [0, COMMON as u32] {
            let [before, center, after] = networks.each_ref().map(|network| losses(network, left, right));
            for answer in 0..2 {
                let difference = before[answer] + after[answer] - center[answer].times(2);
                let minimum = if left == 0 && right == 0 { &mut common } else { &mut other };
                *minimum = (*minimum).min(difference.lower());
            }
        }
    }
    let total = P as i128;
    let exceptions = 2 * (P - COMMON) as i128;
    let lower = ((total - exceptions) * common + exceptions * other.min(common)).div_euclid(total);
    println!("distance {distance}, common {common}, other {other}, lower {lower}, scale {SCALE}");
    lower
}

#[test]
fn symmetric_loss_differences_force_large_global_constants() {
    // The symmetric difference is at most L times distance squared
    // for the gradient constant, or twice G times distance for the loss.
    assert!(mean_difference_lower(1) > SCALE / 500);
    assert!(mean_difference_lower(100) > 33 * SCALE / 5);
}

/// Separate binary64 check through the full, tied reverse pass. The
/// interval certificate above never relies on this calculation.
#[test]
fn full_gradient_turns_sharply_along_the_first_projection() {
    let start = P * WIDTH;
    let projection = start..start + WIDTH * WIDTH;
    let midpoint = |value: &Interval| (value.lower() + value.upper()) as f64 / (2.0 * SCALE as f64);
    let direction: Vec<_> = witness(Interval::ONE)[projection.clone()].iter().map(midpoint).collect();
    assert_eq!(direction.iter().map(|value| value * value).sum::<f64>(), 1.0);
    for seed in [421, 571] {
        let mut objective = Objective::for_seed(seed);
        let mut counts = [0_usize; P];
        for &[left, right, _] in &objective.run.train {
            counts[left as usize] += 1;
            counts[right as usize] += 1;
        }
        let mut tokens: [usize; P] = std::array::from_fn(|index| index);
        tokens.sort_by_key(|&token| std::cmp::Reverse(counts[token]));
        let base: Vec<_> = witness(Interval::ZERO).iter().map(midpoint).collect();
        let mut weights = base.clone();
        for (rank, token) in tokens.into_iter().enumerate() {
            weights[token * WIDTH..][..WIDTH].copy_from_slice(&base[rank * WIDTH..][..WIDTH]);
        }
        let mut derivative = |distance: f64| {
            for (weight, &velocity) in weights[projection.clone()].iter_mut().zip(&direction) {
                *weight = distance * velocity;
            }
            let (_, gradient) = objective.evaluate(&weights);
            gradient[projection.clone()].iter().zip(&direction).map(|(value, velocity)| value * velocity).sum::<f64>()
        };
        let radius = 1e-15;
        let secant = (derivative(radius) - derivative(-radius)) / (2.0 * radius);
        println!("seed {seed}, projected gradient secant {secant:e}");
        assert!(secant > 2e27);
    }
}

/// Round upwards after taking the square root. All inputs are integers.
fn length_upper(first: u128, second: u128) -> u128 {
    let square = first.pow(2) + second.pow(2);
    let floor = square.isqrt();
    floor + u128::from(floor.pow(2) < square)
}

/// Propagate the root mean square speed and mean acceleration bounds
/// from global_bounds.md. The two inputs distinguish a subset from a list.
fn global_bounds(initial_projection: u128, initial_speed: u128) -> (u128, u128) {
    let mut speed = initial_speed;
    let mut acceleration = 76_000;
    for layer in 0..4 {
        let state = if layer == 0 { initial_projection } else { 20 };
        let projected = length_upper((566 * speed).div_ceil(100), 317 * state);
        acceleration = 449 * acceleration + 51_000 * speed + 500_000_000 + 3000 * projected.pow(2);
        speed = length_upper(449 * speed, 25_100 * state);
        println!("layer {layer}, projected {projected}, speed {speed}, acceleration {acceleration}");
    }
    let score_speed = (566 * speed).div_ceil(100) + 317 * 20;
    let score_acceleration = (566 * acceleration).div_ceil(100) + 634 * speed + 76_000 * 20;
    (2 * score_speed, score_speed.pow(2) + 2 * score_acceleration)
}

#[test]
fn four_layer_bounds_cover_subsets_and_repeated_pairs() {
    let (loss, gradient) = global_bounds(7, 65);
    assert!(loss < 184 * 10_u128.pow(12));
    assert!(gradient < 10_u128.pow(28));
    let (loss, gradient) = global_bounds(8, 317);
    assert!(loss < 253 * 10_u128.pow(12));
    assert!(gradient < 19 * 10_u128.pow(27));
}
