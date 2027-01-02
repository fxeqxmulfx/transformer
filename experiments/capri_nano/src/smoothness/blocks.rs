//! Exact finite checks of equations (1) and (2) in the convergence note.
//! The inputs are the rounded binary64 observations, not an enclosure of training.
mod amount;
mod history;
mod paired;
mod paths;
pub(super) mod rounding;
pub(super) mod windows;

use crate::{Outcome, list};
use amount::Amount;
use history::History;
use std::fs;
use std::path::Path;

const DEADLINE: usize = 100_000;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Point {
    loss: Amount,
    gradient_norm: f64,
}

impl Point {
    fn new(loss: f64, gradient_norm: f64) -> Outcome<Self> {
        Amount::cost(gradient_norm, 0)?;
        Ok(Self { loss: Amount::loss(loss)?, gradient_norm })
    }

    fn cost(self, power: u8) -> Outcome<Amount> {
        Amount::cost(self.gradient_norm, power)
    }
}

fn cumulative_values(points: &[Point], power: u8) -> Outcome<Vec<Amount>> {
    let mut values = Vec::with_capacity(points.len());
    let mut cumulative = Amount::default();
    for (epoch, point) in points.iter().enumerate() {
        values.push(point.loss.plus(cumulative)?);
        if epoch + 1 < points.len() {
            cumulative = cumulative.plus(point.cost(power)?)?;
        }
    }
    Ok(values)
}

/// Independently re-sum the expense of each block, without using prefix values.
fn verify_boundaries(points: &[Point], path: &[usize], power: u8) -> Outcome<usize> {
    if path.first() != Some(&0) || path.last().copied() != points.len().checked_sub(1) {
        return Err("the proposed blocks do not cover this trajectory".into());
    }
    let mut longest = 0;
    for pair in path.windows(2) {
        let (start, finish) = (pair[0], pair[1]);
        if start >= finish || finish >= points.len() {
            return Err("invalid block boundaries".into());
        }
        let mut required = points[finish].loss;
        for point in &points[start..finish] {
            required = required.plus(point.cost(power)?)?;
        }
        if points[start].loss < required {
            return Err(format!("insufficient loss decrease from {start} to {finish}").into());
        }
        longest = longest.max(finish - start);
    }
    Ok(longest)
}

struct ErrorCosts {
    minimum_epoch: usize,
    excluded: bool,
    descent_start: usize,
    compatible_start: Option<usize>,
}

/// The unknown budget must pay every observed squared norm. A constant lower
/// bound cannot exceed the smallest norm squared at any witnessed failure.
/// Also look for a later start using raw loss, lower bound zero and factor 1/2.
fn error_costs(history: &History) -> Outcome<ErrorCosts> {
    let points = &history.points;
    let failed = history.failed_epochs;
    if failed == 0 || failed > points.len() {
        return Err("expected at least one witnessed failure within the history".into());
    }
    let mut minimum_epoch = failed - 1;
    let mut observed = Amount::default();
    let mut compatible_start = None;
    let mut descent_start = 0;
    for epoch in (0..points.len()).rev() {
        let current = points[epoch];
        if epoch + 1 < points.len() {
            if descent_start == 0 && current.loss < points[epoch + 1].loss.plus(current.cost(1)?)? {
                descent_start = epoch + 1;
            }
            if epoch < failed {
                observed = observed.plus(current.cost(0)?)?;
            }
        }
        if epoch < failed {
            if current.gradient_norm <= points[minimum_epoch].gradient_norm {
                minimum_epoch = epoch;
            }
            if descent_start == 0
                && epoch + 1 < points.len()
                && current.loss < points[minimum_epoch].cost(1)?.times(DEADLINE + 1 - epoch)?
            {
                compatible_start = Some(epoch);
            }
        }
    }
    let excluded = points[minimum_epoch].cost(0)?.times(DEADLINE + 1)? <= observed;
    Ok(ErrorCosts { minimum_epoch, excluded, descent_start, compatible_start })
}

fn corrected_failures(points: &[Point]) -> Outcome<usize> {
    let mut failures = 0;
    for window in points.windows(18) {
        let (start, finish) = (window[0], window[17]);
        if start.loss.plus(finish.cost(2)?)? <= finish.loss.plus(start.cost(2)?)? {
            failures += 1;
        }
    }
    Ok(failures)
}

fn field(number: Option<usize>) -> String {
    number.map(|value| value.to_string()).unwrap_or_default()
}

fn report_seed(directory: &Path, seed: u32, power: u8, save: bool) -> Outcome {
    let history = history::read(directory, seed)?;
    let points = &history.points;
    let terminal = points.len() - 1;
    let first = (history.failed_epochs <= terminal).then_some(history.failed_epochs);
    let values = cumulative_values(points, power)?;
    let delays = paths::delays(&values);
    let path = paths::shortest_limit(&values);
    let limit = path.as_ref().map(|path| verify_boundaries(points, path, power)).transpose()?;
    let count = path.as_ref().map(|path| path.len() - 1);
    if save && let Some(path) = path {
        let mut output = String::from("epoch\n");
        for epoch in path {
            output.push_str(&format!("{epoch}\n"));
        }
        fs::write(directory.join(format!("boundaries-power-{power}.csv")), output)?;
    }
    let increases = points.windows(2).filter(|pair| pair[0].loss < pair[1].loss).count();
    let failures = corrected_failures(points)?;
    let costs = error_costs(&history)?;
    println!(
        "{seed},{terminal},{},{power},{increases},{failures},{},{},{},{},{},{},{},{},{},{},{}",
        field(first),
        delays.longest,
        delays.missing,
        field(delays.first_missing),
        field(limit),
        field(count),
        costs.minimum_epoch,
        points[costs.minimum_epoch].gradient_norm,
        costs.excluded,
        costs.descent_start,
        field(costs.compatible_start),
        points[terminal].gradient_norm
    );
    Ok(())
}

pub(super) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let seeds = crate::comparison::selected_seeds(arguments, directory)?;
    let energies = list::<String>(arguments, "energy", "loss");
    match energies[0].as_str() {
        "loss" => {}
        "paired" => {
            if list::<u8>(arguments, "coefficient_power", "2") != [2] {
                return Err("paired energy uses the fixed coefficient 1/4".into());
            }
            return paired::report(directory, &seeds);
        }
        _ => return Err("expected energy=loss or energy=paired".into()),
    }
    let power = list::<u8>(arguments, "coefficient_power", "7")[0];
    let save = list::<bool>(arguments, "save_boundaries", "false")[0];
    println!(
        "seed,terminal_epoch,first_solution,coefficient_power,loss_increases,corrected_failures_17,longest_resolved_wait,unresolved_starts,first_unresolved,minimum_block_limit,blocks,minimum_error_epoch,minimum_error_gradient,constant_cost_excluded,half_descent_start,compatible_start,terminal_gradient"
    );
    for seed in seeds {
        report_seed(&directory.join(format!("seed-{seed}")), seed, power, save)
            .map_err(|error| format!("seed {seed}: {error}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(entries: &[(f64, f64)], failed_epochs: usize) -> History {
        let points = entries.iter().map(|&(loss, norm)| Point::new(loss, norm).unwrap()).collect();
        History { points, failed_epochs }
    }

    #[test]
    fn the_example_in_the_lean_proof_pays_both_steps() {
        let history = trace(&[(5.0, 1.0), (6.0, 2.0), (0.0, 0.0)], 2);
        let values = cumulative_values(&history.points, 0).unwrap();
        let boundaries = paths::shortest_limit(&values).unwrap();
        assert_eq!(boundaries, [0, 2]);
        assert_eq!(verify_boundaries(&history.points, &boundaries, 0).unwrap(), 2);
        assert!(verify_boundaries(&history.points, &[0, 1, 2], 0).is_err());
        assert!(verify_boundaries(&history.points, &[0, 1], 0).is_err());
    }

    #[test]
    fn some_starts_can_fail_while_adjacent_blocks_cover_every_update() {
        let history = trace(&[(4.0, 1.0), (1.0, 1.0), (2.0, 1.0)], 2);
        let values = cumulative_values(&history.points, 0).unwrap();
        assert_eq!(paths::delays(&values).first_missing, Some(1));
        assert_eq!(paths::shortest_limit(&values).unwrap(), [0, 2]);
        let costs = error_costs(&history).unwrap();
        assert_eq!(costs.descent_start, 2);
        assert_eq!(costs.compatible_start, None);
    }

    #[test]
    fn the_smallest_failed_gradient_can_exclude_a_constant_cost_before_restart() {
        let history = trace(&[(1024.0, 32.0), (1.0, 0.0625), (0.5, 0.0)], 2);
        let costs = error_costs(&history).unwrap();
        assert!(costs.excluded);
        assert_eq!(costs.minimum_epoch, 1);
        assert_eq!(costs.descent_start, 0);
        assert_eq!(costs.compatible_start, Some(1));
        let continued = trace(&[(1024.0, 32.0), (1.0, 0.0625), (0.5, 0.0), (0.75, 0.0)], 2);
        assert_eq!(error_costs(&continued).unwrap().compatible_start, None);
    }
}
