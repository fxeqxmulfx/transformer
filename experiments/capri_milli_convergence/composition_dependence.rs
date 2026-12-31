//! Descriptive analysis for Figure 7. Each task contributes one point per crossing criterion.
use std::error::Error;
use std::fs;
use std::path::Path;

type Result<Value> = std::result::Result<Value, Box<dyn Error>>;
const TASKS: [&str; 5] = [
    "shuffle-0",
    "shuffle-24",
    "shuffle-48",
    "shuffle-72",
    "original",
];
const INTERVAL: usize = 250;
const WINDOW: usize = 120_000;

fn observation(directory: &Path) -> Result<(f64, usize, usize)> {
    let settings = fs::read_to_string(directory.join("settings.txt"))?;
    let entropy: f64 = settings
        .lines()
        .find_map(|line| line.strip_prefix("geometry ["))
        .and_then(|values| values.split_once(','))
        .ok_or("missing entropy")?
        .0
        .parse()?;
    if !entropy.is_finite() {
        return Err("nonfinite entropy".into());
    }
    let samples = fs::read_to_string(directory.join("samples.tsv"))?;
    let mut rows = samples.lines().skip(1);
    let mut first = None;
    let mut sustained = None;
    for expected in (INTERVAL..=WINDOW).step_by(INTERVAL) {
        let fields: Vec<_> = rows
            .next()
            .ok_or("incomplete window")?
            .split('\t')
            .collect();
        if fields.len() != 19 || fields[0].parse::<usize>()? != expected || fields[14] != "2400" {
            return Err("unexpected evaluation".into());
        }
        match fields[13].parse::<usize>()? {
            0..2160 => sustained = None,
            2160..=2400 => {
                first.get_or_insert(expected);
                sustained.get_or_insert(expected);
            }
            _ => return Err("invalid correct count".into()),
        }
    }
    Ok((
        entropy,
        first.ok_or("no crossing")?,
        sustained.ok_or("no sustained crossing")?,
    ))
}

fn median_distance(values: &[f64]) -> f64 {
    let mut distances = Vec::new();
    for (index, value) in values.iter().enumerate() {
        for other in &values[..index] {
            distances.push((value - other).abs());
        }
    }
    distances.sort_by(f64::total_cmp);
    let count = distances.len();
    (distances[(count - 1) / 2] + distances[count / 2]) / 2.0
}

// Subtract the product of the marginals from the joint mass at each grid point.
// The signed weight is 1/n - 1/n² on matched pairs and -1/n² elsewhere.
fn squared_discrepancy(entropies: &[f64], times: &[f64], widths: [f64; 2]) -> f64 {
    let count = entropies.len() as f64;
    let mut grid = Vec::new();
    for (row, entropy) in entropies.iter().enumerate() {
        for (column, time) in times.iter().enumerate() {
            let joint = if row == column { 1.0 / count } else { 0.0 };
            grid.push((
                entropy / widths[0],
                time / widths[1],
                joint - 1.0 / count.powi(2),
            ));
        }
    }
    let mut sum = 0.0;
    for &(entropy, time, weight) in &grid {
        for &(other_entropy, other_time, other_weight) in &grid {
            let distance = (entropy - other_entropy).powi(2) + (time - other_time).powi(2);
            sum += weight * other_weight * (-0.5 * distance).exp();
        }
    }
    sum
}

fn permutations(times: &mut [f64], start: usize, visit: &mut impl FnMut(&[f64])) {
    if start == times.len() {
        visit(times);
        return;
    }
    for choice in start..times.len() {
        times.swap(start, choice);
        permutations(times, start + 1, visit);
        times.swap(start, choice);
    }
}

fn report(entropies: &[f64], times: &mut [f64]) -> Result<()> {
    let widths = [median_distance(entropies), median_distance(times)];
    if widths.contains(&0.0) {
        return Err("zero median distance".into());
    }
    println!("Median distances {widths:?}");
    for scale in [0.5, 1.0, 2.0] {
        let scaled = widths.map(|width| scale * width);
        let observed = squared_discrepancy(entropies, times, scaled);
        let mut total = 0;
        let mut at_least = 0;
        permutations(times, 0, &mut |assignment| {
            total += 1;
            if squared_discrepancy(entropies, assignment, scaled) >= observed - 1e-12 {
                at_least += 1;
            }
        });
        println!("Scale {scale:.1}  MMD² {observed:.8}  at least as large {at_least}/{total}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let directory = std::env::args().nth(1).ok_or("expected a seed directory")?;
    let mut entropies = Vec::new();
    let mut first = Vec::new();
    let mut sustained = Vec::new();
    for task in TASKS {
        let (entropy, crossing, lasting) = observation(&Path::new(&directory).join(task))?;
        println!("{task}\t{entropy:.6}\t{crossing}\t{lasting}");
        entropies.push(entropy);
        first.push(crossing as f64);
        sustained.push(lasting as f64);
    }
    println!("First crossing");
    report(&entropies, &mut first)?;
    println!("Sustained crossing");
    report(&entropies, &mut sustained)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_points_give_the_same_distance_after_reversing_time() {
        // Four signed weights of magnitude 1/4. Each row of the kernel
        // contributes 1 - 2 exp(-1/2) + exp(-1) after applying the signs.
        let expected = (1.0 - (-0.5_f64).exp()).powi(2) / 4.0;
        for times in [[0.0, 1.0], [1.0, 0.0]] {
            let observed = squared_discrepancy(&[0.0, 1.0], &times, [1.0; 2]);
            assert!((observed - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn complete_grid_has_independent_coordinates() {
        let observed = squared_discrepancy(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 0.0, 1.0], [1.0; 2]);
        assert!(observed.abs() < 1e-12);
    }

    #[test]
    fn all_assignments_preserve_the_median_width() {
        let mut values = [0.0, 1.0, 2.0, 5.0, 10.0];
        let mut assignments = Vec::new();
        permutations(&mut values, 0, &mut |assignment| {
            assert_eq!(median_distance(assignment), 4.5);
            assignments.push(assignment.to_vec());
        });
        assignments.sort_by(|left, right| left.partial_cmp(right).unwrap());
        assignments.dedup();
        assert_eq!(assignments.len(), 120);
        assert_eq!(values, [0.0, 1.0, 2.0, 5.0, 10.0]);
    }
}
