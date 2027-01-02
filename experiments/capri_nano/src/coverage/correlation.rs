//! Off-diagonal squared Gram norm of the training mask with entries ±1.
//! Compare the device's row distances with column distances on the host.
use super::{CHUNK, P, Scanner, Task};
use crate::{Outcome, list};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

const PAIRS: u64 = (P * (P - 1)) as u64;

pub(crate) fn off_diagonal<const SIZE: usize>(columns: &[u128; SIZE]) -> u64 {
    let mut total = 0;
    for (index, column) in columns.iter().enumerate() {
        for earlier in &columns[..index] {
            let distance = (column ^ earlier).count_ones();
            total += 2 * u64::from((SIZE as u32).abs_diff(2 * distance)).pow(2);
        }
    }
    total
}

fn reference(seed: u32) -> u64 {
    let (training, _) = Task::Addition.split(seed);
    let mut columns = [0_u128; P];
    for [left, right, _] in training {
        columns[right as usize] |= 1 << left;
    }
    off_diagonal(&columns)
}

fn checked(seed: u32, measured: u64, verify: bool) -> Outcome<u64> {
    if measured == u64::MAX {
        return Ok(reference(seed));
    }
    // Odd integers have squares congruent to one modulo eight, and
    // every unordered pair contributes twice.
    if !(PAIRS..=PAIRS * (P * P) as u64).contains(&measured) || !(measured - PAIRS).is_multiple_of(16) {
        return Err(format!("invalid squared Gram norm at seed {seed}: {measured}").into());
    }
    if verify && measured != reference(seed) {
        return Err(format!("row and column Gram norms differ at seed {seed}").into());
    }
    Ok(measured)
}

pub(crate) fn report(arguments: &[String]) -> Outcome {
    let first = list::<u32>(arguments, "from", "0")[0];
    let last = list::<u32>(arguments, "to", "4294967295")[0];
    let retain = list::<usize>(arguments, "count", "16")[0];
    let verify = list::<bool>(arguments, "verify_all", "false")[0];
    if first > last || retain == 0 {
        return Err("choose a nonempty seed range and a positive count".into());
    }
    let scanner = Scanner::new()?;
    for (start, count) in [(0, 513), (u32::MAX - 128, 129), (1_084_097_949, 1)] {
        for (offset, measured) in scanner.collect(start, count, true)?.into_iter().enumerate() {
            checked(start + offset as u32, measured, true)?;
        }
    }
    let started = Instant::now();
    let mut largest = BinaryHeap::new();
    let mut fallbacks = 0_u64;
    let mut total = 0_u64;
    let mut maximum = 0_u64;
    let mut start = u64::from(first);
    let end = u64::from(last) + 1;
    let mut next_report = start + (1 << 25);
    while start < end {
        let count = (end - start).min(CHUNK as u64) as u32;
        for (offset, measured) in scanner.collect(start as u32, count, true)?.into_iter().enumerate() {
            let seed = start as u32 + offset as u32;
            let score = checked(seed, measured, verify || offset == 0)?;
            total += score;
            maximum = maximum.max(score);
            fallbacks += u64::from(measured == u64::MAX);
            let candidate = (Reverse(score), seed);
            if largest.len() < retain {
                largest.push(candidate);
            } else if candidate < *largest.peek().unwrap() {
                *largest.peek_mut().unwrap() = candidate;
            }
        }
        start += u64::from(count);
        if start >= next_report || start == end {
            eprintln!(
                "{} seeds in {:.3} seconds, maximum {maximum}, {fallbacks} CPU fallbacks",
                start - u64::from(first),
                started.elapsed().as_secs_f64()
            );
            next_report += 1 << 25;
        }
    }
    println!("first_seed,last_seed,seeds,total_off_diagonal_squared,seed,off_diagonal_squared");
    for (Reverse(score), seed) in largest.into_sorted_vec() {
        checked(seed, score, true)?;
        println!("{first},{last},{},{total},{seed},{score}", end - u64::from(first));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_gram_energy_agrees_for_both_axes_of_every_four_by_four_pattern() {
        for pattern in 0..=u16::MAX {
            let rows: [u128; 4] = std::array::from_fn(|row| u128::from((pattern >> (4 * row)) & 15));
            let mut columns = [0_u128; 4];
            let mut expected = 0;
            for (index, row) in rows.iter().enumerate() {
                for (column, entry) in columns.iter_mut().enumerate() {
                    *entry |= ((row >> column) & 1) << index;
                }
                for (other_index, other) in rows.iter().enumerate() {
                    if index != other_index {
                        let sign = |word: u128, position: usize| if word & (1 << position) == 0 { -1_i32 } else { 1 };
                        let product: i32 = (0..4).map(|place| sign(*row, place) * sign(*other, place)).sum();
                        expected += product.pow(2) as u64;
                    }
                }
            }
            assert_eq!(off_diagonal(&rows), expected);
            assert_eq!(off_diagonal(&columns), expected);
        }
    }

    #[test]
    fn check_bounds_parity_original_shuffle_and_fallback() {
        for seed in [0, 421, 839_559_434, u32::MAX] {
            let expected = reference(seed);
            assert_eq!(checked(seed, u64::MAX, false).unwrap(), expected);
            assert_eq!(checked(seed, expected, true).unwrap(), expected);
            for invalid in [0, PAIRS - 1, PAIRS + 8, u64::MAX - 1, expected + 16] {
                assert!(checked(seed, invalid, true).is_err());
            }
        }
    }
}
