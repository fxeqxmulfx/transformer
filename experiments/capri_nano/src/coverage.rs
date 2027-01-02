//! Extremal training and held-out frequencies in the original addition splits.
use crate::data::{FIRST_MULTIPLIER, P, RANDOM_INCREMENT, SECOND_MULTIPLIER, SPLIT_KEY, Task};
use crate::{Outcome, list};
use kernite_cuda::{Cuda, Grid};
use std::collections::BinaryHeap;
use std::time::Instant;

pub(crate) mod correlation;
mod device;
mod graph;
pub(crate) use graph::connected;

const CHUNK: usize = 65_536;
const ROLES: [&str; 3] = ["left", "right", "answer"];
const DRAW_COUNT: u64 = (P * P).div_ceil(2) as u64;

fn reference(seed: u32) -> [(u8, usize); 6] {
    let (training, held) = Task::Addition.split(seed);
    let mut counts = [[0_u8; P]; 6];
    for (split, rows) in [training, held].into_iter().enumerate() {
        for row in rows {
            for (role, value) in row.into_iter().enumerate() {
                counts[split * 3 + role][value as usize] += 1;
            }
        }
    }
    counts.map(|role| role.into_iter().enumerate().map(|(token, count)| (count, token)).min().unwrap())
}

fn unpack(seed: u32, packed: u64) -> Outcome<[u8; 6]> {
    if packed == u64::MAX {
        return Ok(reference(seed).map(|entry| entry.0));
    }
    let [left, right, answer, left_maximum, right_maximum, answer_maximum, _, _] = packed.to_le_bytes();
    if [left, right, answer].into_iter().any(|minimum| minimum > 48)
        || [left_maximum, right_maximum, answer_maximum].into_iter().any(|maximum| !(49..=97).contains(&maximum))
    {
        return Err(format!("invalid split frequencies at seed {seed}: {packed:#x}").into());
    }
    Ok([left, right, answer, 97 - left_maximum, 97 - right_maximum, 97 - answer_maximum])
}

struct Scanner {
    driver: Cuda,
    kernels: device::kernels::Kernels,
}

impl Scanner {
    fn new() -> Outcome<Self> {
        let driver = Cuda::new()?;
        let kernels = device::kernels::Kernels::load(&driver)?;
        Ok(Self { driver, kernels })
    }

    fn collect(&self, first: u32, count: u32, correlation: bool) -> Outcome<Vec<u64>> {
        if count == 0 || first.checked_add(count - 1).is_none() {
            return Err("invalid seed interval".into());
        }
        let mut values = vec![0_u64; count as usize];
        let mut result = self.driver.upload(&values)?;
        self.kernels.frequencies(
            Grid::new(count.div_ceil(32), 32),
            &mut result,
            first,
            count,
            u32::from(correlation),
            SPLIT_KEY,
            RANDOM_INCREMENT.wrapping_mul(DRAW_COUNT),
            RANDOM_INCREMENT.wrapping_neg(),
            FIRST_MULTIPLIER,
            SECOND_MULTIPLIER,
        )?;
        result.read_into(&mut values)?;
        Ok(values)
    }

    fn validate(&self) -> Outcome {
        let mut checks = graph::Checks::default();
        for (first, count) in [(0, 513), (u32::MAX - 128, 129), (1_084_097_949, 1)] {
            for (offset, packed) in self.collect(first, count, false)?.into_iter().enumerate() {
                let seed = first + offset as u32;
                let expected = reference(seed).map(|entry| entry.0);
                let measured = unpack(seed, packed)?;
                checks.verify(seed, packed, true)?;
                if measured != expected || packed == u64::MAX {
                    return Err(format!("split {seed}: obtained {measured:?} but expected {expected:?}").into());
                }
            }
        }
        Ok(())
    }
}

pub fn report(arguments: &[String]) -> Outcome {
    let first = list::<u32>(arguments, "from", "0")[0];
    let last = list::<u32>(arguments, "to", "4294967295")[0];
    let retain = list::<usize>(arguments, "count", "16")[0];
    if first > last || retain == 0 {
        return Err("choose a nonempty seed range and a positive count".into());
    }
    let scanner = Scanner::new()?;
    scanner.validate()?;
    let mut best: [BinaryHeap<(u8, u32)>; 6] = std::array::from_fn(|_| BinaryHeap::new());
    let mut histogram = [[0_u64; P + 1]; 6];
    let started = Instant::now();
    let mut fallbacks = 0_u64;
    let mut checks = graph::Checks::default();
    let mut start = u64::from(first);
    let end = u64::from(last) + 1;
    let mut next_report = start + (1 << 25);
    while start < end {
        let count = (end - start).min(CHUNK as u64) as u32;
        let results = scanner.collect(start as u32, count, false)?;
        for (offset, packed) in results.into_iter().enumerate() {
            let seed = start as u32 + offset as u32;
            let minima = unpack(seed, packed)?;
            checks.verify(seed, packed, offset == 0)?;
            fallbacks += u64::from(packed == u64::MAX);
            if offset == 0 && minima != reference(seed).map(|entry| entry.0) {
                return Err(format!("incorrect coverage at launch boundary {seed}").into());
            }
            for ((queue, counts), frequency) in best.iter_mut().zip(&mut histogram).zip(minima) {
                counts[frequency as usize] += 1;
                if queue.len() < retain {
                    queue.push((frequency, seed));
                } else if (frequency, seed) < *queue.peek().unwrap() {
                    *queue.peek_mut().unwrap() = (frequency, seed);
                }
            }
        }
        start += u64::from(count);
        if start >= next_report || start == end {
            eprintln!(
                "{} seeds in {:.3} seconds, {fallbacks} CPU fallbacks",
                start - u64::from(first),
                started.elapsed().as_secs_f64()
            );
            next_report += 1 << 25;
        }
    }
    if checks.greedy + checks.repaired + checks.searched != end - u64::from(first) {
        return Err("missing graph certificates".into());
    }
    eprintln!(
        "All training graphs are connected with a perfect matching. Greedy {}, repaired {}, full search {}, largest greedy deficit {}.",
        checks.greedy, checks.repaired, checks.searched, checks.largest_deficit
    );
    println!("split,role,seeds,minimum_frequency,seed,token,seeds_at_frequency");
    for (index, queue) in best.into_iter().enumerate() {
        if histogram[index].iter().sum::<u64>() != end - u64::from(first) {
            return Err("missing coverage records".into());
        }
        let split = ["training", "held"][index / 3];
        let role = ROLES[index % 3];
        for (minimum, seed) in queue.into_sorted_vec() {
            let (confirmed, token) = reference(seed)[index];
            if minimum != confirmed {
                return Err(format!("split witness {seed} disagrees with the original shuffle").into());
            }
            println!(
                "{split},{role},{},{minimum},{seed},{token},{}",
                end - u64::from(first),
                histogram[index][minimum as usize]
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    #[test]
    fn reversing_only_the_swaps_that_cross_the_cut_recovers_the_training_set() {
        let length = P * P;
        let training = length / 2;
        for seed in (0..=256).chain([421, 33004, 1_084_097_949, u32::MAX]) {
            let mut membership = vec![false; length];
            membership[..training].fill(true);
            let mut stream =
                Random((u64::from(seed) ^ SPLIT_KEY).wrapping_add(RANDOM_INCREMENT.wrapping_mul(DRAW_COUNT - 1)));
            for position in training..length {
                let word = stream.next();
                assert!(word >= length as u64);
                let selected = (word % (position as u64 + 1)) as usize;
                assert!(!membership[position]);
                membership.swap(position, selected);
                stream.0 = stream.0.wrapping_sub(RANDOM_INCREMENT.wrapping_mul(2));
            }
            let (original, held) = Task::Addition.split(seed);
            for (expected, rows) in [(true, original), (false, held)] {
                for [left, right, _] in rows {
                    assert_eq!(membership[left as usize * P + right as usize], expected);
                }
            }
        }
    }

    #[test]
    fn flagged_draws_replay_the_original_split_and_invalid_counts_are_rejected() {
        for seed in [0, 421, u32::MAX] {
            let expected = reference(seed).map(|entry| entry.0);
            assert_eq!(unpack(seed, u64::MAX).unwrap(), expected);
            assert!(unpack(seed, u64::MAX - 1).is_err());
            assert!(unpack(seed, 0).is_err());
        }
        let packed = u64::from_le_bytes([21, 22, 23, 60, 61, 62, 0, 0]);
        assert_eq!(unpack(0, packed).unwrap(), [21, 22, 23, 37, 36, 35]);
    }
}
