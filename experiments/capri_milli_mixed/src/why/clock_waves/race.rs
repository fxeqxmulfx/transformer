//! A model of the switch with nothing in it but the waves of the clock: each amplitude is a product of so many weights, `factors`, in balance,
//! the loss of the clock alone pushes it and the decay shrinks it,
//!
//! `d ln A_k / dt = pull_k(A) · A_k^(1 − 2 / factors) − λ`.
//!
//! Three is the least there is: the rows at `c`, the rows of the candidates, and what is between them. It starts from the amplitudes of a model before its switch and runs until it rests. Does it end with the waves that the network ends
//! with? What it leaves out is the table, the noise and everything else of the network.

use super::census::{Reading, area, mean_error, readings, relations, reports, winners};
use super::company::pulls;
use super::read::FREQUENCIES;
use crate::Result;
use crate::data::Random;
use std::path::Path;

const STEP: f64 = 0.02;
const STEPS: usize = 40_000;

/// Where the waves come to rest from `start`.
pub(super) fn raced(start: &[f64], factors: f64, decay: f64) -> Vec<f64> {
    let waves: Vec<usize> = (0..FREQUENCIES).collect();
    let mut sizes: Vec<f64> = start.iter().map(|size| size.max(1e-3)).collect();
    for _ in 0..STEPS {
        let pulls = pulls(&waves, &sizes);
        let mut most = 0f64;
        for (size, pull) in sizes.iter_mut().zip(pulls) {
            let rate = pull * size.powf(1.0 - 2.0 / factors) - decay;
            *size = (*size * (STEP * rate).clamp(-0.2, 0.2).exp()).max(1e-6);
            if *size > 1e-3 {
                most = most.max(rate.abs());
            }
        }
        if most < 1e-4 {
            break;
        }
    }
    sizes
}

/// The winners among waves of these amplitudes.
fn left_of(sizes: &[f64]) -> Vec<usize> {
    let total: f64 = sizes.iter().map(|size| size * size).sum();
    winners(&sizes.iter().map(|size| size * size / total).collect::<Vec<_>>())
}

/// `race FACTORS DECAY READINGS.jsonl...`: of the runs that switched, the winners that the model foretells from the last amplitudes before the switch.
pub fn race(args: &[String]) -> Result<()> {
    let [factors, decay, files @ ..] = args else { return Err("usage: race FACTORS DECAY READINGS.jsonl...".into()) };
    let (factors, decay): (f64, f64) = (factors.parse()?, decay.parse()?);
    let (mut by_size, mut by_race, mut hits, mut size_hits) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut counts, mut sums, mut starts) = (Vec::new(), Vec::new(), Vec::new());
    println!(
        "run, update: area of the amplitudes before, of the model's end; of as many leading waves the winners; the model's winners, their amplitudes' sum and sums of three"
    );
    for (run, readings) in readings(&files.iter().collect::<Vec<_>>())? {
        let reports = reports(Path::new(&run))?;
        let right = |update: usize| reports.iter().rfind(|report| report.0 <= update).map_or(0.0, |report| report.2);
        let (&last, end) = readings.last_key_value().ok_or("a run without readings")?;
        let Some((&update, pre)) = readings.iter().rfind(|(update, _)| right(**update) < 0.1) else { continue };
        if right(last) < 0.9 || update == 0 {
            continue;
        }
        let won = winners(&end.clock);
        let sizes = raced(&pre.cosines, factors, decay);
        let hit = |values: &[f64]| {
            let mut order: Vec<usize> = (0..FREQUENCIES).collect();
            order.sort_by(|a, b| values[*b].total_cmp(&values[*a]));
            order[..won.len()].iter().filter(|at| won.contains(at)).count() as f64 / won.len() as f64
        };
        let left = left_of(&sizes);
        starts.push(pre.cosines.clone());
        let model = Reading { cosines: sizes, ..pre.clone() };
        by_size.push(area(&pre.cosines, &won));
        by_race.push(area(&model.cosines, &won));
        size_hits.push(hit(&pre.cosines));
        hits.push(hit(&model.cosines));
        counts.push(left.len() as f64);
        sums.push(relations(&left, 1).0 as f64);
        println!(
            "{run} {update}: {:.3} {:.3}; {:.2} {:.2}; {} waves, {:.1}, {}",
            by_size.last().unwrap(),
            by_race.last().unwrap(),
            size_hits.last().unwrap(),
            hits.last().unwrap(),
            left.len(),
            model.cosines.iter().sum::<f64>(),
            sums.last().unwrap()
        );
    }
    let show = |values: &[f64]| format!("{:.3} ± {:.3}", mean_error(values).0, mean_error(values).1);
    println!(
        "{} runs: area before {}, of the model {}; hits before {}, of the model {}; {} waves, {} sums",
        by_size.len(),
        show(&by_size),
        show(&by_race),
        show(&size_hits),
        show(&hits),
        show(&counts),
        show(&sums)
    );
    // The same amplitudes on frequencies drawn anew: what the model says of a run whose waves are any others.
    let mut random = Random(0x72616365);
    let (mut counts, mut sums, mut doublings) = (Vec::new(), Vec::new(), Vec::new());
    for start in &starts {
        for _ in 0..4 {
            let mut start = start.clone();
            random.shuffle(&mut start);
            let left = left_of(&raced(&start, factors, decay));
            counts.push(left.len() as f64);
            sums.push(relations(&left, 1).0 as f64);
            doublings.push(relations(&left, 2).1 as f64);
        }
    }
    // Of 17,296 sets of three frequencies and 1,128 of two, those with a sum and with a doubling.
    let every = relations(&(0..FREQUENCIES).collect::<Vec<_>>(), 2);
    let triples = counts
        .iter()
        .map(|count: &f64| count * (count - 1.0) * (count - 2.0) / 6.0 * every.0 as f64 / 17_296.0)
        .collect::<Vec<_>>();
    let twos =
        counts.iter().map(|count: &f64| count * (count - 1.0) / 2.0 * every.1 as f64 / 1_128.0).collect::<Vec<_>>();
    println!(
        "{} starts with their frequencies drawn anew: {} waves; {} sums, by chance {:.2}; {} doublings, by chance {:.2}",
        counts.len(),
        show(&counts),
        show(&sums),
        mean_error(&triples).0,
        show(&doublings),
        mean_error(&twos).0
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Of three equal waves of a sum and one that is in none, one of the three falls behind the free one; the model's own symmetry
    /// makes the three alike.
    #[test]
    fn a_free_wave_outruns_a_sum() {
        let mut start = vec![0.0; FREQUENCIES];
        [2, 11, 14, 29].iter().for_each(|&wave| start[wave] = 1.0);
        let waves: Vec<usize> = (0..FREQUENCIES).collect();
        let pull = pulls(&waves, &start);
        assert!(pull[29] > pull[2] && pull[29] > pull[11] && pull[29] > pull[14]);
        let end = raced(&start, 3.0, 0.05);
        assert!(end[29] > 1.0 && end[29] >= end[14]);
    }
}
