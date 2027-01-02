//! Forecast which relative rival will account for the last error.
//! Only the optional outcome comparison reads the failure history.
use super::{P, PAIRS, Profile, WIDTH, forecast, ranked_modes, scores};
use crate::Outcome;
use crate::comparison::witness;
use crate::data::BATCH;
use crate::model::{Q, VersionTwo};
use std::fs;
use std::path::Path;

const SELECTED: usize = 4;

/// Align by training answers only, and center before averaging.
fn training_profile(directory: &Path, seed: u32, epoch: usize) -> Outcome<Profile> {
    let run = scores::load_run(directory, seed, epoch)?;
    let mut version = VersionTwo::new(&run.model, run.w.len());
    version.prepare(&run.w, WIDTH);
    let mut scratch = run.model.scratch();
    let mut profile = [0.0; P];
    for rows in run.train.chunks(BATCH) {
        version.forward(&run.model, rows, &mut scratch);
        for (row, scores) in rows.iter().zip(scratch.z.as_chunks::<Q>().0) {
            let average = scores[..P].iter().sum::<f64>() / P as f64;
            for (offset, total) in profile.iter_mut().enumerate() {
                *total += scores[(row[2] as usize + offset) % P] - average;
            }
        }
    }
    if !profile.iter().all(|value| value.is_finite()) {
        return Err("nonfinite training profile".into());
    }
    Ok(profile.map(|value| value / run.train.len() as f64))
}

struct Forecast {
    frequencies: [usize; SELECTED],
    order: [usize; PAIRS],
    strength: f64,
    gap: f64,
    full_offset: usize,
}

fn predict(profile: &Profile) -> Forecast {
    let modes = ranked_modes(profile, profile, &[[0.0; P]; WIDTH]);
    let frequencies = std::array::from_fn(|index| modes[index].wave.frequency);
    let selected = &modes[..SELECTED];
    let strength: f64 = selected.iter().map(|mode| 2.0 * mode.fit.real.max(0.0)).sum();
    let mut order = std::array::from_fn(|index| index + 1);
    let gap = |offset: usize| {
        selected.iter().map(|mode| 2.0 * mode.fit.real.max(0.0) * (1.0 - mode.wave.cosine[offset])).sum::<f64>()
    };
    order.sort_by(|&left, &right| gap(left).total_cmp(&gap(right)).then(left.cmp(&right)));
    let even = |offset: usize| profile[0] - (profile[offset] + profile[P - offset]) / 2.0;
    let full_offset = (1..=PAIRS).min_by(|&left, &right| even(left).total_cmp(&even(right))).unwrap();
    let minimum = gap(order[0]);
    if strength == 0.0 {
        order.fill(0);
    }
    Forecast { frequencies, order, strength, gap: minimum, full_offset }
}

fn distance(answer: usize, rival: usize) -> usize {
    let difference = answer.abs_diff(rival);
    difference.min(P - difference)
}

fn evaluate(full: &Path, folder: &Path, seed: u32, epoch: usize, prediction: &Forecast) -> Outcome<String> {
    let first = scores::epoch(full, seed, "first")?;
    if first <= epoch + 1 {
        return Err("no strictly later failed state available".into());
    }
    if folder != full {
        if epoch != 100 {
            return Err("an external prefix must use epoch 100".into());
        }
        forecast::check_prefix(folder, full, seed, first)?;
    }
    let history = fs::read_to_string(full.join(format!("v2-{seed}-failures.csv")))?;
    let mut lines = history.lines().skip(1);
    let mut last = 0;
    let mut later = 0;
    let mut hits = 0;
    let mut complete_hits = 0;
    for index in 0..first {
        let (row, rival, _, _) = witness(lines.next().ok_or("missing recorded error")?, index)?;
        last = distance(row[2] as usize, rival);
        if index > epoch && index >= 1000 {
            later += 1;
            hits += usize::from(last == prediction.order[0]);
            complete_hits += usize::from(last == prediction.full_offset);
        }
    }
    if lines.next().is_some() {
        return Err("unexpected error after the first solution".into());
    }
    let rank = prediction.order.iter().position(|&offset| offset == last).map_or(0, |index| index + 1);
    Ok(format!(",{first},{last},{rank},{later},{hits},{complete_hits}"))
}

pub(super) fn report(directory: &Path, seeds: &[u32], requested: &[String], arguments: &[String]) -> Outcome {
    let comparisons = arguments.iter().find_map(|value| value.strip_prefix("witness_directory=")).map(Path::new);
    let outcome = if comparisons.is_some() {
        ",first_solution,last_offset,forecast_rank,late_witnesses,late_hits,late_full_profile_hits"
    } else {
        ""
    };
    println!(
        "seed,epoch,leader,second,third,fourth,positive_weight,minimum_gap,normalized_gap,predicted_offset,full_profile_offset{outcome}"
    );
    for &seed in seeds {
        let name = format!("seed-{seed}");
        let folder = directory.join(&name);
        for selection in requested {
            let epoch = scores::epoch(&folder, seed, selection)?;
            let prediction = predict(&training_profile(&folder, seed, epoch)?);
            let result = match comparisons {
                None => String::new(),
                Some(path) => evaluate(&path.join(&name), &folder, seed, epoch, &prediction)?,
            };
            let [leader, second, third, fourth] = prediction.frequencies;
            let normalized = if prediction.strength > 0.0 { prediction.gap / prediction.strength } else { 0.0 };
            println!(
                "{seed},{epoch},{leader},{second},{third},{fourth},{},{},{normalized},{},{}{result}",
                prediction.strength, prediction.gap, prediction.order[0], prediction.full_offset,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::additive_spectrum::characters::Wave;

    #[test]
    fn opposite_offsets_coincide_and_the_smallest_even_gap_survives_a_sine() {
        for answer in 0..P {
            for offset in 1..=PAIRS {
                assert_eq!(distance(answer, (answer + offset) % P), offset);
                assert_eq!(distance(answer, (answer + P - offset) % P), offset);
            }
        }
        let wave = Wave::new(14);
        let profile = std::array::from_fn(|offset| {
            wave.cosine[offset] + (std::f64::consts::TAU * (14 * offset % P) as f64 / P as f64).sin()
        });
        let prediction = predict(&profile);
        assert_eq!(prediction.frequencies[0], 14);
        assert_eq!(prediction.order[0], 7);
        assert_eq!(prediction.full_offset, 7);
        assert!((prediction.strength - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_flat_profile_abstains_instead_of_guessing_offset_one() {
        let result = predict(&[0.0; P]);
        assert_eq!(result.order, [0; PAIRS]);
        assert_eq!(result.strength, 0.0);
    }
}
