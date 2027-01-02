//! Fix four frequency pairs at initialization or epoch 100 and intervene
//! on the eventual first solution without re-ranking its classes.
use super::{Mode, Profile, Scores, margin, mean, project, ranked_modes, scores};
use crate::Outcome;
use std::fs;
use std::path::Path;

const SELECTED: usize = 4;
const EARLY: usize = 100;

pub(super) fn check_prefix(early: &Path, full: &Path, seed: u32, first: usize) -> Outcome {
    if first <= EARLY || first > 100_000 || scores::epoch(early, seed, "terminal")? != EARLY {
        return Err("expected a 100-epoch prefix and a later first solution".into());
    }
    for (directory, budget, count) in [(early, EARLY, EARLY), (full, 100_000, first)] {
        let log = fs::read_to_string(directory.join("training.log"))?;
        let expected = format!(
            "d=32 depth=4 seed={seed} budget={budget} schedule=constant peak=1 momentum=0 wd=0 wde=0 optimizer=sgd full_batch=true stop_at_solution=true residual=true"
        );
        let verification = format!("KL0 passed on {} training rows before {count} updates", 4704 * count);
        if log.lines().next() != Some(expected.as_str()) || !log.lines().any(|line| line == verification) {
            return Err("expected the same unit-rate GD settings and KL0 on every update".into());
        }
    }
    for (name, rows) in [
        ("scores.csv".to_owned(), 4),
        (format!("v2-{seed}-gradients.csv"), EARLY + 1),
        (format!("v2-{seed}-failures.csv"), EARLY + 2),
    ] {
        let prefix = fs::read_to_string(early.join(&name))?;
        let original = fs::read_to_string(full.join(&name))?;
        if prefix.lines().count() != rows || !prefix.ends_with('\n') || !original.starts_with(&prefix) {
            return Err(format!("the prefix differs in {name}").into());
        }
    }
    Ok(())
}

/// A forecast uses only the early training rows. Neither its ranking
/// nor its weights depend on the final checkpoint or the held-out scores.
fn ranking(scores: &Scores) -> Vec<Mode> {
    let training = mean(&scores.rows[..scores.training]);
    ranked_modes(&training, &training, &scores.readout)
}

fn evaluate(order: &[Mode], final_order: &[Mode], rows: &[Profile]) -> Outcome<String> {
    let selected = &order[..SELECTED];
    let rank = order
        .iter()
        .position(|mode| mode.wave.frequency == final_order[0].wave.frequency)
        .ok_or("missing terminal leader")?
        + 1;
    let mut overlap = 0;
    let mut energy = 0.0;
    let mut covered = 0.0;
    for (position, mode) in final_order.iter().enumerate() {
        let power = mode.average.power();
        energy += power;
        if selected.iter().any(|chosen| chosen.wave.frequency == mode.wave.frequency) {
            overlap += usize::from(position < SELECTED);
            covered += power;
        }
    }
    if !energy.is_finite() || energy <= 0.0 {
        return Err("missing final character energy".into());
    }
    let equal: Profile = std::array::from_fn(|offset| {
        selected.iter().map(|mode| mode.wave.cosine[offset]).sum::<f64>() / SELECTED as f64
    });
    let result = project(rows, selected)?[SELECTED - 1];
    Ok(format!(
        "{rank},{overlap},{},{},{},{},{}",
        covered / energy,
        result.retained,
        result.removed,
        result.margin,
        margin(&equal)
    ))
}

fn forecast(early: &Path, full: &Path, seed: u32) -> Outcome {
    let first = scores::epoch(full, seed, "first")?;
    check_prefix(early, full, seed, first)?;
    let initial_order = ranking(&scores::read(early, seed, 0)?);
    let prefix = scores::read(early, seed, EARLY)?;
    let early_order = ranking(&prefix);
    let early_held = prefix.rows[prefix.training..].iter().filter(|row| margin(row) > 0.0).count();
    let final_scores = scores::read(full, seed, first)?;
    let rows = &final_scores.rows;
    if rows.iter().any(|row| margin(row) <= 0.0) {
        return Err("the first solution contains a nonpositive margin".into());
    }
    let training = mean(&rows[..final_scores.training]);
    let final_order = ranked_modes(&training, &mean(rows), &final_scores.readout);
    let initial = evaluate(&initial_order, &final_order, rows)?;
    let predicted = evaluate(&early_order, &final_order, rows)?;
    let terminal = evaluate(&final_order, &final_order, rows)?;
    println!("{seed},{first},{early_held},{initial},{predicted},{terminal}");
    Ok(())
}

pub(super) fn report(directory: &Path, seeds: &[u32], arguments: &[String]) -> Outcome {
    let early = arguments
        .iter()
        .find_map(|value| value.strip_prefix("early_directory="))
        .ok_or("quantity=forecast needs early_directory containing the 100-epoch prefixes")?;
    let mut header = String::from("seed,first_solution,early_held_correct");
    for point in ["initial", "early", "terminal"] {
        for metric in ["leader_rank", "overlap", "energy", "kept", "removed", "margin", "equal_gap"] {
            header.push_str(&format!(",{point}_{metric}"));
        }
    }
    println!("{header}");
    for &seed in seeds {
        let name = format!("seed-{seed}");
        forecast(&Path::new(early).join(&name), &directory.join(&name), seed)
            .map_err(|error| format!("seed {seed}: {error}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::additive_spectrum::{WIDTH, characters::Wave};
    use crate::data::P;

    #[test]
    fn forecasts_ignore_the_held_profile_and_detect_a_missing_leading_pair() -> Outcome {
        let training = Wave::new(11).cosine;
        let mut scores = Scores { rows: vec![training, training], training: 1, readout: [[0.0; P]; WIDTH] };
        let original = ranking(&scores);
        scores.rows[1] = Wave::new(33).cosine.map(|value| 1000.0 * value);
        let order = ranking(&scores);
        assert!(original.iter().zip(&order).all(|(left, right)| left.wave.frequency == right.wave.frequency));
        let mut displaced = ranking(&scores);
        displaced.swap(0, 10);
        let line = evaluate(&displaced, &order, &[training])?;
        assert!(line.starts_with("11,3,"));
        assert!(line.split(',').nth(2).unwrap().parse::<f64>()? < 1e-20);
        assert_eq!(evaluate(&order, &order, &[training])?.split(',').nth(3), Some("1"));
        Ok(())
    }
}
