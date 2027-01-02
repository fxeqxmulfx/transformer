//! Check additive consistency of the complete table of strict winners.
//! Anchor selection and the inferred errors use only training labels.
mod bounds;
mod history;
pub(crate) use history::WinnerHistory;

#[cfg(test)]
mod tests;

use super::{P, scores};
use crate::Outcome;
use crate::coverage::connected;
use crate::data::Row;
use crate::model::Q;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

fn winner(logits: &[f64; Q]) -> Outcome<usize> {
    let scores = &logits[..P];
    let best = (0..P).max_by(|&left, &right| scores[left].total_cmp(&scores[right])).unwrap();
    if scores.iter().enumerate().any(|(class, &score)| !score.is_finite() || (class != best && score >= scores[best])) {
        return Err("every input must have a unique finite winning score".into());
    }
    Ok(best)
}

/// Count bad rectangles through each possible anchor. A column gives an
/// opposite corner exactly when the two column differences disagree.
fn incident<const SIZE: usize>(winners: &[usize]) -> Vec<usize> {
    assert_eq!(winners.len(), SIZE * SIZE);
    let mut counts = vec![0; winners.len()];
    for first in 0..SIZE {
        for second in 0..first {
            let mut frequency = [0; SIZE];
            let mut differences = [0; SIZE];
            for (column, value) in differences.iter_mut().enumerate() {
                *value = (winners[first * SIZE + column] + SIZE - winners[second * SIZE + column]) % SIZE;
                frequency[*value] += 1;
            }
            for (column, difference) in differences.into_iter().enumerate() {
                let failures = SIZE - frequency[difference];
                counts[first * SIZE + column] += failures;
                counts[second * SIZE + column] += failures;
            }
        }
    }
    counts
}

fn reconstruct<const SIZE: usize>(winners: &[usize], anchor: usize, index: usize) -> usize {
    let first = winners[index / SIZE * SIZE + anchor % SIZE];
    let second = winners[anchor / SIZE * SIZE + index % SIZE];
    (first + second + SIZE - winners[anchor]) % SIZE
}

#[derive(Debug, PartialEq)]
struct Estimate {
    violations: usize,
    minimum: usize,
    training_errors: usize,
    accepted: Option<(usize, usize)>,
}

fn estimate<const SIZE: usize>(winners: &[usize], training: &[Row]) -> Outcome<Estimate> {
    if !(2..=127).contains(&SIZE) || winners.len() != SIZE * SIZE || winners.iter().any(|&class| class >= SIZE) {
        return Err("expected a square table of residue classes".into());
    }
    let mut mask = [0_u128; SIZE];
    let mut examples = Vec::with_capacity(training.len());
    let mut training_errors = 0;
    for &[left, right, answer] in training {
        let [left, right, answer] = [left as usize, right as usize, answer as usize];
        if left >= SIZE || right >= SIZE || answer >= SIZE || mask[left] & (1 << right) != 0 {
            return Err("invalid training pattern".into());
        }
        mask[left] |= 1 << right;
        let index = left * SIZE + right;
        examples.push((index, answer));
        training_errors += usize::from(winners[index] != answer);
    }
    if !connected(&mask) {
        return Err("training labels do not connect every row and column".into());
    }
    let counts = incident::<SIZE>(winners);
    let total = counts.iter().sum::<usize>();
    let violations = total / 4;
    if total != 4 * violations || (violations != 0 && violations < (SIZE - 1).pow(2)) {
        return Err("invalid violation count".into());
    }
    let mut anchors = (0..SIZE * SIZE).collect::<Vec<_>>();
    anchors.sort_unstable_by_key(|&index| (counts[index], index));
    let minimum = counts[anchors[0]];
    let accepted = anchors
        .into_iter()
        .find(|&anchor| examples.iter().all(|&(index, answer)| reconstruct::<SIZE>(winners, anchor, index) == answer))
        .map(|anchor| (anchor, counts[anchor]));
    Ok(Estimate { violations, minimum, training_errors, accepted })
}

pub(super) const HEADER: &str = concat!(
    "seed,epoch,violations,mean_fourth_power,minimum_incident,training_errors,",
    "anchor_left,anchor_right,inferred_errors,strict,checked_held_errors,",
    "minimum_degree,off_diagonal_squared,count_lower,count_upper"
);

pub(super) fn report(directory: &Path, seed: u32, epoch: usize, details: bool) -> Outcome {
    let run = scores::load_run(directory, seed, epoch)?;
    let winners = scores::unlabeled(&run.model, &run.w, winner)?;
    let Estimate { violations, minimum, training_errors, accepted } = estimate::<P>(&winners, &run.train)?;
    let evidence = bounds::Evidence::new(&run.train, training_errors, violations)?;
    let strict = training_errors == 0 && violations == 0;
    let mean = P.pow(4) - 4 * violations;
    let fields = if let Some((anchor, count)) = accepted {
        if details {
            let mut file = BufWriter::new(File::create(directory.join(format!("rectangle-errors-{epoch}.csv")))?);
            writeln!(file, "left,right,inferred,winner")?;
            for (index, &class) in winners.iter().enumerate() {
                let inferred = reconstruct::<P>(&winners, anchor, index);
                if class != inferred {
                    writeln!(file, "{},{},{inferred},{class}", index / P, index % P)?;
                }
            }
            file.flush()?;
        }
        format!("{},{},{count}", anchor / P, anchor % P)
    } else {
        String::from(",,")
    };
    // Only this cross-check reads held-out labels.
    let mut held = 0;
    for [left, right, answer] in run.heldout {
        let index = left as usize * P + right as usize;
        if accepted.is_some_and(|(anchor, _)| reconstruct::<P>(&winners, anchor, index) != answer as usize) {
            return Err("a reconstructed class disagrees with the held-out label".into());
        }
        held += usize::from(winners[index] != answer as usize);
    }
    let errors = held + training_errors;
    if strict != (errors == 0) || accepted.map_or(errors < P, |(_, count)| count != errors) {
        return Err("rectangle certificate disagrees with the labeled table".into());
    }
    evidence.verify(minimum, errors)?;
    println!("{seed},{epoch},{violations},{mean},{minimum},{training_errors},{fields},{strict},{held},{evidence}");
    Ok(())
}
