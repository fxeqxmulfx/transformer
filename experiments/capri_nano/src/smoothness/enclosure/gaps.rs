//! Decompose each certified losing margin into the mean training gap
//! at the same additive offset and the deviation of this particular row.
use super::{Interval, Network, SCALE, endpoints, selected_seeds, squared_norm, start};
use crate::data::{P, Row, Task};
use crate::{Outcome, list};
use std::path::Path;

#[derive(Debug)]
struct ErrorRow {
    split: &'static str,
    row: Row,
    rival: usize,
    gap: Interval,
}

impl ErrorRow {
    fn offset(&self) -> usize {
        (self.rival + P - self.row[2] as usize) % P
    }
}

fn observe(errors: &mut Vec<ErrorRow>, split: &'static str, row: Row, logits: &[Interval; P]) -> bool {
    let answer = row[2] as usize;
    let Some(winner) = (0..P).max_by_key(|&class| logits[class].lower()) else {
        return false;
    };
    if (0..P).any(|class| class != winner && logits[class].upper() >= logits[winner].lower()) {
        return false;
    }
    if winner != answer {
        errors.push(ErrorRow { split, row, rival: winner, gap: logits[answer] - logits[winner] });
    }
    true
}

fn accumulate(profile: &mut [Interval; P], row: Row, logits: &[Interval; P]) {
    let answer = row[2] as usize;
    for (offset, total) in profile.iter_mut().enumerate().skip(1) {
        *total += logits[answer] - logits[(answer + offset) % P];
    }
}

fn analyze(directory: &Path, seed: u32, epoch: usize, boundary: bool) -> Outcome {
    let weights = start(directory, seed, epoch, 0)?;
    let model = if boundary { Network::boundary(&weights)? } else { Network::new(&weights) };
    let (training, held) = Task::Addition.split(seed);
    let mut profile = [Interval::ZERO; P];
    let mut errors = Vec::new();
    let mut resolved = true;
    let evaluation = model.inspect_training(&training, |row, logits| {
        accumulate(&mut profile, row, logits);
        resolved &= observe(&mut errors, "training", row, logits);
    });
    for &row in &held {
        resolved &= observe(&mut errors, "held", row, &model.logits(row));
    }
    if !resolved {
        return Err("could not certify a unique winner on every pair".into());
    }
    let means = profile.map(|value| value.divide(training.len() as i128));
    let minimum = means[1..].iter().map(|mean| mean.lower()).min().unwrap();
    let square = squared_norm(&evaluation.gradient);
    // On the boundary, square refers to the derivative of the limiting
    // objective with respect to the supplied representatives of directions.
    eprintln!(
        "seed={seed} epoch={epoch} boundary={boundary} scale={SCALE} errors={} loss={} derivative_squared={} least_profile_lower={minimum}",
        errors.len(),
        endpoints(evaluation.loss),
        endpoints(square)
    );
    for error in errors {
        let offset = error.offset();
        let mean = means[offset];
        let [left, right, answer] = error.row;
        println!(
            "{seed},{epoch},{boundary},{SCALE},{},{left},{right},{answer},{},{offset},{},{},{}",
            error.split,
            error.rival,
            endpoints(error.gap),
            endpoints(mean),
            endpoints(error.gap - mean)
        );
    }
    Ok(())
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<String>(arguments, "epochs", "terminal");
    let boundary = list::<bool>(arguments, "boundary", "false")[0];
    let seeds = selected_seeds(arguments, directory)?;
    println!(concat!(
        "seed,epoch,boundary,scale,split,left,right,answer,winner,offset,margin_lower,margin_upper,",
        "profile_lower,profile_upper,deviation_lower,deviation_upper"
    ));
    for seed in seeds {
        let folder = directory.join(format!("seed-{seed}"));
        for selection in &epochs {
            let epoch = crate::comparison::checkpoint_epoch(&folder, seed, selection)?;
            analyze(&folder, seed, epoch, boundary)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_offsets_wrap_and_uncertain_winners_stop_the_check() {
        let mut errors = Vec::new();
        let mut profile = [Interval::ZERO; P];
        let mut logits = [Interval::ZERO; P];
        let row = [60, 36, 96];
        logits[96] = Interval::ONE;
        assert!(observe(&mut errors, "training", row, &logits));
        assert!(errors.is_empty());
        accumulate(&mut profile, row, &logits);
        assert_eq!(profile[1], Interval::ONE);
        logits[0] = Interval::new(SCALE, SCALE * 2);
        assert!(!observe(&mut errors, "held", row, &logits));
        logits[0] = Interval::point(SCALE * 3);
        assert!(observe(&mut errors, "held", row, &logits));
        assert_eq!(errors[0].offset(), 1);
        assert_eq!(errors[0].gap - profile[1], Interval::point(-3 * SCALE));
    }

    #[test]
    fn boundary_is_scale_invariant_and_rejects_zero_groups() {
        let mut weights = super::super::initial::weights(421);
        let first = Network::boundary(&weights).unwrap().logits([19, 36, 55]);
        let scaled = weights.iter().map(|weight| weight.times(7)).collect::<Vec<_>>();
        let second = Network::boundary(&scaled).unwrap().logits([19, 36, 55]);
        for (original, multiple) in first.into_iter().zip(second) {
            assert!(original.lower() <= multiple.upper());
            assert!(multiple.lower() <= original.upper());
        }
        weights[..super::super::network::WIDTH].fill(Interval::ZERO);
        assert!(Network::boundary(&weights).is_err());
    }
}
