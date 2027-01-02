//! Read a complete unit-rate run. Recompute the final loss and gradient
//! because the optimizer records those values only before each update.
use super::{DEADLINE, Point};
use crate::Outcome;
use crate::smoothness::{Objective, PARAMETERS, norm};
use std::fs;
use std::path::Path;

pub(super) struct History {
    pub(super) points: Vec<Point>,
    pub(super) failed_epochs: usize,
}

fn gradients(text: &str) -> Outcome<Vec<Point>> {
    let mut lines = text.lines();
    if lines.next() != Some("epoch,loss,gradient_norm,smallest_group_norm,largest_group_norm") {
        return Err("missing gradient history header".into());
    }
    let mut points = Vec::new();
    for (expected, line) in lines.enumerate() {
        let fields: Vec<_> = line.split(',').collect();
        let [epoch, loss, gradient, smallest, largest] = fields[..] else {
            return Err(format!("malformed gradient record at {expected}").into());
        };
        let (smallest, largest) = (smallest.parse::<f64>()?, largest.parse::<f64>()?);
        if epoch.parse::<usize>()? != expected || !(0.0 <= smallest && smallest <= largest && largest.is_finite()) {
            return Err(format!("inconsistent gradient record at {expected}").into());
        }
        points.push(Point::new(loss.parse()?, gradient.parse()?)?);
    }
    Ok(points)
}

pub(super) fn read(directory: &Path, seed: u32) -> Outcome<History> {
    let mut points = gradients(&fs::read_to_string(directory.join(format!("v2-{seed}-gradients.csv")))?)?;
    let terminal = points.len();
    let failures = fs::read_to_string(directory.join(format!("v2-{seed}-failures.csv")))?;
    let mut lines = failures.lines();
    if lines.next() != Some("epoch,left,right,answer,rival,answer_score,rival_score") {
        return Err("missing failure history header".into());
    }
    let mut failed_epochs = 0;
    for line in lines {
        let (epoch, _) = line.split_once(',').ok_or("malformed failure record")?;
        if epoch.parse::<usize>()? != failed_epochs {
            return Err("nonconsecutive failures".into());
        }
        failed_epochs += 1;
    }
    let log = fs::read_to_string(directory.join("training.log"))?;
    let configuration = format!(
        "d=32 depth=4 seed={seed} budget={DEADLINE} schedule=constant peak=1 momentum=0 wd=0 wde=0 optimizer=sgd full_batch=true stop_at_solution="
    );
    let stop = match log.lines().next().and_then(|line| line.strip_prefix(&configuration)) {
        Some("true residual=true") => true,
        Some("false residual=true") => false,
        _ => return Err("expected unit-rate full gradient descent".into()),
    };
    let hit = (failed_epochs <= terminal).then_some(failed_epochs);
    let expected = if stop { hit.unwrap_or(DEADLINE) } else { DEADLINE };
    let verification = format!("KL0 passed on {} training rows before {terminal} updates", 4704 * terminal);
    if terminal == 0
        || terminal > DEADLINE
        || failed_epochs > DEADLINE + 1
        || expected != terminal
        || !log.lines().any(|line| line == verification)
        || !log.lines().any(|line| line.ends_with(&format!("first full {hit:?}")))
    {
        return Err("incomplete or inconsistent training history".into());
    }
    let bytes = fs::read(directory.join(format!("addition-v2-sgd-full-{seed}-{terminal}.bin")))?;
    if bytes.len() != PARAMETERS * 8 {
        return Err("invalid terminal checkpoint length".into());
    }
    let weights: Vec<f64> = bytes.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes).collect();
    if weights.iter().any(|weight| !weight.is_finite()) {
        return Err("nonfinite terminal checkpoint".into());
    }
    let mut objective = Objective::for_seed(seed);
    let initial = objective.run.w.clone();
    let (loss, gradient) = objective.evaluate(&initial);
    if points[0] != Point::new(loss, norm(&gradient))? {
        return Err("recorded initial loss or gradient differs from the seed".into());
    }
    let (loss, gradient) = objective.evaluate(&weights);
    points.push(Point::new(loss, norm(&gradient))?);
    Ok(History { points, failed_epochs })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_incomplete_or_nonfinite_measurements() {
        let header = "epoch,loss,gradient_norm,smallest_group_norm,largest_group_norm\n";
        assert_eq!(gradients(&format!("{header}0,1,2,0.1,0.2")).unwrap().len(), 1);
        for row in ["1,1,2,3,4", "0,1,2,4,3", "0,1,2,3", "0,NaN,2,3,4", "0,1,inf,3,4"] {
            assert!(gradients(&format!("{header}{row}")).is_err());
        }
    }
}
