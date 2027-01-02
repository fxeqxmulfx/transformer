//! Compare the total cross-entropy with log 2. A second, explicitly
//! counterfactual point tests what the architecture permits in isolation.
use super::{Interval, Network, SCALE, endpoints, selected_seeds, squared_norm, start};
use crate::data::{P, Row, Task};
use crate::{Outcome, list};
use std::path::Path;

type Profile = [Interval; P];

fn partition_logarithm(logits: &Profile) -> Interval {
    let peak = Interval::point(logits.iter().map(|entry| entry.upper()).max().unwrap());
    let mut mass = Interval::ZERO;
    for &score in logits {
        mass += (peak - score).decay();
    }
    assert!(mass.lower() > 0);
    mass.logarithm() + peak
}

fn loss(logits: &Profile, answer: usize) -> Interval {
    partition_logarithm(logits) - logits[answer]
}

fn minimum(first: Interval, second: Interval) -> Interval {
    Interval::new(first.lower().min(second.lower()), first.upper().min(second.upper()))
}

// Each order statistic is monotone in every coordinate. This also
// covers an uncertain ordering when the best two intervals overlap.
fn top_scores(logits: &Profile) -> (Interval, Interval) {
    let leading = |endpoint: fn(Interval) -> i128| {
        let mut first = i128::MIN;
        let mut second = i128::MIN;
        for &value in logits {
            let score = endpoint(value);
            second = second.max(first.min(score));
            first = first.max(score);
        }
        (first, second)
    };
    let lower = leading(Interval::lower);
    let upper = leading(Interval::upper);
    (Interval::new(lower.0, upper.0), Interval::new(lower.1, upper.1))
}

fn gap(logits: &Profile, answer: usize) -> (usize, Interval) {
    let rivals = (0..P).filter(|&class| class != answer);
    let rival = rivals.clone().max_by_key(|&class| logits[class].lower()).unwrap();
    let upper = rivals.map(|class| logits[class].upper()).max().unwrap();
    (rival, logits[answer] - Interval::new(logits[rival].lower(), upper))
}

struct Split {
    count: usize,
    errors: usize,
    total: Interval,
    baseline: Interval,
    lead: Interval,
    excess: Interval,
    profile: Profile,
    weakest: (Row, usize, Interval),
}

impl Split {
    fn evaluate(model: &Network, rows: &[Row]) -> Outcome<Self> {
        let mut profile = [Interval::ZERO; P];
        let mut total = Interval::ZERO;
        let mut baseline = Interval::ZERO;
        let mut lead = None;
        let mut excess = Interval::ZERO;
        let mut errors = 0;
        let mut weakest = None;
        for &row in rows {
            let logits = model.logits(row);
            let answer = row[2] as usize;
            let (rival, margin) = gap(&logits, answer);
            if margin.upper() <= 0 {
                errors += 1;
            } else if margin.lower() <= 0 {
                return Err(format!("unresolved answer on {row:?}").into());
            }
            if weakest.is_none_or(|(_, _, before): (Row, usize, Interval)| margin.lower() < before.lower()) {
                weakest = Some((row, rival, margin));
            }
            let partition = partition_logarithm(&logits);
            let (best, second) = top_scores(&logits);
            let separation = best - second;
            lead = Some(lead.map_or(separation, |before| minimum(before, separation)));
            baseline += partition - best;
            total += partition - logits[answer];
            excess += best - logits[answer];
            for (offset, value) in profile.iter_mut().enumerate() {
                *value += logits[(answer + offset) % P];
            }
        }
        let weakest = weakest.ok_or("empty split")?;
        Ok(Self { count: rows.len(), errors, total, baseline, lead: lead.ok_or("no lead")?, excess, profile, weakest })
    }

    fn report(&self, prefix: &str, split: &str) -> Outcome {
        let threshold = Interval::ONE.times(2).logarithm();
        let certified = self.total.upper() < threshold.lower();
        let cutoff = self.baseline + self.lead;
        let difference = self.total - self.baseline - self.excess;
        if difference.lower() > 0 || difference.upper() < 0 || cutoff.upper() < threshold.lower() {
            return Err("inconsistent excess loss or threshold".into());
        }
        let exact_test = if self.total.upper() < cutoff.lower() {
            if self.errors != 0 {
                return Err("a wrong answer passed the strict test".into());
            }
            "pass"
        } else if self.total.lower() >= cutoff.upper() {
            if self.errors == 0 {
                return Err("a correct table failed the strict test".into());
            }
            "fail"
        } else {
            "unresolved"
        };
        let mean = self.total.divide(self.count as i128);
        let average = self.profile.map(|score| score.divide(self.count as i128));
        let profile_loss = loss(&average, 0);
        if self.errors as i128 * threshold.lower() > self.total.upper() || profile_loss.lower() > mean.upper() {
            return Err("classification or Jensen bound violated".into());
        }
        let ([left, right, answer], rival, margin) = self.weakest;
        println!(
            "{prefix},{split},{},{},{certified},{},{},{},{},{left},{right},{answer},{rival},{},{},{},{},{},{exact_test}",
            self.count,
            self.errors,
            endpoints(self.total),
            endpoints(mean),
            endpoints(profile_loss),
            endpoints(gap(&average, 0).1),
            endpoints(margin),
            endpoints(self.baseline.divide(self.count as i128)),
            endpoints(self.lead),
            endpoints(self.excess),
            endpoints(cutoff.divide(self.count as i128))
        );
        Ok(())
    }

    fn join(&self, other: &Self) -> Self {
        Self {
            count: self.count + other.count,
            errors: self.errors + other.errors,
            total: self.total + other.total,
            baseline: self.baseline + other.baseline,
            lead: minimum(self.lead, other.lead),
            excess: self.excess + other.excess,
            profile: std::array::from_fn(|index| self.profile[index] + other.profile[index]),
            weakest: if self.weakest.2.lower() < other.weakest.2.lower() { self.weakest } else { other.weakest },
        }
    }
}

// This is an existence test in weight space. The probe is never written
// to a checkpoint or used as an initial point for a training run.
fn challenge(weights: &[Interval], row: Row, rival: usize) -> Outcome<Vec<Interval>> {
    let current = Network::new(weights);
    let margin = -current.rival_gap(row, rival);
    let gradient = current.margin_gradient(row, rival);
    let square = squared_norm(&gradient);
    if margin.lower() <= 0 || square.lower() <= 0 {
        return Err("select a strict answer with a nonzero margin gradient".into());
    }
    let coefficient = margin.times(5).divide(4) * square.reciprocal();
    let displaced: Vec<_> = weights.iter().zip(gradient).map(|(&value, slope)| value - coefficient * slope).collect();
    let advantage = Network::new(&displaced).rival_gap(row, rival);
    if advantage.lower() <= 0 {
        return Err("the linear prediction did not produce a certified mistake".into());
    }
    let motion: Vec<_> = weights.iter().zip(&displaced).map(|(&before, &after)| after - before).collect();
    eprintln!(
        "challenge row={row:?} rival={rival} scale={SCALE} motion_squared={} rival_advantage={}",
        endpoints(squared_norm(&motion)),
        endpoints(advantage)
    );
    Ok(displaced)
}

fn unit_response(weights: &[Interval], seed: u32, kind: &str, row: Row, rival: usize) {
    let model = Network::new(weights);
    let gradient = model.training(&Task::Addition.split(seed).0).gradient;
    let after: Vec<_> = weights.iter().zip(gradient).map(|(&value, partial)| value - partial).collect();
    let current_margin = -model.rival_gap(row, rival);
    let next_margin = -Network::new(&after).rival_gap(row, rival);
    eprintln!(
        "unit_response seed={seed} point={kind} row={row:?} rival={rival} scale={SCALE} margin={} gain={}",
        endpoints(current_margin),
        endpoints(next_margin - current_margin)
    );
}

fn inspect(weights: &[Interval], seed: u32, epoch: usize, kind: &str) -> Outcome<Split> {
    let (training, held) = Task::Addition.split(seed);
    let model = Network::new(weights);
    let observed = Split::evaluate(&model, &training)?;
    let missing = Split::evaluate(&model, &held)?;
    let prefix = format!("{seed},{epoch},{kind},{SCALE}");
    observed.report(&prefix, "training")?;
    missing.report(&prefix, "held")?;
    observed.join(&missing).report(&prefix, "full")?;
    Ok(missing)
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<String>(arguments, "epochs", "terminal");
    let challenged = list::<bool>(arguments, "challenge", "false")[0];
    let response = list::<bool>(arguments, "unit_response", "false")[0];
    println!(concat!(
        "seed,epoch,point,scale,split,count,errors,certified,total_lower,total_upper,mean_lower,mean_upper,",
        "profile_loss_lower,profile_loss_upper,profile_gap_lower,profile_gap_upper,",
        "left,right,answer,rival,margin_lower,margin_upper,baseline_mean_lower,baseline_mean_upper,",
        "lead_lower,lead_upper,excess_lower,excess_upper,cutoff_mean_lower,cutoff_mean_upper,exact_test"
    ));
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        for selection in &epochs {
            let epoch = crate::comparison::checkpoint_epoch(&folder, seed, selection)?;
            let weights = start(&folder, seed, epoch, 0)?;
            let kind = if epoch == 0 { "initial" } else { "checkpoint" };
            let held = inspect(&weights, seed, epoch, kind)?;
            let (row, rival, _) = held.weakest;
            if response {
                unit_response(&weights, seed, kind, row, rival);
            }
            if challenged {
                let point = challenge(&weights, row, rival)?;
                inspect(&point, seed, epoch, "challenge")?;
                if response {
                    unit_response(&point, seed, "challenge", row, rival);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smoothness::enclosure::initial;
    use crate::smoothness::enclosure::network::TangentModel;

    #[test]
    fn label_free_order_statistics_include_crossings_and_ties() {
        let mut scores = [Interval::ZERO; P];
        assert_eq!(top_scores(&scores), (Interval::ZERO, Interval::ZERO));
        scores[1] = Interval::new(4, 7);
        scores[10] = Interval::new(2, 10);
        scores[58] = Interval::new(1, 9);
        assert_eq!(top_scores(&scores), (Interval::new(4, 10), Interval::new(2, 9)));
        scores[68] = Interval::point(12);
        assert_eq!(top_scores(&scores), (Interval::point(12), Interval::new(4, 10)));
    }

    #[test]
    fn both_ties_and_strict_errors_consume_the_threshold() {
        let mut logits = [Interval::point(-100 * SCALE); P];
        logits[0] = Interval::ZERO;
        assert!(loss(&logits, 0).upper() < SCALE / 100);
        logits[1] = Interval::ZERO;
        let threshold = Interval::ONE.times(2).logarithm();
        assert!(loss(&logits, 0).upper() >= threshold.lower());
        assert_eq!(gap(&logits, 0).1, Interval::ZERO);
        logits[1] = Interval::ONE;
        assert!(loss(&logits, 0).lower() > threshold.upper());
    }

    #[test]
    fn the_margin_pullback_matches_the_directional_forward_pass() -> Outcome {
        let weights = initial::weights(41);
        let row = [20, 87, 10];
        let rival = 29;
        let model = Network::new(&weights);
        let gradient = model.margin_gradient(row, rival);
        let (_, slopes) = TangentModel::new(&weights, &gradient)?.logits(row)?;
        let difference = slopes[10] - slopes[rival] - squared_norm(&gradient);
        assert!(difference.lower() <= 0 && difference.upper() >= 0);
        assert!(difference.upper() - difference.lower() < SCALE / 1_000_000_000);
        Ok(())
    }

    #[test]
    fn the_independent_forward_loss_encloses_the_training_mean() -> Outcome {
        let model = Network::new(&initial::weights(41));
        let rows = [[20, 87, 10], [0, 0, 0], [85, 12, 0]];
        let average = Split::evaluate(&model, &rows)?.total.divide(rows.len() as i128);
        let other = model.training(&rows).loss;
        assert!(average.lower() <= other.upper() && average.upper() >= other.lower());
        Ok(())
    }
}
