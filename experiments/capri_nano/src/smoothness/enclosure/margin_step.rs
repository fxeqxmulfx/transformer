//! Enclose the change of selected correct-versus-rival gaps under one
//! real GD step. Decompose each gap, derivative and change by character.
use super::initial::character_cosines;
use super::network::TangentModel;
use super::{Interval, Network, SCALE, endpoints, selected_seeds, start};
use crate::data::{P, Row, Task};
use crate::{Outcome, list};
use std::path::Path;

type Profile = [Interval; P];

#[derive(Clone, Copy)]
struct Probe {
    row: Row,
    rival: usize,
}

fn probe(text: &str) -> Outcome<Probe> {
    let (operands, rival) = text.split_once('=').ok_or("expected left+right=rival")?;
    let (left, right) = operands.split_once('+').ok_or("expected left+right=rival")?;
    let left = left.parse::<u32>()?;
    let right = right.parse::<u32>()?;
    let rival = rival.parse::<usize>()?;
    if left >= P as u32 || right >= P as u32 || rival >= P {
        return Err("token outside the addition table".into());
    }
    let answer = (left + right) % P as u32;
    if rival == answer as usize {
        return Err("the rival must differ from the correct answer".into());
    }
    Ok(Probe { row: [left, right, answer], rival })
}

fn rate(text: &str) -> Outcome<Interval> {
    match text {
        "0.5" => Ok(Interval::ONE.divide(2)),
        "1" | "1.0" => Ok(Interval::ONE),
        "2" | "2.0" => Ok(Interval::ONE.times(2)),
        _ => Err("select learning_rate=0.5, 1 or 2".into()),
    }
}

// The two class positions receive the conjugate pair's real inverse
// transform. Subtract before summing to cancel the constant component.
fn frequency_gap(cosines: &Profile, scores: &Profile, answer: usize, rival: usize, frequency: usize) -> Interval {
    let mut total = Interval::ZERO;
    for (class, &score) in scores.iter().enumerate() {
        let cosine = |token: usize| cosines[(class.abs_diff(token) * frequency) % P];
        total += score * (cosine(answer) - cosine(rival));
    }
    total.times(2).divide(P as i128)
}

struct Changes {
    profile: Profile,
    current: Profile,
    linear: Profile,
    next: Profile,
}

impl Changes {
    fn report(&self, prefix: &str, answer: usize, rival: usize, details: bool) -> Outcome {
        let profiles = [&self.profile, &self.current, &self.linear, &self.next];
        let total = profiles.map(|values| values[answer] - values[rival]);
        let show = |selection: &str, [profile, current, linear, next]: [Interval; 4]| {
            let gain = next - current;
            println!(
                "{prefix},{selection},{},{},{},{},{},{}",
                endpoints(profile),
                endpoints(current),
                endpoints(linear),
                endpoints(next),
                endpoints(gain),
                endpoints(gain - linear)
            );
        };
        show("all", total);
        let cosines = character_cosines();
        let mut reconstructed = [Interval::ZERO; 4];
        for frequency in 1..=P / 2 {
            let parts = profiles.map(|scores| frequency_gap(&cosines, scores, answer, rival, frequency));
            if details {
                show(&frequency.to_string(), parts);
            }
            for (result, part) in reconstructed.iter_mut().zip(parts) {
                *result += part;
            }
        }
        for (result, direct) in reconstructed.iter().zip(total) {
            if result.lower() > direct.upper() || result.upper() < direct.lower() {
                return Err("Fourier reconstruction excludes the direct gap".into());
            }
        }
        Ok(())
    }
}

struct Request {
    rate: Interval,
    probes: Vec<Probe>,
    details: bool,
    check_table: bool,
}

impl Request {
    fn analyze(&self, directory: &Path, seed: u32, epoch: usize) -> Outcome {
        let weights = start(directory, seed, epoch, 0)?;
        let (training, held) = Task::Addition.split(seed);
        let current = Network::new(&weights);
        let mut profile = [Interval::ZERO; P];
        let evaluation = current.inspect_training(&training, |row, logits| {
            for (offset, value) in profile.iter_mut().enumerate() {
                *value += logits[(row[2] as usize + offset) % P];
            }
        });
        let profile = profile.map(|value| value.divide(training.len() as i128));
        let direction: Vec<_> = evaluation.gradient.iter().map(|&partial| -(partial * self.rate)).collect();
        let tangent = TangentModel::new(&weights, &direction)?;
        let after: Vec<_> = weights.iter().zip(direction).map(|(&value, step)| value + step).collect();
        let next = Network::new(&after);
        if self.check_table {
            let rows = [training, held].concat();
            for (position, model) in [("before", &current), ("after", &next)] {
                let predictions = model.predictions(&rows);
                let minimum = predictions.minimum.ok_or("empty addition table")?;
                eprintln!(
                    "seed={seed} epoch={epoch} rate_units={} scale={SCALE} {position} correct={} failed={} unresolved={} minimum={}",
                    self.rate.lower(),
                    predictions.correct,
                    predictions.failed,
                    predictions.unresolved,
                    endpoints(minimum)
                );
                if predictions.unresolved != 0 {
                    return Err("inconclusive classification on the complete table".into());
                }
            }
        }
        for &Probe { row, rival } in &self.probes {
            let [left, right, answer] = row;
            let answer = answer as usize;
            let (values, linear) = tangent.logits(row)?;
            let changes = Changes {
                profile: std::array::from_fn(|token| profile[(token + P - answer) % P]),
                current: values,
                linear,
                next: next.logits(row),
            };
            let prefix = format!("{seed},{epoch},{},{SCALE},{left},{right},{answer},{rival}", self.rate.lower());
            changes.report(&prefix, answer, rival, self.details)?;
        }
        Ok(())
    }
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<String>(arguments, "epochs", "terminal");
    let rates = list::<String>(arguments, "learning_rate", "1");
    if rates.len() != 1 {
        return Err("select one constant rate".into());
    }
    let request = Request {
        rate: rate(&rates[0])?,
        probes: list::<String>(arguments, "probes", "").iter().map(|text| probe(text)).collect::<Outcome<_>>()?,
        details: list::<bool>(arguments, "details", "false")[0],
        check_table: list::<bool>(arguments, "check_table", "false")[0],
    };
    println!(concat!(
        "seed,epoch,rate_units,scale,left,right,answer,rival,frequency,profile_lower,profile_upper,",
        "current_lower,current_upper,linear_lower,linear_upper,next_lower,next_upper,",
        "gain_lower,gain_upper,remainder_lower,remainder_upper"
    ));
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        for selection in &epochs {
            let epoch = crate::comparison::checkpoint_epoch(&folder, seed, selection)?;
            request.analyze(&folder, seed, epoch)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_probe_must_include_a_genuine_rival() -> Outcome {
        assert_eq!(probe("85+12=85")?.row, [85, 12, 0]);
        for invalid in ["", "85+12=0", "97+1=2", "1+97=2", "1+1=97", "1+2", "1=2"] {
            assert!(probe(invalid).is_err());
        }
        assert!(rate("NaN").is_err());
        Ok(())
    }

    #[test]
    fn one_cosine_wave_contributes_to_just_its_own_pair() {
        let cosines = character_cosines();
        let scores = std::array::from_fn(|index| cosines[(index * 43) % P]);
        let direct = scores[55] - scores[48];
        assert!(direct.upper() < -SCALE / 10 || direct.lower() > SCALE / 10);
        for frequency in 1..=P / 2 {
            let part = frequency_gap(&cosines, &scores, 55, 48, frequency);
            let expected = if frequency == 43 { direct } else { Interval::ZERO };
            assert!(part.lower() <= expected.upper() && expected.lower() <= part.upper());
            assert!(part.upper() - part.lower() < 1 << 22);
        }
    }
}
