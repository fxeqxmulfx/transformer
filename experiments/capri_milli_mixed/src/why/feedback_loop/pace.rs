//! `why feedback-loop pace OUT.jsonl...`: does the ripening go with the clock or with its square? A reading of stored runs of `cut`.
//!
//! Ripeness is counted in updates of the natural run, one without a cut from the same model. In another run it is let grow at the
//! rate `(clock / clock of the natural run at the same ripeness)^power`, with the clocks as reported every 250 updates. The switch is
//! foretold where the ripeness is that of the natural run at its own switch. The clock of the run is read up to its switch, so
//! this foretells nothing in advance: it tells which powers go with the runs. After a program by the reviewer of this track.

use super::crossing;
use crate::Result;
use serde_json::Value;

const POWERS: [f64; 4] = [0.25, 0.5, 1.0, 2.0];
/// Updates of a step of the ripeness, and those after the end of a run in which its clock is taken to stand still.
const STEP: f64 = 25.0;
const BEYOND: f64 = 40_000.0;

/// The reports of a run, `[updates, clock, share of the hidden pairs right]`.
struct Course {
    model: String,
    update: u64,
    kind: String,
    length: u64,
    reports: Vec<[f64; 3]>,
}

fn read(line: &str) -> Result<Course> {
    let value: Value = serde_json::from_str(line)?;
    let whole = |name: &str| value[name].as_u64().ok_or(format!("no {name} in {line:.80}"));
    let text = |name: &str| value[name].as_str().ok_or(format!("no {name} in {line:.80}"));
    let number = |report: &Value, at: usize| report[at].as_f64().ok_or("a report without a number");
    let reports = value["reports"].as_array().ok_or("no reports")?.iter();
    let reports = reports.map(|one| Ok([number(one, 0)?, number(one, 3)?, number(one, 2)?])).collect::<Result<_>>()?;
    let kind = match text("kind")? {
        "own" => "own".into(),
        kind => format!("{kind}:{}", value["size"].as_f64().ok_or("no size")?),
    };
    Ok(Course { model: text("model")?.into(), update: whole("update")?, kind, length: whole("length")?, reports })
}

impl Course {
    /// Whether the spring held the clock of the network at 0.
    fn without_a_clock(&self) -> bool {
        self.kind == "held:0" || self.kind.starts_with("lent")
    }

    fn switch(&self) -> Option<f64> {
        crossing(&self.reports.iter().map(|one| [one[0], one[2]]).collect::<Vec<_>>(), 0.1)
    }

    /// The clock at `time`, on a line between two reports and at the last one after them.
    fn clock(&self, time: f64) -> f64 {
        let after = self.reports.partition_point(|one| one[0] <= time);
        match (self.reports.get(after.wrapping_sub(1)), self.reports.get(after)) {
            (Some(before), Some(next)) => {
                before[1] + (time - before[0]) / (next[0] - before[0]) * (next[1] - before[1])
            }
            _ => self.reports[self.reports.len() - 1][1],
        }
    }
}

/// When `run` has the ripeness of `natural` at `switch`.
fn foretold(natural: &Course, run: &Course, switch: f64, power: f64) -> f64 {
    let end = run.reports[run.reports.len() - 1][0] + BEYOND;
    let (mut ripeness, mut time) = (0.0, 0.0);
    while ripeness < switch && time < end {
        ripeness += STEP * (run.clock(time).max(0.0) / natural.clock(ripeness)).powf(power);
        time += STEP;
    }
    time
}

pub fn pace(files: &[String]) -> Result<()> {
    let mut all = Vec::new();
    for file in files {
        for line in std::fs::read_to_string(file)?.lines() {
            all.push(read(line)?);
        }
    }
    // Runs that lose the clock, and all others apart: the square of what each power misses, and the number of runs.
    let mut missed = [([0.0; POWERS.len()], 0); 2];
    println!("switch foretold at the powers {POWERS:?}");
    for natural in all.iter().filter(|one| one.kind == "own") {
        let Some(switch) = natural.switch() else { continue };
        println!("{} from {}: {switch:.0} without a cut", natural.model, natural.update);
        for run in
            all.iter().filter(|one| one.kind != "own" && (&one.model, one.update) == (&natural.model, natural.update))
        {
            let each = POWERS.map(|power| foretold(natural, run, switch, power));
            let came = run.switch();
            println!(
                "  {:14}{:6}  came {:7}  {each:6.0?}",
                run.kind,
                run.length,
                came.map_or("never".into(), |at| format!("{at:.0}"))
            );
            let Some(came) = came else { continue };
            let (squares, count) = &mut missed[usize::from(!run.without_a_clock())];
            squares.iter_mut().zip(each).for_each(|(sum, one)| *sum += (one - came).powi(2));
            *count += 1;
        }
    }
    for (name, (squares, count)) in ["without a clock of its own", "all others"].iter().zip(missed) {
        println!("{name}: {count} runs, missed by {:.0?}", squares.map(|square| (square / f64::from(count)).sqrt()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn course(clock: f64) -> Course {
        let reports = (0..100).map(|at| [250.0 * f64::from(at), clock, 0.0]).collect();
        Course { model: String::new(), update: 0, kind: "own".into(), length: 0, reports }
    }

    /// A run foretells itself, and half its clock takes twice as long at the power 1 and four times at 2.
    #[test]
    fn the_ripeness_goes_with_the_power_of_the_clock() {
        let (natural, half) = (course(1.0), course(0.5));
        assert_eq!(foretold(&natural, &natural, 5000.0, 1.0), 5000.0);
        assert_eq!(foretold(&natural, &half, 5000.0, 1.0), 10_000.0);
        assert_eq!(foretold(&natural, &half, 5000.0, 2.0), 20_000.0);
    }

    #[test]
    fn the_clock_between_two_reports() {
        let mut one = course(1.0);
        one.reports.truncate(3);
        one.reports[2][1] = 3.0;
        assert_eq!([0.0, 250.0, 375.0, 500.0, 900.0].map(|time| one.clock(time)), [1.0, 1.0, 2.0, 3.0, 3.0]);
    }
}
