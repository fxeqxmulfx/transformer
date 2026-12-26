//! What the reduced equations say before a run, beside what comes.

use super::network::Loss;
use super::reduced::{Switch, Symmetric, division_waits, division_waits_of, first_push, time_of};
use super::task::Task;
use super::training::{Run, train};
use super::{Options, setting, side_by_side};
use crate::Result;
use serde_json::{Value, json};

/// The time at which a value first passes `mark`, by a line between that report and the one before.
fn crossing(points: &[(f64, f64)], mark: f64) -> Option<f64> {
    let place = points.iter().position(|&(_, value)| value >= mark)?;
    let (time, value) = points[place];
    let Some(&(before, lower)) = place.checked_sub(1).map(|place| &points[place]) else { return Some(time) };
    Some(before + (time - before) * (mark - lower) / (value - lower))
}

fn series(run: &Run, from: f64, value: impl Fn(&Value) -> f64) -> Vec<(f64, f64)> {
    let point = |line: &Value| (line["update"].as_f64().unwrap(), value(line));
    run.reports.iter().map(point).filter(|&(time, _)| time >= from).collect()
}

/// The fall of the loss that ends the standstill. Where 0 is no numerator the answer is never `c`, and to know that alone takes
/// `ln (p / (p − 1))` off the loss.
const FALL: f64 = 0.25;

/// `foretell [--name value]...`: trains as `train`, and with nothing fitted foretells from the first weights the end of the standstill, and
/// from the weights of `--snapshot N` the time at which the units pass the table in each wave of the sum. `--decay-share S` sets the decay of
/// each seed to `S` times the one that its first weights do not outgrow. `--growth F` asks when the first unit is `F` times as long.
pub fn foretell(args: &[String]) -> Result<()> {
    let mut options = Options::new(args)?;
    let (first, count) = (options.take("seed", 0u64)?, options.take("seeds", 1usize)?);
    let threads = options.take("threads", 4usize)?;
    let decay_share: f64 = options.take("decay-share", 0.0)?;
    let times: f64 = options.take("growth", 1.5)?;
    let setting = setting(&mut options)?;
    options.finish()?;
    println!("{setting:?}");
    let shape = setting.shape;
    side_by_side(count, threads, |index| {
        let seed = first + index as u64;
        let waits = division_waits(&shape, &shape.initial(setting.start, seed));
        let first_of = |wave: usize| waits.iter().map(|unit| unit[wave]).fold(f64::INFINITY, f64::min);
        let least = (0..waits[0].len()).map(first_of).fold(f64::INFINITY, f64::min) / first_push(shape.prime);
        let mut setting = setting;
        if decay_share > 0.0 {
            setting.decay = decay_share / least;
        }
        let run = train(&setting, seed, seed, None);
        let start = run.reports[0]["loss"].as_f64().unwrap();
        let exit = crossing(&series(&run, 0.0, |line| start - line["loss"].as_f64().unwrap_or(f64::NAN)), FALL);
        let time = |wave: usize| time_of(first_of(wave), first_push(shape.prime), setting.decay) / setting.rate;
        let mut waves: Vec<f64> = (0..waits[0].len()).map(time).collect();
        waves.sort_by(f64::total_cmp);
        let last = run.reports.last().unwrap();
        let task = Task::new(shape.prime, setting.zero, setting.hidden, setting.share, seed);
        let single = division_waits_of(&shape, &task, &run.kept[0].1).into_iter().fold(f64::INFINITY, f64::min);
        let mut line = json!({
            "seed": seed, "exit": exit, "singleWait": single / setting.rate, "singleForetold": time_of(single, 1.0, setting.decay) / setting.rate, "decay": setting.decay, "wait": least / setting.rate, "divisionForetold": waves,
            "trained": run.summary["trained"], "held": run.summary["held"], "hidden": run.summary["hidden"],
            "table": last["table"], "clock": last["clock"],
        });
        if let Some((update, weights)) = run.kept.get(1) {
            let after = *update as f64;
            let switch = Switch::of(setting.loss, &shape, &task, weights);
            let foretold: Vec<f64> =
                switch.times(shape.prime, setting.decay).iter().map(|time| after + time / setting.rate).collect();
            let lead = |line: &Value, wave: usize| {
                line["clockWaves"][wave].as_f64().unwrap() - line["tableWaves"][wave].as_f64().unwrap()
            };
            let came: Vec<Option<f64>> =
                (0..foretold.len()).map(|wave| crossing(&series(&run, after, |line| lead(line, wave)), 0.0)).collect();
            // The unit that is the first to be `times` as long as now, foretold under the push as it stands, and as it came.
            let ranges = shape.ranges();
            let row = |group: usize, unit: usize, size: usize| &weights[ranges[group].clone()][unit * size..][..size];
            let growth = |unit: usize| {
                let rows = [row(3, unit, shape.division), row(4, unit, shape.prime), row(5, unit, shape.prime)];
                switch.single.growth(rows, setting.decay, times)
            };
            let first_growth = (0..shape.clock).map(|unit| (growth(unit), unit)).min_by(|a, b| a.0.total_cmp(&b.0));
            let at = |line: &Value, unit: usize| line["units"][unit].as_f64().unwrap();
            let start = run
                .reports
                .iter()
                .find(|line| line["update"].as_f64() == Some(after))
                .ok_or("no report at the snapshot")
                .unwrap();
            let longer = |unit: usize| crossing(&series(&run, after, |line| at(line, unit) / at(start, unit)), times);
            let first_came =
                (0..shape.clock).filter_map(|unit| Some((longer(unit)?, unit))).min_by(|a, b| a.0.total_cmp(&b.0));
            line["growthForetold"] = json!(first_growth.map(|(time, unit)| (after + time / setting.rate, unit)));
            line["growthCame"] = json!(first_came);
            let whole = |line: &Value| line["clock"].as_f64().unwrap() - line["table"].as_f64().unwrap();
            line["length"] = json!(switch.length);
            line["rest"] = json!(switch.rest);
            line["wavesForetold"] = json!(foretold);
            line["wavesCame"] = json!(came);
            let tenth = |line: &Value| line["clock"].as_f64().unwrap() - 0.1 * line["table"].as_f64().unwrap();
            let first = switch.units.iter().copied().fold(f64::INFINITY, f64::min);
            line["unitForetold"] = json!(after + time_of(first, 1.0, setting.decay) / setting.rate);
            line["share"] = json!(first * setting.decay);
            line["unitCame"] = json!(crossing(&series(&run, after, tenth), 0.0));
            line["passed"] = json!(crossing(&series(&run, after, whole), 0.0));
        }
        println!("{line}");
    });
    Ok(())
}
/// `symmetric [--name value]...`: the model of three numbers at rest with its table alone, for each of `--decays` and `--hidden-shares`: the
/// table's lead, the missing part, and the least size of a unit that grows there, `threshold`, as `2 |x|`. Then for units of `--unit` at that
/// rest the time until they pass the table, times the decay, and the share `threshold / unit`.
pub fn symmetric(args: &[String]) -> Result<()> {
    let mut options = Options::new(args)?;
    let prime: f64 = options.take("prime", 11.0)?;
    let copies = options.take("copies", 3.0)?;
    let unit: f64 = options.take("unit", 0.2)?;
    let list = |text: String| text.split(',').map(str::parse).collect::<std::result::Result<Vec<f64>, _>>();
    let decays = list(options.take("decays", "1e-4,3e-4,1e-3".to_string())?)?;
    let shares = list(options.take("hidden-shares", "0,0.05,0.2,0.5".to_string())?)?;
    options.finish()?;
    for &decay in &decays {
        for &hidden in &shares {
            let model = Symmetric { prime, copies, hidden, decay, loss: Loss::Cross };
            let step = 0.05 / (decay * prime);
            let rest = *model.run([1.0, 1.0, 0.0], step, (30.0 / (decay * step)) as usize).last().unwrap();
            let lead = model.leads(rest)[0];
            // `unit' = grown · unit² − decay · unit`, as the third number moves.
            let grown = model.velocity([rest[0], rest[1], 1.0])[2] + decay;
            let missing = model.rest(lead);
            let grown = grown * missing / model.rest(model.leads([rest[0], rest[1], 1.0]).iter().sum());
            let threshold = decay / grown;
            let states = model.run([rest[0], rest[1], unit], step, (30.0 / (decay * step)) as usize);
            let passed = states.iter().position(|&state| model.leads(state)[1] >= model.leads(state)[0]);
            let tenth = states.iter().position(|&state| model.leads(state)[1] >= 0.1 * model.leads(state)[0]);
            println!(
                "{}",
                json!({
                    "decay": decay, "hidden": hidden, "state": rest, "lead": lead, "missing": missing, "threshold": threshold,
                    "share": threshold / unit, "closed": -(1.0 - threshold / unit).ln(),
                    "tenthTimesDecay": tenth.map(|place| place as f64 * step * decay),
                    "passedTimesDecay": passed.map(|place| place as f64 * step * decay),
                })
            );
        }
    }
    Ok(())
}
