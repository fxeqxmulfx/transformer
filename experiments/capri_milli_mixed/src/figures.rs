//! `figures DIR OUT.json` writes the data of the Field Notes note *Capri-Milli computes a / b + c
//! in two bases* from the ten seeds `DIR/s0` to `DIR/s9` of one `recipe --hold` cohort: of each
//! seed, from `train.log`, its held-out accuracy every 1,000 updates, the streak that stopped it
//! and the accuracies and losses of both whole halves at its end; and from the `analyze` output of
//! its last saved update, the readings the note uses, every number to 4 significant digits. A seed
//! with more than one `analyze` output adds them as snapshots of its training, and the `bases`
//! output of its last model, `bases-STEP.json`, as `rest`.

use crate::Result;
use crate::data::{Divide, inverses};
use crate::model::P;
use serde_json::{Value, json};
use std::path::Path;

/// The windows of one update and of one half.
const BATCH: f64 = 2048.0;
const HALF: f64 = 451_632.0;

/// `x` to 4 significant digits.
fn round(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return 0.0;
    }
    let scale = 10f64.powi(3 - x.abs().log10().floor() as i32);
    (x * scale).round() / scale
}

fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

/// `v` with every number in it rounded.
fn rounded(v: &Value) -> Value {
    match v {
        Value::Number(n) => json!(round(n.as_f64().unwrap_or(0.0))),
        Value::Array(a) => Value::Array(a.iter().map(rounded).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (k.clone(), rounded(v))).collect()),
        other => other.clone(),
    }
}

/// The numbers of `v`, rounded.
fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().map(|a| a.iter().map(|x| round(number(x))).collect()).unwrap_or_default()
}

fn epoch(update: f64) -> f64 {
    round(update * BATCH / HALF)
}

/// The run's log: the held-out accuracy every 1,000 updates, the streak that stopped it, and the
/// last line of both halves.
fn log(text: &str) -> Result<Value> {
    let mut curve = Vec::new();
    let (mut hold, mut end) = (Value::Null, Value::Null);
    let mut last = 0.0;
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            [update, "train", _, "seen", _, "acc", _, "held-out", _, "acc", held, ..] => {
                let update: f64 = update.parse()?;
                last = update;
                if update % 1000.0 == 0.0 {
                    curve.push(json!([epoch(update), round(held.parse()?)]));
                }
            }
            ["final", "seen", seen_loss, "acc", seen, "held-out", held_loss, "acc", held] => {
                end = json!({
                    "update": last,
                    "epoch": epoch(last),
                    "seen": {"loss": round(seen_loss.parse()?), "accuracy": round(seen.parse()?)},
                    "held": {"loss": round(held_loss.parse()?), "accuracy": round(held.parse()?)},
                });
            }
            _ if line.starts_with("held-out above") => {
                // held-out above A in every report from update U, epoch E, to update V, epoch F: stopped
                let field = |name: &str, nth: usize| -> Result<f64> {
                    let parts: Vec<&str> = line.split(name).collect();
                    let text = parts.get(nth).ok_or("short hold line")?;
                    let digits: String = text.trim_start().chars().take_while(|c| c.is_ascii_digit()).collect();
                    Ok(digits.parse()?)
                };
                hold = json!({"from": field("update ", 1)?, "to": field("update ", 2)?});
            }
            _ => {}
        }
    }
    if let Some(h) = hold.as_object_mut() {
        for key in ["from", "to"] {
            let update = number(&h[key]);
            h.insert(format!("{key}Epoch"), json!(epoch(update)));
        }
    }
    Ok(json!({"curve": curve, "hold": hold, "end": end}))
}

/// The best entry of a list of 48 shares, as `[frequency, share]`.
fn best(shares: &Value) -> Value {
    let list = numbers(shares);
    let (k, share) = list.iter().enumerate().fold((0, 0.0), |(k, m), (i, &v)| if v > m { (i + 1, v) } else { (k, m) });
    json!([k, share])
}

/// The readings of one `analyze` output.
fn readings(a: &Value) -> Value {
    let half = |h: &Value| {
        json!({
            "accuracy": round(number(&h["accuracy"])),
            "loss": round(number(&h["loss"])),
            "leastMargin": round(number(&h["leastMargin"])),
            "lift": numbers(&h["lift"]),
        })
    };
    let clock = |c: &Value| {
        json!({
            "margin": round(number(&c["margin"])),
            "share": round(number(&c["share"])),
            "shapeShare": round(number(&c["shapeShare"])),
            "weights": numbers(&c["weights"]),
        })
    };
    // The Dirichlet clock's shape without its last notch, where the candidate `q = c` of every
    // triple with `x ≠ 0` takes the vote of `c` for itself: 96 · 96 · 97 samples at each of the
    // notches 1 to 95, twice as many at the last.
    let mut dirichlet = clock(&a["dirichlet"]);
    let values: Vec<f64> = a["dirichlet"]["values"].as_array().map(|v| v.iter().map(number).collect()).unwrap_or_default();
    if values.len() == 97 {
        let notches: f64 = values[1..96].iter().map(|v| v * v).sum();
        let last = 2.0 * values[96] * values[96];
        let shape = number(&a["dirichlet"]["shapeShare"]);
        dirichlet["shapeShare"] = json!(round(if notches + last > 0.0 { shape * notches / (notches + last) } else { 0.0 }));
    }
    let w = &a["weakest"];
    // At position b, after the table and each write: how much of the state is a function of `x`,
    // and the best character and wave of that function.
    let b: Vec<Value> = a["first"]
        .as_array()
        .map(|cs| {
            cs.iter()
                .map(|c| {
                    let x = &c["spectra"]["x"];
                    json!({
                        "at": c["at"],
                        "explained": round(number(&c["explained"]["x"])),
                        "character": if x.is_null() { Value::Null } else { best(&x["multiplicative"]) },
                        "wave": if x.is_null() { Value::Null } else { best(&x["additive"]) },
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    json!({
        "update": a["step"],
        "epoch": epoch(number(&a["step"])),
        "seen": half(&a["seen"]),
        "held": half(&a["held"]),
        "quotientZero": {"seen": round(number(&a["quotientZero"]["seen"])), "held": round(number(&a["quotientZero"]["held"]))},
        "weakest": {
            "a": w["a"], "b": w["b"], "c": w["c"], "answer": w["answer"], "rival": w["rival"],
            "margin": round(number(&w["margin"])),
            "parts": numbers(&w["parts"]),
        },
        "partNames": a["partNames"],
        "partShares": numbers(&a["partShares"]),
        "profiles": {
            "quotient": round(number(&a["profiles"]["quotient"])),
            "quotientShift": round(number(&a["profiles"]["quotientShift"])),
            "shiftQuotient": round(number(&a["profiles"]["shiftQuotient"])),
            "scaled": round(number(&a["scaled"])),
        },
        "clock": clock(&a["clock"]),
        "dirichlet": dirichlet,
        "through": {
            "characters": numbers(&a["through"]["characters"]),
            "waves": numbers(&a["through"]["waves"]),
            "shifted": numbers(&a["through"]["shifted"]),
        },
        "positionB": b,
        "table": {
            "characters": numbers(&a["table"]["rows"]["multiplicative"]),
            "waves": numbers(&a["table"]["rows"]["additive"]),
        },
    })
}

/// The fewest and the most training triples of one pair `(x, c)` of quotient and shift, of the
/// 96 it has, in the split of `seed`.
fn pair_coverage(seed: u64) -> (usize, usize) {
    let inverse = inverses();
    let mut count = vec![0usize; P * P];
    for &[a, b, c, _] in &Divide::new(seed).seen {
        let x = a as usize * inverse[b as usize] as usize % P;
        count[x * P + c as usize] += 1;
    }
    (*count.iter().min().unwrap_or(&0), *count.iter().max().unwrap_or(&0))
}

/// The `analyze` outputs of a seed's directory, by update.
fn analyses(dir: &Path) -> Result<Vec<(u64, Value)>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let name = entry?.file_name().into_string().map_err(|_| "file name")?;
        if let Some(step) = name.strip_prefix("analysis-").and_then(|n| n.strip_suffix(".json")) {
            let text = std::fs::read_to_string(dir.join(&name))?;
            found.push((step.parse()?, serde_json::from_str(&text)?));
        }
    }
    found.sort_by_key(|(step, _)| *step);
    Ok(found)
}

/// `figures DIR OUT.json`; see the module documentation.
pub fn export(args: &[String]) -> Result<()> {
    let [dir, out] = args else {
        return Err("usage: figures DIR OUT.json".into());
    };
    let dir = Path::new(dir);
    let mut seeds = Vec::new();
    for s in 0..10 {
        let seed_dir = dir.join(format!("s{s}"));
        let log = log(&std::fs::read_to_string(seed_dir.join("train.log"))?)?;
        let found = analyses(&seed_dir)?;
        let (step, last) = found.last().ok_or_else(|| format!("{} has no analysis", seed_dir.display()))?;
        let (fewest, most) = pair_coverage(s);
        let mut seed = json!({"seed": s, "log": log, "final": readings(last), "pairCoverage": [fewest, most]});
        // What `bases` read of the same model, when it has.
        if let Ok(text) = std::fs::read_to_string(seed_dir.join(format!("bases-{step}.json"))) {
            seed["rest"] = rounded(&serde_json::from_str(&text)?);
        }
        if found.len() > 1 {
            seed["snapshots"] = found.iter().map(|(_, a)| readings(a)).collect();
        }
        seeds.push(seed);
    }
    let data = json!({
        "triples": 903_264,
        "half": HALF,
        "batch": BATCH,
        "certificate": round(std::f64::consts::LN_2 / HALF),
        "seeds": seeds,
    });
    std::fs::write(out, format!("{}\n", serde_json::to_string(&data)?))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_four_digits() {
        assert_eq!(round(0.0123456), 0.01235);
        assert_eq!(round(17.2849), 17.28);
        assert_eq!(round(-37.2701), -37.27);
        assert_eq!(round(0.0), 0.0);
    }

    #[test]
    fn reads_a_log() {
        let text = "   1000  train 1.0  seen 1.0 acc 0.5000  held-out 1.1 acc 0.2500     0.7 s\n\
                    held-out above 0.99 in every report from update 57500, epoch 261, to update 79750, epoch 362: stopped\n\
                    final  seen 0.0092 acc 0.9979  held-out 0.0117 acc 0.9972\n";
        let v = log(text).unwrap();
        assert_eq!(v["curve"][0][1], 0.25);
        assert_eq!(v["hold"]["from"], 57500.0);
        assert_eq!(v["hold"]["to"], 79750.0);
        assert_eq!(v["hold"]["fromEpoch"], 260.7);
        assert_eq!(v["end"]["held"]["accuracy"], 0.9972);
        assert_eq!(v["end"]["update"], 1000.0);
    }
}
