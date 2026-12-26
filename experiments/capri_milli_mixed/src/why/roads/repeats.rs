//! `why roads repeats FILE.jsonl...`: the roads of the repeats of the track `foretelling`, which end at the first report with
//! [`EARLY`](super::reports::EARLY) of the held-out triples right and so come short of the exit of [`super::reports`]. There the loss of the hidden
//! pairs names the road too, by the cut [`EARLY_CUT`](super::reports::EARLY_CUT); see it for how well.

use super::reports::{self, EARLY_CUT, Report};
use crate::Result;
use serde_json::Value;

/// The reports of one repeat: `[update, [seen, held-out, hidden losses], [the same shares]]`. Its log has no loss of the batches,
/// so that on the seen sample stands for it.
fn reports_of(repeat: &Value) -> Option<Vec<Report>> {
    let number = |value: &Value, at: usize| value.get(at)?.as_f64();
    repeat["reports"]
        .as_array()?
        .iter()
        .map(|report| {
            let (losses, right) = (report.get(1)?, report.get(2)?);
            Some(Report {
                update: report.get(0)?.as_u64()? as usize,
                train_loss: number(losses, 0)?,
                others_loss: number(losses, 1)?,
                others: number(right, 1)?,
                hidden_loss: number(losses, 2)?,
                hidden: number(right, 2)?,
            })
        })
        .collect()
}

pub fn run(files: &[String]) -> Result<()> {
    if files.is_empty() {
        return Err("usage: why roads repeats FILE.jsonl...".into());
    }
    println!("| file | run | from | order | memory | at 4% | hidden loss there | road |");
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |");
    let mut counts = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(file).map_err(|error| format!("{file}: {error}"))?;
        let name =
            std::path::Path::new(file).file_stem().map_or_else(String::new, |name| name.to_string_lossy().into());
        let (mut rule, mut rote, mut still) = (0, 0, 0);
        for line in text.lines() {
            let repeat: Value = serde_json::from_str(line)?;
            let found = reports_of(&repeat).ok_or(format!("{file}: a line without reports"))?;
            let early = reports::early(&found);
            let (at, loss, road) = match early {
                None => ("-".to_string(), "-".to_string(), "none yet"),
                Some(report) => {
                    let by_rule = report.hidden_loss < EARLY_CUT;
                    (
                        report.update.to_string(),
                        format!("{:.2}", report.hidden_loss),
                        if by_rule { "rule" } else { "rote" },
                    )
                }
            };
            match road {
                "rule" => rule += 1,
                "rote" => rote += 1,
                _ => still += 1,
            }
            let memory = reports::memory(&found).map_or("-".to_string(), |memory| format!("{:.2}", memory.1));
            println!(
                "| {name} | {} | {} | {} | {memory} | {at} | {loss} | {road} |",
                repeat["run"].as_str().unwrap_or("?"),
                repeat["from"],
                repeat["order"]
            );
        }
        counts.push(format!("{name}: {rule} by a rule, {rote} by rote, {still} with neither yet"));
    }
    counts.iter().for_each(|count| println!("{count}"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeat_is_read_as_a_log_is() {
        let repeat: Value = serde_json::from_str(
            r#"{"run":"s1","from":0,"order":2,"reports":[[250,[4.4,4.8,7.0],[0.05,0.02,0.01]],[500,[4.3,4.7,5.1],[0.06,0.05,0.02]]]}"#,
        )
        .unwrap();
        let found = reports_of(&repeat).unwrap();
        assert_eq!((found.len(), found[0].train_loss, found[0].others, found[1].hidden), (2, 4.4, 0.02, 0.02));
        let early = reports::early(&found).unwrap();
        assert!(early.update == 500 && early.hidden_loss < EARLY_CUT);
    }
}
