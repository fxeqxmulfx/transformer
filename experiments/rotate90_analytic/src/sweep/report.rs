use super::{OPTIMIZER, Placement, atomic_write};
use crate::{Result, data::HALF};
use std::{fmt::Write, fs, path::Path};

pub(super) const STATS_HEADER: &str =
    "stop_step,stop_correct,best_step,best_correct,first99,first100";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub step: u32,
    pub correct: usize,
    pub best_step: u32,
    pub best_correct: usize,
    pub first99: Option<u32>,
    pub first100: Option<u32>,
}

impl Stats {
    pub fn observe(&mut self, step: u32, correct: usize) -> bool {
        self.step = step;
        self.correct = correct;
        let improved = step == 0 || correct > self.best_correct;
        if improved {
            self.best_step = step;
            self.best_correct = correct;
        }
        if 100 * correct >= 99 * HALF {
            self.first99.get_or_insert(step);
        }
        if correct == HALF {
            self.first100.get_or_insert(step);
        }
        improved
    }

    pub(super) fn record(self) -> String {
        format!(
            "{},{},{},{},{},{}",
            self.step,
            self.correct,
            self.best_step,
            self.best_correct,
            self.first99.map(|x| x.to_string()).unwrap_or_default(),
            self.first100.map(|x| x.to_string()).unwrap_or_default()
        )
    }
}

pub(super) fn read_result(path: &Path, cap: u32) -> Result<Stats> {
    let curve = fs::read_to_string(path.join("curve.csv"))?;
    let mut stats = Stats::default();
    let mut lines = curve.lines();
    if lines.next() != Some("step,heldout_correct,heldout_total,heldout_loss,elapsed_seconds") {
        return Err(format!("invalid curve header in {}", path.display()).into());
    }
    let mut length = 0;
    for (index, line) in lines.enumerate() {
        let mut fields = line.split(',');
        let step: u32 = fields.next().ok_or("missing step")?.parse()?;
        let correct: usize = fields.next().ok_or("missing correct count")?.parse()?;
        let total: usize = fields.next().ok_or("missing total")?.parse()?;
        let loss: f64 = fields.next().ok_or("missing loss")?.parse()?;
        let seconds: f64 = fields.next().ok_or("missing elapsed time")?.parse()?;
        if step as usize != index
            || correct > HALF
            || total != HALF
            || !loss.is_finite()
            || !seconds.is_finite()
            || seconds < 0.0
            || fields.next().is_some()
            || stats.first100.is_some()
            || step > cap
        {
            return Err(format!("invalid curve in {}", path.display()).into());
        }
        stats.observe(step, correct);
        length += 1;
    }
    if length == 0
        || (stats.step != cap && stats.first100.is_none())
        || fs::metadata(path.join("best.f32"))?.len() != 4 * 4128
        || fs::read_to_string(path.join("result.csv"))?
            != format!("{STATS_HEADER}\n{}\n", stats.record())
    {
        return Err(format!("incomplete result in {}", path.display()).into());
    }
    Ok(stats)
}

pub(super) fn summary(directory: &Path, completed: &[(Placement, Stats)]) -> Result<()> {
    let mut text = format!(
        "mask,numerator,denominator,ffn_input,skip,pre_relu,branch,hidden,class,logits,{STATS_HEADER}\n"
    );
    for &(mask, stats) in completed {
        write!(text, "{}", mask.0)?;
        for bit in 0..9 {
            write!(text, ",{}", u8::from(mask.has(1 << bit)))?;
        }
        writeln!(text, ",{}", stats.record())?;
    }
    atomic_write(&directory.join("summary.csv"), text.as_bytes())
}

pub(super) fn progress(
    directory: &Path,
    seed: u32,
    cap: u32,
    completed: &[(Placement, Stats)],
    running: Option<&[(Placement, Stats)]>,
) -> Result<()> {
    let perfect = completed
        .iter()
        .filter(|(_, s)| s.first100.is_some())
        .count();
    let near = completed
        .iter()
        .filter(|(_, s)| s.first99.is_some())
        .count();
    let mut text = format!(
        "# Rotate90 RMSNorm sweep\n\nSeed {seed}, limit {cap} updates, {HALF} held-out equations.\nAdamW lr={}, wd(E)={}, wd(A)={}.\n\nCompleted {}/512. Reached 99% in {near} completed runs and 100% in {perfect}.\n",
        OPTIMIZER.learning_rate,
        OPTIMIZER.embedding_decay,
        OPTIMIZER.weight_decay,
        completed.len()
    );
    if let Some(running) = running.filter(|running| !running.is_empty()) {
        let first = running.iter().map(|(mask, _)| mask.0).min().unwrap();
        let last = running.iter().map(|(mask, _)| mask.0).max().unwrap();
        let step = running[0].1.step;
        let &(mask, s) = running
            .iter()
            .max_by_key(|(mask, s)| (s.best_correct, std::cmp::Reverse((s.best_step, mask.0))))
            .unwrap();
        writeln!(
            text,
            "\nTraining {} masks together ({first} to {last}), now at update {step}. Highest peak of these: mask {} ({}) with {}/{HALF} at update {}.",
            running.len(),
            mask.0,
            mask.names(),
            s.best_correct,
            s.best_step
        )?;
    }
    let mut ranked = completed.to_vec();
    ranked.sort_unstable_by_key(|(m, s)| (std::cmp::Reverse(s.best_correct), s.best_step, m.0));
    if !ranked.is_empty() {
        text.push_str("\n| Mask | Normalized sites | Peak correct | Update at peak | First ≥99% | First 100% |\n| ---: | --- | ---: | ---: | ---: | ---: |\n");
        for (mask, s) in ranked.iter().take(10) {
            let show = |n: Option<u32>| n.map(|x| x.to_string()).unwrap_or_else(|| "—".to_owned());
            writeln!(
                text,
                "| {} | {} | {} | {} | {} | {} |",
                mask.0,
                mask.names(),
                s.best_correct,
                s.best_step,
                show(s.first99),
                show(s.first100)
            )?;
        }
    }
    text.push_str("\n[All completed cases](summary.csv)\n");
    atomic_write(&directory.join("report.md"), text.as_bytes())
}
