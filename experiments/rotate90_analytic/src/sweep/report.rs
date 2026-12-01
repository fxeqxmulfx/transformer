use super::{Placement, atomic_write, wave::Output};
use crate::{AdamW, Result, data::HALF, stacks::Width};
use std::{fmt::Write, fs, num::NonZeroU16, path::Path};

pub(super) const STATS_HEADER: &str =
    "stop_step,stop_correct,best_step,best_correct,first99,first100";
pub(super) const CURVE_HEADER: &str =
    "step,heldout_correct,heldout_total,heldout_loss,elapsed_seconds";

pub(super) fn adamw_description(optimizer: AdamW) -> String {
    format!(
        "AdamW lr={}, wd(E)={}, wd(A)={}.",
        optimizer.learning_rate, optimizer.embedding_decay, optimizer.weight_decay
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub step: u32,
    pub correct: usize,
    pub best_step: u32,
    pub best_correct: usize,
    pub first99: Option<u32>,
    pub first100: Option<u32>,
    pub nonfinite_at: Option<u32>,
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
    read_curve(path, cap, Some(4 * 4128), None, true, 1)
}

pub(super) fn read_stack_result(
    path: &Path,
    cap: u32,
    parameters: Option<usize>,
    stop_at_perfect: bool,
    score_every: u32,
) -> Result<Stats> {
    let failure = path.join("nonfinite.txt");
    let nonfinite_at = if failure.try_exists()? {
        Some(fs::read_to_string(failure)?.trim_end().parse()?)
    } else {
        None
    };
    let weight_bytes = parameters.map(|n| (n * size_of::<f32>()) as u64);
    read_curve(
        path,
        cap,
        weight_bytes,
        nonfinite_at,
        stop_at_perfect,
        score_every,
    )
}

fn read_curve(
    path: &Path,
    cap: u32,
    weight_bytes: Option<u64>,
    nonfinite_at: Option<u32>,
    stop_at_perfect: bool,
    score_every: u32,
) -> Result<Stats> {
    let curve = fs::read_to_string(path.join("curve.csv"))?;
    let mut stats = Stats {
        nonfinite_at,
        ..Stats::default()
    };
    let mut lines = curve.lines();
    if lines.next() != Some(CURVE_HEADER) {
        return Err(format!("invalid curve header in {}", path.display()).into());
    }
    let mut next_step = Some(0);
    for line in lines {
        let mut fields = line.split(',');
        let step: u32 = fields.next().ok_or("missing step")?.parse()?;
        let correct: usize = fields.next().ok_or("missing correct count")?.parse()?;
        let total: usize = fields.next().ok_or("missing total")?.parse()?;
        let loss: f64 = fields.next().ok_or("missing loss")?.parse()?;
        let seconds: f64 = fields.next().ok_or("missing elapsed time")?.parse()?;
        if next_step != Some(step)
            || correct > HALF
            || total != HALF
            || !loss.is_finite()
            || !seconds.is_finite()
            || seconds < 0.0
            || fields.next().is_some()
            || (stop_at_perfect && stats.first100.is_some())
            || step > cap
        {
            return Err(format!("invalid curve in {}", path.display()).into());
        }
        stats.observe(step, correct);
        next_step = (step < cap).then(|| step.saturating_add(score_every).min(cap));
    }
    let perfect_stop = stop_at_perfect && stats.first100.is_some();
    let scored = next_step != Some(0);
    let valid_stop = match nonfinite_at {
        Some(step) => next_step == Some(step) && !perfect_stop,
        None => scored && (stats.step == cap || perfect_stop),
    };
    let weights = path.join("best.f32");
    let valid_weights = if let Some(expected) = weight_bytes.filter(|_| scored) {
        fs::metadata(&weights)?.len() == expected
    } else {
        !weights.try_exists()?
    };
    if !valid_stop
        || !valid_weights
        || fs::read_to_string(path.join("result.csv"))?
            != format!("{STATS_HEADER}\n{}\n", stats.record())
    {
        return Err(format!("incomplete result in {}", path.display()).into());
    }
    Ok(stats)
}

/// The columns of a projected sweep beyond the nine-bit sites, up to the last bit that a mask has.
pub(super) fn projected_columns(masks: &[u16]) -> &'static [(&'static str, u16)] {
    const COLUMNS: &[(&str, u16)] = &[
        ("down_output", Placement::DOWN_OUTPUT),
        ("post_add", Placement::POST_ADD),
        ("operand_sum", Placement::OPERAND_SUM),
        ("silu", Placement::SILU),
        ("after_gain", Placement::AFTER_GAIN),
        ("no_gain", Placement::NO_GAIN),
        ("swiglu", Placement::SWIGLU),
    ];
    // The three sites from `POST_ADD` came together.
    let count = match masks.iter().fold(0, |all, mask| all | mask) {
        all if all >= Placement::SWIGLU => 7,
        all if all >= Placement::NO_GAIN => 6,
        all if all >= Placement::AFTER_GAIN => 5,
        all if all >= Placement::POST_ADD => 4,
        _ => 1,
    };
    &COLUMNS[..count]
}

pub(super) fn summary(
    directory: &Path,
    completed: &[(Placement, Stats)],
    depth: Option<NonZeroU16>,
    projected_columns: &[(&str, u16)],
) -> Result<()> {
    let mut text = format!(
        "mask,numerator,denominator,ffn_input,skip,pre_relu,branch,hidden,class,logits,{STATS_HEADER}"
    );
    if depth.is_some() {
        text.push_str(",nonfinite_at");
    }
    for &(column, _) in projected_columns {
        write!(text, ",{column}")?;
    }
    text.push('\n');
    for &(mask, stats) in completed {
        write!(text, "{}", mask.0)?;
        for bit in 0..9 {
            write!(text, ",{}", u8::from(mask.has(1 << bit)))?;
        }
        write!(text, ",{}", stats.record())?;
        if depth.is_some() {
            text.push(',');
            if let Some(step) = stats.nonfinite_at {
                write!(text, "{step}")?;
            }
        }
        for &(_, bit) in projected_columns {
            write!(text, ",{}", u8::from(mask.has(bit)))?;
        }
        text.push('\n');
    }
    atomic_write(&directory.join("summary.csv"), text.as_bytes())
}

pub(super) fn progress(output: &Output<'_>, running: Option<&[(Placement, Stats)]>) -> Result<()> {
    let Output {
        directory,
        seed,
        cap,
        score_every,
        depth,
        width,
        projected_width,
        projected_columns: _,
        save_checkpoints: _,
        total,
        optimizer,
        completed,
    } = output;
    let perfect = completed
        .iter()
        .filter(|(_, s)| s.first100.is_some())
        .count();
    let near = completed
        .iter()
        .filter(|(_, s)| s.first99.is_some())
        .count();
    let mut text = format!(
        "# Rotate90 RMSNorm sweep\n\nSeed {seed}, limit {cap} updates, {HALF} held-out equations.\n{optimizer}\n\nCompleted {}/{total}. Reached 99% in {near} completed runs and 100% in {perfect}.\n",
        completed.len()
    );
    if *score_every != 1 {
        writeln!(
            text,
            "\nHeld-out scoring every {score_every} updates and at the cap."
        )?;
    }
    if let Some(depth) = depth {
        if let Some(hidden) = projected_width {
            writeln!(
                text,
                "\nWidth {}, FFN width {hidden}, {} parameters.",
                width.get(),
                output.stack_parameters(*depth)
            )?;
        } else if *width != Width::FULL {
            writeln!(
                text,
                "\nWidth {}, {} parameters.",
                width.get(),
                width.parameters(usize::from(depth.get()))
            )?;
        }
        let nonfinite = completed
            .iter()
            .filter(|(_, s)| s.nonfinite_at.is_some())
            .count();
        writeln!(
            text,
            "\nDepth {depth}, one shared mask. Stopped at nonfinite loss in {nonfinite} cases."
        )?;
    }
    if let Some(running) = running.filter(|running| !running.is_empty()) {
        let first = running.iter().map(|(mask, _)| mask.0).min().unwrap();
        let last = running.iter().map(|(mask, _)| mask.0).max().unwrap();
        let step = running[0].1.step;
        let &(mask, s) = running
            .iter()
            .max_by_key(|(mask, s)| (s.best_correct, std::cmp::Reverse((s.best_step, mask.0))))
            .unwrap();
        if depth.is_some() {
            // The slots are at updates of their own.
            let masks = match running.len() {
                1 => format!("mask {first}"),
                count => format!("{count} masks ({first} to {last})"),
            };
            let lowest = running.iter().map(|(_, s)| s.step).min().unwrap();
            let highest = running.iter().map(|(_, s)| s.step).max().unwrap();
            let at = if lowest == highest {
                format!("update {lowest}")
            } else {
                format!("updates {lowest} to {highest}")
            };
            writeln!(
                text,
                "\nTraining {masks}, at {at}. Highest peak of these: mask {} ({}) with {}/{HALF} at update {}.",
                mask.0,
                mask.names(),
                s.best_correct,
                s.best_step
            )?;
        } else {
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
    }
    let mut ranked: Vec<_> = completed
        .iter()
        .copied()
        .filter(|(_, s)| s.nonfinite_at != Some(0))
        .collect();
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
