//! One gradient record per update and a failing row for every state before the first solution.
use super::{P, Row, gap};
use std::fs::File;
use std::io::{BufWriter, Result, Write};
use std::path::Path;

pub(super) const GRADIENT_HEADER: &str = "epoch,loss,gradient_norm,smallest_group_norm,largest_group_norm";

pub(super) fn group_sizes(weights: &[f64], width: usize) -> (f64, f64) {
    weights
        .chunks_exact(width)
        .map(|group| group.iter().map(|weight| weight * weight).sum::<f64>().sqrt())
        .fold((f64::INFINITY, 0.0_f64), |(smallest, largest), size| (smallest.min(size), largest.max(size)))
}

pub(super) fn gradient_record(epoch: usize, loss: f64, gradient: &[f64], sizes: (f64, f64)) -> String {
    let norm = gradient.iter().map(|change| change * change).sum::<f64>().sqrt();
    format!("{epoch},{loss},{norm},{},{}", sizes.0, sizes.1)
}

pub(super) struct History {
    gradients: BufWriter<File>,
    failures: BufWriter<File>,
}

impl History {
    pub(super) fn new(directory: &Path, name: &str, seed: u32) -> Result<Self> {
        let open =
            |suffix: &str| File::create(directory.join(format!("{name}-{seed}-{suffix}.csv"))).map(BufWriter::new);
        let mut gradients = open("gradients")?;
        let mut failures = open("failures")?;
        writeln!(gradients, "{GRADIENT_HEADER}")?;
        writeln!(failures, "epoch,left,right,answer,rival,answer_score,rival_score")?;
        Ok(Self { gradients, failures })
    }

    pub(super) fn gradient(&mut self, epoch: usize, loss: f64, gradient: &[f64], sizes: (f64, f64)) -> Result<()> {
        writeln!(self.gradients, "{}", gradient_record(epoch, loss, gradient, sizes))
    }

    pub(super) fn failure(&mut self, epoch: usize, [left, right, answer]: Row, scores: &[f64]) -> Result<()> {
        let answer = answer as usize;
        let rival = (0..P)
            .filter(|&index| index != answer)
            .max_by(|&first, &second| scores[first].total_cmp(&scores[second]))
            .unwrap();
        assert!(scores[answer].is_finite() && scores[rival].is_finite() && scores[answer] <= scores[rival]);
        writeln!(self.failures, "{epoch},{left},{right},{answer},{rival},{},{}", scores[answer], scores[rival])
    }

    pub(super) fn finish(mut self) -> Result<()> {
        self.gradients.flush()?;
        self.failures.flush()
    }
}

pub(super) fn first_failure<'scores, const STRIDE: usize>(
    rows: &[Row],
    scores: &'scores [f64],
) -> Option<(Row, &'scores [f64])> {
    assert_eq!(scores.len(), STRIDE * rows.len());
    rows.iter().zip(scores.as_chunks::<STRIDE>().0).find_map(|(&row, scores)| {
        let logits = &scores[..P];
        (gap(logits, row[2] as usize) <= 0.0).then_some((row, logits))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tie_in_the_last_row_rules_out_a_strict_solution() {
        let rows = [[1, 2, 3], [2, 4, 6]];
        let mut scores = [[0.0; P + 7]; 2];
        scores[0][3] = 1.0;
        scores[0][P] = 100.0;
        scores[1][6] = 1.0;
        assert!(first_failure::<{ P + 7 }>(&rows, scores.as_flattened()).is_none());
        scores[1][7] = 1.0;
        let (row, logits) = first_failure::<{ P + 7 }>(&rows, scores.as_flattened()).unwrap();
        assert_eq!(row, rows[1]);
        assert_eq!(logits.len(), P);
    }
}
