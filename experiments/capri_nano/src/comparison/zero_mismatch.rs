//! Compare training and inference at the same weights, with inference
//! seeing only the operands and each row moved to another batch position.
use super::*;

pub(super) struct Verification {
    inference: VersionTwo,
    scratch: Scratch,
    shifted: Vec<Row>,
    pub(super) checked_rows: usize,
}

impl Verification {
    pub(super) fn new(run: &Run) -> Self {
        Self {
            inference: VersionTwo::new(&run.model, run.w.len()),
            scratch: run.model.scratch(),
            shifted: Vec::with_capacity(BATCH),
            checked_rows: 0,
        }
    }

    pub(super) fn prepare(&mut self, weights: &[f64], width: usize) {
        self.inference.prepare(weights, width);
    }

    pub(super) fn verify(&mut self, model: &Model, rows: &[Row], training: &Scratch) -> Result<(), String> {
        assert!(rows.len() > 1 && rows.len().is_multiple_of(4));
        self.shifted.clear();
        // An invalid label makes accidental use of the answer as an index fail.
        self.shifted.extend(rows.iter().map(|&[left, right, _]| [left, right, u32::MAX]));
        self.shifted.rotate_right(1);
        self.inference.forward(model, &self.shifted, &mut self.scratch);
        for (position, &[left, right, answer]) in rows.iter().enumerate() {
            let shifted = (position + 1) % rows.len();
            let logits = &self.scratch.z[shifted * Q..][..Q];
            let mut probabilities = [0.0; Q];
            Model::probabilities(logits, &mut probabilities);
            for class in 0..P {
                let index = position * Q + class;
                // All entries except the answer still contain the exact softmax
                // probabilities. Adding 1 back to the answer can lose precision.
                let probability =
                    if class == answer as usize { training.answer_probabilities[position] } else { training.r[index] };
                for (name, actual, expected) in
                    [("logit", training.z[index], logits[class]), ("probability", probability, probabilities[class])]
                {
                    if !actual.is_finite() || actual.to_bits() != expected.to_bits() {
                        return Err(format!(
                            "KL0 mismatch for ({left}, {right}) in row {position}, class {class}, {name} {actual} versus {expected}"
                        ));
                    }
                }
            }
        }
        self.checked_rows += rows.len();
        Ok(())
    }
}

/// Use the actual training gradient path without an optimizer step. The final
/// incomplete tile repeats a real row, which is excluded from the table count.
pub fn audit(arguments: &[String]) -> Outcome {
    let settings = configuration(arguments)?;
    let (task, classifier) = task_and_classifier(arguments, "addition")?;
    let mut run = Run::for_task(&settings, task, classifier);
    let mut paths = arguments.iter().skip(1).filter_map(|value| {
        value.strip_prefix("checkpoint=").or_else(|| (!value.contains('=')).then_some(value.as_str()))
    });
    if let Some(path) = paths.next() {
        if paths.next().is_some() {
            return Err("provide a single Nano v2 checkpoint".into());
        }
        let bytes = fs::read(path)?;
        if bytes.len() != run.w.len() * 8 {
            return Err(format!("expected {} binary64 weights in {path}", run.w.len()).into());
        }
        for (weight, &bytes) in run.w.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *weight = f64::from_le_bytes(bytes);
            if !weight.is_finite() {
                return Err(format!("nonfinite parameter in {path}").into());
            }
        }
    }
    let pairs = verify_table(&run)?;
    println!("KL0 passed on {pairs} pairs, {P} logits and {P} probabilities per pair");
    Ok(())
}

pub(super) fn verify_table(run: &Run) -> Outcome<usize> {
    let mut verification = Verification::new(run);
    verification.prepare(&run.w, run.model.d);
    let mut training = VersionTwo::new(&run.model, run.w.len());
    let mut scratch = run.model.scratch();
    let mut gradient = vec![0.0; run.w.len()];
    let mut rows = [run.train.as_slice(), run.heldout.as_slice()].concat();
    let pairs = rows.len();
    rows.resize(pairs.next_multiple_of(4), rows[0]);
    for batch in rows.chunks(BATCH) {
        gradient.fill(0.0);
        training.gradient(&run.model, &run.w, batch, &mut scratch, &mut gradient);
        verification.verify(&run.model, batch, &scratch)?;
    }
    assert_eq!(verification.checked_rows, rows.len());
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_changed_bit_in_any_distribution_component_fails() {
        let run = Run::for_task(&Cfg::fast(4, 421), Task::Addition, Architecture::Tied);
        let mut verification = Verification::new(&run);
        verification.prepare(&run.w, run.model.d);
        let mut version = VersionTwo::new(&run.model, run.w.len());
        let mut scratch = run.model.scratch();
        let mut gradient = vec![0.0; run.w.len()];
        let rows = &run.train[..4];
        version.gradient(&run.model, &run.w, rows, &mut scratch, &mut gradient);
        verification.verify(&run.model, rows, &scratch).unwrap();
        assert!(verification.shifted.iter().all(|row| row[2] == u32::MAX));
        let answer = rows[3][2] as usize;
        let rival = (answer + 1) % P;
        let toggle = |value: f64| f64::from_bits(value.to_bits() ^ 1);
        scratch.answer_probabilities[3] = toggle(scratch.answer_probabilities[3]);
        assert!(verification.verify(&run.model, rows, &scratch).unwrap_err().contains("probability"));
        scratch.answer_probabilities[3] = toggle(scratch.answer_probabilities[3]);
        scratch.r[3 * Q + rival] = toggle(scratch.r[3 * Q + rival]);
        assert!(verification.verify(&run.model, rows, &scratch).unwrap_err().contains("probability"));
        scratch.r[3 * Q + rival] = toggle(scratch.r[3 * Q + rival]);
        scratch.z[3 * Q + answer] = toggle(scratch.z[3 * Q + answer]);
        assert!(verification.verify(&run.model, rows, &scratch).unwrap_err().contains("logit"));
        scratch.z[3 * Q + answer] = f64::NAN;
        assert!(verification.verify(&run.model, rows, &scratch).is_err());
    }

    #[test]
    fn a_failed_check_on_the_short_final_chunk_prevents_the_update() {
        let mut run = Run::for_task(&Cfg::fast(4, 421), Task::Addition, Architecture::Tied);
        let original = run.w.clone();
        let mut partial = vec![0.0; run.w.len()];
        let result = run.step_full_batch(&mut partial, |_, _, rows, _, output| {
            output.fill(1.0);
            if rows.len() == 96 { Err("rejected".into()) } else { Ok(1.0) }
        });
        assert_eq!(result, Err("rejected".into()));
        assert_eq!(run.t, 0);
        assert_eq!(run.w, original);
        assert!(run.m.iter().chain(&run.v).all(|value| *value == 0.0));
    }
}
