//! Check that a training question and its independently packed inference
//! prefix produce exactly the same logits and probabilities at fixed weights.
#[cfg(test)]
use crate::model;
use crate::{
    device::{Command, Device},
    lookup::{self, PADDING, POSITIONS, QUESTIONS, ROWS, SAMPLES, WINDOWS},
    model::{INPUT, LOGITS, PROBABILITIES, Variant},
};
use capri_milli_mixed::Result;
use cudarc::driver::CudaGraph;

const SCORES: usize = WINDOWS * 5;

struct Distribution {
    logits: Vec<f32>,
    probabilities: Vec<f32>,
}

impl Distribution {
    fn read(device: &Device, question: usize) -> Self {
        let start = question * SCORES;
        Self {
            logits: device.download(LOGITS + start, SCORES),
            probabilities: device.download(PROBABILITIES + start, SCORES),
        }
    }

    fn verify(&self, inference: &Self, question: usize) -> Result<()> {
        for (name, trained, predicted) in
            [("logit", &self.logits, &inference.logits), ("probability", &self.probabilities, &inference.probabilities)]
        {
            for (index, &value) in trained.iter().enumerate() {
                let other = predicted[(index + 5) % SCORES];
                if !value.is_finite() || value.to_bits() != other.to_bits() {
                    return Err(format!(
                        "KL0 failed at question {question}, window {}, letter {}, {name} {value} versus {other}",
                        index / 5,
                        index % 5
                    )
                    .into());
                }
            }
        }
        Ok(())
    }
}

/// Remove all tokens following the question and shift every prefix one
/// window to check that the answer is independent of its batch position.
fn prefixes(batch: &[f32], question: usize) -> Vec<f32> {
    let mut result = vec![0.; ROWS + 2 * SAMPLES];
    result[..ROWS].fill(PADDING as f32);
    for window in 0..WINDOWS {
        let start = window * POSITIONS;
        let position = batch[ROWS + question * WINDOWS + window] as usize;
        assert!((start..start + POSITIONS).contains(&position));
        let other = (window + 1) % WINDOWS;
        let destination = other * POSITIONS;
        let last = destination + (position - start);
        result[destination..=last].copy_from_slice(&batch[start..=position]);
        result[ROWS + other] = last as f32;
    }
    result
}

fn infer(device: &mut Device, graph: &CudaGraph, batch: &[f32], question: usize) -> Result<Distribution> {
    device.upload(INPUT, &prefixes(batch, question));
    graph.launch()?;
    Ok(Distribution::read(device, 0))
}

/// In checked mode keep AdamW outside the captured backward pass. The
/// weights cannot change until the current batch passes the exact check.
pub struct Step {
    gradients: CudaGraph,
    verification: Option<(CudaGraph, Command)>,
}

impl Step {
    #[cfg(test)]
    pub fn capture(device: &Device, variant: Variant, passes: usize, checked: bool) -> Self {
        let commands =
            if checked { model::ordered_training(variant, passes) } else { model::plan(variant, passes, true) };
        Self::from_commands(device, commands, &model::plan(variant, passes, false), checked)
    }

    pub fn from_commands(device: &Device, mut commands: Vec<Command>, inference: &[Command], checked: bool) -> Self {
        if !checked {
            return Self { gradients: device.capture(&commands), verification: None };
        }
        let optimizer = commands.pop().unwrap();
        assert!(matches!(&optimizer, Command::Kernel { name, .. } if name == "optimize"));
        let inference = device.capture(inference);
        Self { gradients: device.capture(&commands), verification: Some((inference, optimizer)) }
    }

    pub fn advance(&self, device: &mut Device, batch: &[f32], update: usize) -> Result<()> {
        let question = (update - 1) % QUESTIONS;
        let reference = match &self.verification {
            Some((graph, _)) => Some(infer(device, graph, batch, question)?),
            None => None,
        };
        device.upload(INPUT, batch);
        self.gradients.launch()?;
        if let (Some(reference), Some((_, optimizer))) = (reference, &self.verification) {
            Distribution::read(device, question)
                .verify(&reference, question)
                .map_err(|error| format!("update {update}: {error}"))?;
            device.execute(std::slice::from_ref(optimizer));
        }
        Ok(())
    }
}

/// Replay every question from one training batch through both classifier
/// variants at a frozen checkpoint, without applying a training step.
pub fn audit(device: &mut Device, inference: &CudaGraph, variant: Variant, passes: usize) -> Result<()> {
    let batch = lookup::batch(lookup::VALIDATION, 0, 10, true);
    let mut references = Vec::with_capacity(QUESTIONS);
    for question in 0..QUESTIONS {
        references.push(infer(device, inference, &batch, question)?);
    }
    for ordered in [false, true] {
        let plan = crate::workspace::Plan::audit(variant, passes, ordered);
        device.upload(INPUT, &batch);
        device.execute(&plan.commands);
        for (question, reference) in references.iter().enumerate() {
            Distribution::read(device, question).verify(reference, question)?;
        }
    }
    Ok(())
}

#[test]
fn checks_both_distributions_at_bit_precision() {
    let original = Distribution { logits: vec![0.; SCORES], probabilities: vec![0.2; SCORES] };
    let mut inference = Distribution { logits: vec![0.; SCORES], probabilities: vec![0.2; SCORES] };
    assert!(original.verify(&inference, 3).is_ok());
    inference.logits[5] = -0.;
    assert!(original.verify(&inference, 3).is_err());
    inference.logits[5] = 0.;
    inference.probabilities[0] = 0.2f32.next_up();
    assert!(original.verify(&inference, 3).is_err());
}

#[test]
fn prefixes_rotate_and_remove_later_questions() {
    let batch = lookup::batch(100, 128, 10, true);
    for question in 0..QUESTIONS {
        let result = prefixes(&batch, question);
        for window in 0..WINDOWS {
            let start = window * POSITIONS;
            let restored = ((window + WINDOWS - 1) % WINDOWS) * POSITIONS;
            let last = result[ROWS + window] as usize;
            let length = last + 1 - start;
            assert_eq!(result[start..=last], batch[restored..restored + length]);
            assert_eq!(restored + length - 1, batch[ROWS + question * WINDOWS + restored / POSITIONS] as usize);
            assert!(result[last + 1..start + POSITIONS].iter().all(|&token| token == PADDING as f32));
        }
    }
}
