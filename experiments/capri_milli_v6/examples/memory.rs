//! Calibrate one signed coefficient on frozen v6. The first pass supplies the
//! four normalized core writes. The second reuses the same input and weights.
#[path = "../src/reference.rs"]
mod reference;

use capri_milli_mixed::data::{Divide, Row};
use capri_milli_mixed::division::{self, Residual};
use capri_milli_mixed::model::{self, ROW_EPS, Shape};
use std::path::Path;

fn square_mean(row: &[f64]) -> f64 {
    row.iter().map(|value| value * value).sum::<f64>() / row.len() as f64
}

#[derive(Clone, Copy, Debug)]
enum Message {
    Mean,
    Twice,
    Normalized,
}

#[derive(Clone, Copy, Debug)]
enum Output {
    Direct,
    Preserve,
    Unit,
}

#[derive(Clone, Copy, Debug)]
struct Gate {
    message: Message,
    output: Output,
    coefficient: f64,
}

impl Gate {
    fn merge(self, input: &mut [f64], message: &[f64]) {
        let original = square_mean(input) + ROW_EPS;
        let scale = match self.message {
            Message::Mean => 1.0,
            Message::Twice => 2.0,
            Message::Normalized => (square_mean(message) + ROW_EPS).sqrt().recip(),
        };
        for (value, signal) in input.iter_mut().zip(message) {
            *value += self.coefficient * scale * signal;
        }
        let updated = square_mean(input) + ROW_EPS;
        let factor = match self.output {
            Output::Direct => 1.0,
            Output::Preserve => (original / updated).sqrt(),
            Output::Unit => updated.sqrt().recip(),
        };
        for value in input {
            *value *= factor;
        }
    }
}

struct Checkpoint {
    shape: Shape,
    weights: Vec<f64>,
    table: Vec<Vec<f64>>,
}

impl Checkpoint {
    fn load(directory: &Path, update: usize) -> capri_milli_mixed::Result<Self> {
        let shape = division::shape(128, 4, 128, 4)?;
        let bytes = std::fs::read(directory.join(format!("weights-{update}.f32")))?;
        assert_eq!(bytes.len(), 4 * Residual::DepthAttention.parameters(shape));
        let weights: Vec<f64> = bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word).into()).collect();
        let table = model::rows(&weights, shape);
        Ok(Self { shape, weights, table })
    }

    fn prepare(&self, row: &Row) -> Example {
        let window = [row[0], row[1], row[2]];
        let (inputs, sources) = reference::trace(self.shape, &self.weights, &window, |_, _, _| {});
        let original = model::scores(&self.table, &inputs[8][2]);
        let mut memory = Vec::new();
        let mut scales = [0.0; 5];
        for (position, history) in sources.iter().enumerate() {
            // The embedding is source zero. All four message queries start at zero.
            let mean: Vec<_> = (0..self.shape.width)
                .map(|channel| history[3..7].iter().map(|write| write[channel]).sum::<f64>() / 4.0)
                .collect();
            scales[0] += square_mean(&mean);
            for branch in 0..4 {
                scales[branch + 1] += square_mean(&inputs[branch + 2][position]);
            }
            memory.push(mean);
        }
        Example { window, target: row[3] as usize, memory, original, scales }
    }

    fn replay(&self, example: &Example, gate: Gate) -> Vec<f64> {
        let (inputs, _) = reference::trace(self.shape, &self.weights, &example.window, |writes, position, input| {
            if (2..=5).contains(&writes) {
                gate.merge(input, &example.memory[position]);
            }
        });
        model::scores(&self.table, &inputs[8][2])
    }
}

struct Example {
    window: [u32; 3],
    target: usize,
    memory: Vec<Vec<f64>>,
    original: Vec<f64>,
    scales: [f64; 5],
}

fn parallel_map<Input: Sync, Output: Send>(
    inputs: &[Input],
    transform: impl Fn(&Input) -> Output + Sync,
) -> Vec<Output> {
    let workers = std::thread::available_parallelism().map_or(1, usize::from).min(16);
    std::thread::scope(|scope| {
        let jobs: Vec<_> = inputs
            .chunks(inputs.len().div_ceil(workers))
            .map(|chunk| scope.spawn(|| chunk.iter().map(&transform).collect::<Vec<_>>()))
            .collect();
        jobs.into_iter().flat_map(|job| job.join().unwrap()).collect()
    })
}

fn prediction(scores: &[f64]) -> usize {
    (0..scores.len()).max_by(|&first, &second| scores[first].total_cmp(&scores[second])).unwrap()
}

struct Measurement {
    loss: f64,
    correct: usize,
    changed: usize,
}

impl std::fmt::Display for Measurement {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "loss {:.9} correct {} changed {}", self.loss, self.correct, self.changed)
    }
}

fn measure(checkpoint: &Checkpoint, examples: &[Example], gate: Option<Gate>) -> Measurement {
    let results = parallel_map(examples, |example| {
        let replayed = gate.map(|setting| checkpoint.replay(example, setting));
        let scores = replayed.as_ref().unwrap_or(&example.original);
        let answer = prediction(scores);
        let peak = scores[answer];
        let loss = peak - scores[example.target] + scores.iter().map(|score| (score - peak).exp()).sum::<f64>().ln();
        assert!(loss.is_finite());
        (loss, answer == example.target, answer != prediction(&example.original))
    });
    Measurement {
        loss: results.iter().map(|result| result.0).sum::<f64>() / results.len() as f64,
        correct: results.iter().filter(|result| result.1).count(),
        changed: results.iter().filter(|result| result.2).count(),
    }
}

fn main() -> capri_milli_mixed::Result<()> {
    let root = std::env::args().nth(1).expect("supply the directory containing seed-100 through seed-102");
    for seed in 100..=102 {
        let directory = Path::new(&root).join(format!("seed-{seed}"));
        let split = Divide::hiding(seed, 500);
        for update in [0, 160_000] {
            let checkpoint = Checkpoint::load(&directory, update)?;
            let calibration = parallel_map(&split.seen[..1024], |row| checkpoint.prepare(row));
            let scales: [f64; 5] = std::array::from_fn(|index| {
                (calibration.iter().map(|example| example.scales[index]).sum::<f64>() / (3 * calibration.len()) as f64)
                    .sqrt()
            });
            println!(
                "Seed {seed} update {update} RMS of message, first attention, first feed-forward, second attention, second feed-forward {scales:.5?}"
            );
            let sample = &calibration[0];
            assert_eq!(reference::logits(checkpoint.shape, &checkpoint.weights, &[sample.window]), sample.original);
            let mut chosen = Vec::new();
            let original = measure(&checkpoint, &calibration, None);
            for message in [Message::Mean, Message::Twice, Message::Normalized] {
                for output in [Output::Direct, Output::Preserve] {
                    let mut best = Gate { message, output, coefficient: 0.0 };
                    for example in &calibration[..8] {
                        assert_eq!(checkpoint.replay(example, best), example.original);
                    }
                    if update == 0 {
                        continue;
                    }
                    let mut best_loss = original.loss;
                    for numerator in [-8, -4, -2, -1, 1, 2, 4, 8] {
                        let candidate = Gate { coefficient: f64::from(numerator) / 64.0, ..best };
                        let loss = measure(&checkpoint, &calibration, Some(candidate)).loss;
                        println!("Calibration {candidate:?} loss {loss:.9}");
                        if loss < best_loss {
                            best_loss = loss;
                            best = candidate;
                        }
                    }
                    chosen.push(best);
                }
            }
            if update == 0 {
                continue;
            }
            let hidden = parallel_map(&split.hidden, |row| checkpoint.prepare(row));
            let baseline = measure(&checkpoint, &hidden, None);
            println!("Seed {seed} hidden {} v6 {baseline} calibration {original}", hidden.len());
            chosen.push(Gate { message: Message::Mean, output: Output::Unit, coefficient: 0.0 });
            for gate in chosen {
                let result = if gate.coefficient == 0.0 && !matches!(gate.output, Output::Unit) {
                    // With no signal both identity-preserving variants have the same logits as v6.
                    &baseline
                } else {
                    &measure(&checkpoint, &hidden, Some(gate))
                };
                println!("Seed {seed} hidden {gate:?} {result}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_memory_preserves_every_logit_and_open_memory_can_change_them() {
        let shape = division::shape(32, 2, 32, 4).unwrap();
        let mut weights: Vec<f64> = Residual::DepthAttention.initial(100, shape).into_iter().map(f64::from).collect();
        weights[shape.parameters()..].fill(0.25);
        let table = model::rows(&weights, shape);
        let checkpoint = Checkpoint { shape, weights, table };
        let example = checkpoint.prepare(&[2, 1, 6, 8]);
        for message in [Message::Mean, Message::Twice, Message::Normalized] {
            for output in [Output::Direct, Output::Preserve] {
                let gate = Gate { message, output, coefficient: 0.0 };
                assert_eq!(checkpoint.replay(&example, gate), example.original);
                let opened = checkpoint.replay(&example, Gate { coefficient: 0.1, ..gate });
                assert!(opened.iter().all(|score| score.is_finite()));
                assert_ne!(opened, example.original);
            }
        }
    }

    #[test]
    fn doubling_the_mean_and_halving_the_coefficient_cancel() {
        for output in [Output::Direct, Output::Preserve] {
            let message = [0.5, -1.0];
            let mut single = [1.0, 2.0];
            let mut double = single;
            Gate { message: Message::Mean, output, coefficient: -0.125 }.merge(&mut single, &message);
            Gate { message: Message::Twice, output, coefficient: -0.0625 }.merge(&mut double, &message);
            assert_eq!(single, double);
        }
    }
}
