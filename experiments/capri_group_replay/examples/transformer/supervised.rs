//! Give the decoder each target directly, including prefixes never sampled in replay.
use super::{
    Advantage, PROMPTS, Parameters, ROUNDS, Report, SCORES, Setting, TASKS, Tree, map_seeds, train,
};
use capri_group_replay::policy::{PREFIX_LIMIT, ROOT, sigmoid};
use std::fs::File;
use std::io::{BufWriter, Result, Write};
use std::ops::Range;
use std::path::PathBuf;

const PREPARATION: usize = 32;
const RATE: f64 = 0.125;

fn teach(parameters: &mut Parameters, steps: usize) {
    for _ in 0..steps {
        let mut gradient = Parameters::default();
        for (prompt, task) in TASKS.iter().enumerate() {
            let tree = Tree::new(parameters, prompt);
            let mut changes = [0.0; PREFIX_LIMIT];
            let mut path = task.target();
            while path > ROOT {
                changes[path / 2] = (path % 2) as f64 - sigmoid(tree.logits[path / 2]);
                path /= 2;
            }
            tree.backward(parameters, prompt, &changes, &mut gradient);
        }
        parameters.ascend(&mut gradient, RATE / PROMPTS as f64);
    }
}

fn rewards(parameters: &Parameters) -> [f64; PROMPTS] {
    std::array::from_fn(|prompt| TASKS[prompt].reward(&Tree::new(parameters, prompt).logits))
}

pub fn compare(directory: PathBuf, seeds: Range<u64>) -> Result<()> {
    let mut report = Report::open(directory.clone())?;
    let mut control = BufWriter::new(File::create(directory.join("supervised.csv"))?);
    writeln!(control, "seed,steps,mean_reward,minimum_reward")?;
    let setting = Setting {
        advantage: Advantage::LeaveOneOut,
        passes: 8,
        rate: RATE,
    };
    let steps = setting.passes * ROUNDS;
    let runs = map_seeds(seeds, |seed| {
        let mut parameters = Parameters::new(seed);
        teach(&mut parameters, PREPARATION);
        let initial = rewards(&parameters);
        let rows =
            SCORES.map(|score| train::<PROMPTS>(parameters.clone(), &TASKS, seed, setting, score));
        teach(&mut parameters, steps - PREPARATION);
        (seed, rows, initial, rewards(&parameters))
    });
    let mut pairs = Vec::new();
    for (seed, rows, initial, endpoint) in runs {
        pairs.push((seed, rows));
        for (updates, probabilities) in [(PREPARATION, initial), (steps, endpoint)] {
            assert!(probabilities.iter().all(|value| value.is_finite()));
            let mean = probabilities.iter().sum::<f64>() / PROMPTS as f64;
            let minimum = probabilities.into_iter().fold(1.0, f64::min);
            writeln!(control, "{seed},{updates},{mean:.14e},{minimum:.14e}")?;
        }
    }
    control.flush()?;
    report.record(PROMPTS, setting, &pairs)
}

#[test]
fn teaching_improves_joint_log_likelihood_from_uniform() {
    let mut parameters = Parameters::new(532);
    let score = |model: &Parameters| rewards(model).map(f64::ln).iter().sum::<f64>();
    let initial = score(&parameters);
    teach(&mut parameters, 1);
    assert!(score(&parameters) > initial);
}
