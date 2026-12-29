use super::*;
use capri_group_replay::policy::{PREFIX_LIMIT, ROOT};
use layers::*;

fn nonuniform() -> Parameters {
    let mut parameters = Parameters::new(1049);
    parameters.readout = [0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2, -0.1];
    parameters
}

// Independent flat-sequence computation using a single attention query at
// the last position. Keys and values are recomputed for each prefix.
fn sequence(parameters: &Parameters, prompt: usize, prefix: usize) -> f64 {
    let depth = prefix.ilog2() as usize;
    let history: Vec<_> = (0..=depth)
        .map(|position| {
            let token = if position == 0 {
                prompt
            } else {
                PROMPTS + ((prefix >> (depth - position)) & 1)
            };
            let mut input = parameters.tokens[token];
            accumulate(&mut input, &parameters.positions[position], 1.0);
            input
        })
        .collect();
    let mut residual = history[depth];
    let query = project(&parameters.queries, &Normalized::new(residual).values);
    let mut total = 0.0;
    let mut context = [0.0; WIDTH];
    for input in history {
        let normalized = Normalized::new(input);
        let key = project(&parameters.keys, &normalized.values);
        let weight = (dot(&query, &key) / (WIDTH as f64).sqrt()).exp();
        total += weight;
        accumulate(
            &mut context,
            &project(&parameters.values, &normalized.values),
            weight,
        );
    }
    accumulate(
        &mut residual,
        &project(&parameters.attention_output, &context),
        1.0 / total,
    );
    let input = Normalized::new(residual);
    for (expand, contract) in parameters.expand.iter().zip(&parameters.contract) {
        accumulate(&mut residual, contract, dot(expand, &input.values).tanh());
    }
    dot(&parameters.readout, &Normalized::new(residual).values) / (WIDTH as f64).sqrt()
}

#[test]
fn all_prefixes_match_independent_causal_sequences() {
    let parameters = nonuniform();
    for (prompt, task) in TASKS.into_iter().enumerate() {
        assert_eq!(task.target(), [26, 21, 28, 19][prompt]);
        let tree = Tree::new(&parameters, prompt);
        for prefix in ROOT..PREFIX_LIMIT {
            let expected = sequence(&parameters, prompt, prefix);
            assert!((tree.logits[prefix] - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn all_parameter_derivatives_match_finite_differences() {
    let mut parameters = nonuniform();
    let mut gradient = Parameters::default();
    let changes: [[f64; PREFIX_LIMIT]; PROMPTS] = std::array::from_fn(|prompt| {
        std::array::from_fn(|prefix| ((prompt * PREFIX_LIMIT + prefix) as f64).sin())
    });
    for (prompt, change) in changes.iter().enumerate() {
        Tree::new(&parameters, prompt).backward(&parameters, prompt, change, &mut gradient);
    }
    let objective = |candidate: &Parameters| {
        changes
            .iter()
            .enumerate()
            .map(|(prompt, change)| {
                Tree::new(candidate, prompt)
                    .logits
                    .iter()
                    .zip(change)
                    .map(|(logit, coefficient)| logit * coefficient)
                    .sum::<f64>()
            })
            .sum::<f64>()
    };
    let step = 1e-5;
    let mut checked = 0;
    for (block, derivatives) in gradient.blocks().into_iter().enumerate() {
        for (row, vector) in derivatives.iter().enumerate() {
            for (column, &derivative) in vector.iter().enumerate() {
                let weight = parameters.blocks()[block][row][column];
                parameters.blocks()[block][row][column] = weight + step;
                let plus = objective(&parameters);
                parameters.blocks()[block][row][column] = weight - step;
                let minus = objective(&parameters);
                parameters.blocks()[block][row][column] = weight;
                let expected = (plus - minus) / (2.0 * step);
                assert!(
                    (expected - derivative).abs() < 1e-7,
                    "block {block}, row {row}, column {column}, got {derivative}, expected {expected}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 600);
}

#[test]
fn first_pass_agrees_across_scores_for_both_advantages() {
    for advantage in [Advantage::LeaveOneOut, Advantage::Standardized] {
        let setting = Setting {
            advantage,
            passes: 1,
            rate: 1.0,
        };
        let rows =
            SCORES.map(|score| train::<PROMPTS>(Parameters::new(23), &TASKS, 23, setting, score));
        assert!(rows.windows(2).all(|pair| pair[0] == pair[1]));
    }
}

#[test]
fn both_first_tokens_can_win_even_with_negative_prefix_weight() {
    for (prompt, task) in SUFFIXES.into_iter().enumerate() {
        let suffix = TASKS[prompt].target() % 8;
        assert_eq!(
            task.winners().collect::<Vec<_>>(),
            [16 + suffix, 24 + suffix]
        );
        assert!(task.viable(2) && task.viable(3));
        assert_eq!(task.reward(&[0.0; PREFIX_LIMIT]), 0.125);
    }
    let group = [18, 26, 26, 26, 16, 16, 16, 16];
    let batch = Batch::new(SUFFIXES[0], group, Advantage::LeaveOneOut);
    assert!(batch.mass[2] < 0.0 && batch.mass[3] > 0.0);
    assert_eq!(batch.mass[2], -batch.mass[3]);
    assert_eq!(batch.mass[ROOT], 0.0);
}

#[test]
fn conditional_divergence_matches_all_sixteen_paths() {
    use capri_group_replay::policy::sigmoid;
    use capri_group_replay::replay::divergence;
    let sampling = Tree::new(&nonuniform(), 2).logits;
    let current = Tree::new(&nonuniform(), 3).logits;
    for task in [TASKS[2], SUFFIXES[2]] {
        let mut probability = [0.0; 2];
        let mut total = [0.0; 2];
        for answer in 0..16 {
            let mut prefix = ROOT;
            let mut weight = 1.0;
            let mut distance = 0.0;
            for shift in (0..4).rev() {
                let token = (answer >> shift) & 1;
                let chance = sigmoid(sampling[prefix]);
                weight *= if token == 1 { chance } else { 1.0 - chance };
                distance += divergence(sampling[prefix], current[prefix]);
                prefix = 2 * prefix + token;
            }
            let success = match task {
                Task::Suffix(_) => answer % 8 == 4,
                _ => answer == 12,
            };
            probability[usize::from(success)] += weight;
            total[usize::from(success)] += weight * distance;
        }
        let mut measurements = Measurements::default();
        measurements.observe(task, &sampling, &current);
        let row = measurements.finish(1);
        assert!((probability[1] - task.reward(&sampling)).abs() < 1e-13);
        assert!((row[5] - total[1] / probability[1]).abs() < 1e-13);
        assert!((row[6] - total[0] / probability[0]).abs() < 1e-13);
    }
}
