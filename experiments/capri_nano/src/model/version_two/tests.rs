use super::*;
use crate::data::{Random, Sampler, Task};
use crate::model::{EPS, Q};
use crate::train::{Architecture, Cfg, Run};

const ROWS: [Row; 4] = [[0, 1, 0], [3, 20, 5], [9, 9, 1], [12, 3, 4]];

fn normalize(vector: &mut [f64]) {
    let square: f64 = vector.iter().map(|value| value * value).sum();
    let divisor = (EPS + square / vector.len() as f64).sqrt();
    for value in vector {
        *value /= divisor;
    }
}

// Archived checkpoints from before column regularization use column_epsilon = 0.
fn reference<const WIDTH: usize>(
    weights: &[f64],
    depth: usize,
    [first, second, _]: Row,
    column_epsilon: f64,
) -> Vec<f64> {
    let mut table = weights[..P * WIDTH].to_vec();
    for row in table.as_chunks_mut::<WIDTH>().0 {
        normalize(row);
    }
    let left = &table[first as usize * WIDTH..];
    let right = &table[second as usize * WIDTH..];
    let mut state = [0.0; WIDTH];
    for channel in (0..WIDTH).step_by(2) {
        state[channel] = (left[channel] - right[channel + 1]) / 2.0_f64.sqrt();
        state[channel + 1] = (left[channel + 1] + right[channel]) / 2.0_f64.sqrt();
    }
    let end = (P + depth * WIDTH) * WIDTH;
    let layers = weights[P * WIDTH..end].chunks_exact(WIDTH * WIDTH);
    let divisor = (depth as f64).sqrt();
    for layer in layers {
        let mut branch = [0.0; WIDTH];
        for (input, column) in state.iter().zip(layer.as_chunks::<WIDTH>().0) {
            let length = (column.iter().map(|value| value.powi(2)).sum::<f64>() + column_epsilon).sqrt();
            if length > 0.0 {
                for output in 0..WIDTH {
                    branch[output] += input * column[output] / length;
                }
            }
        }
        for value in &mut branch {
            *value = 6.0 * (*value / 6.0).tanh() / (1.0 + (-*value).exp());
        }
        normalize(&mut branch);
        for channel in 0..WIDTH {
            state[channel] += branch[channel] / divisor;
        }
    }
    if weights.len() > end {
        table.copy_from_slice(&weights[end..]);
        for row in table.as_chunks_mut::<WIDTH>().0 {
            normalize(row);
        }
    }
    table
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .map(|row| row.iter().zip(&state).map(|(value, hidden)| value * hidden).sum())
        .collect()
}

#[test]
fn normalized_columns_and_tied_logits_match_scalar_reference() {
    let configuration = Cfg::fast(4, 421);
    let mut run = Run::for_task(&configuration, Task::Division, Architecture::Tied);
    let original = Run::new(&configuration);
    assert_eq!(run.w.len(), 7200);
    for (weight, previous) in run.w.iter().zip(original.w) {
        assert!((weight * 2.0_f64.sqrt() - previous).abs() < 1e-15);
    }
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut scratch = run.model.scratch();
    let mut gradient = vec![0.0; run.w.len()];
    let start = P * 32;
    run.w[start..start + 32].fill(0.0);
    version.gradient(&run.model, &run.w, &ROWS, &mut scratch, &mut gradient);
    assert!(gradient[start..start + 32].iter().all(|value| value.is_finite()));
    assert!(gradient[start..start + 32].iter().any(|value| *value != 0.0));
    for (row, scores) in ROWS.into_iter().zip(scratch.z.as_chunks::<Q>().0) {
        for (expected, actual) in reference::<32>(&run.w, 4, row, EPS).iter().zip(scores) {
            assert!((expected - actual).abs() < 1e-11);
        }
    }
}

#[test]
fn column_epsilon_bounds_radial_and_transverse_derivatives_at_zero_and_nearby() {
    let model = Model::new(32, 4);
    let mut version = VersionTwo::new(&model, model.size());
    let mut weights = vec![0.0; model.size()];
    let start = P * model.d;
    for radius in [0.0, 1e-12, EPS.sqrt(), 1.0] {
        weights[start] = radius;
        version.prepare(&weights, model.d);
        let divisor = (radius * radius + 1e-5).sqrt();
        assert!((version.effective[start] - radius / divisor).abs() < 1e-14);
        let mut gradient = vec![0.0; weights.len()];
        gradient[start] = 1.0;
        gradient[start + 1] = -2.0;
        version.differentiate_weights(&mut gradient, model.d);
        assert!((gradient[start] - 1e-5 / divisor.powi(3)).abs() < 1e-12);
        assert!((gradient[start + 1] + 2.0 / divisor).abs() < 1e-12);
        assert!(gradient.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn each_block_adds_half_its_normalized_write_at_depth_four() {
    let run = Run::for_task(&Cfg::fast(4, 421), Task::Addition, Architecture::Tied);
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut scratch = run.model.scratch();
    version.prepare(&run.w, run.model.d);
    version.forward(&run.model, &ROWS, &mut scratch);
    let count = ROWS.len() * run.model.d;
    let stride = BATCH * run.model.d;
    for layer in 0..run.model.depth {
        let start = layer * stride;
        let input = &scratch.n[start..][..count];
        let write = &scratch.y[start..][..count];
        let output =
            if layer + 1 == run.model.depth { &scratch.h[..count] } else { &scratch.n[start + stride..][..count] };
        for ((before, contribution), after) in input.iter().zip(write).zip(output) {
            assert_eq!(*after, before + 0.5 * contribution);
        }
    }
}

#[test]
fn cross_entropy_gradient_matches_differences_in_each_parameter_group() {
    check_gradient(32, 4, Architecture::Tied, &ROWS);
    check_gradient(128, 1, Architecture::Tied, &ROWS);
    let (training, _) = Task::Addition.split(421);
    let mut sampler = Sampler::new(421, training.len());
    for batch in 0..10 {
        let indices = sampler.next();
        if batch == 0 || batch == 9 {
            let rows: Vec<_> = indices.iter().map(|&index| training[index]).collect();
            check_gradient(32, 4, Architecture::Tied, &rows);
            check_gradient(256, 1, Architecture::Tied, &rows);
            check_gradient(256, 1, Architecture::Separate, &rows);
        }
    }
}

fn check_gradient(width: usize, depth: usize, architecture: Architecture, rows: &[Row]) {
    let mut configuration = Cfg::fast(depth, 421);
    configuration.d = width;
    let run = Run::for_task(&configuration, Task::Addition, architecture);
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut scratch = run.model.scratch();
    let mut gradient = vec![0.0; run.w.len()];
    version.gradient(&run.model, &run.w, rows, &mut scratch, &mut gradient);
    let mut random = Random(721);
    let mut start = 0;
    let mut ends: Vec<_> = (0..=depth).map(|layer| (P + layer * width) * width).collect();
    if architecture == Architecture::Separate {
        ends.push(run.w.len());
    }
    for end in ends {
        let range = start..end;
        start = end;
        for _ in 0..3 {
            let direction = random.normals(range.len(), 0.03);
            let predicted: f64 =
                gradient[range.clone()].iter().zip(&direction).map(|(change, value)| change * value).sum();
            let mut losses = |distance: f64| {
                let mut trial = run.w.clone();
                for (weight, value) in trial[range.clone()].iter_mut().zip(&direction) {
                    *weight += distance * value;
                }
                version.prepare(&trial, run.model.d);
                version.forward(&run.model, rows, &mut scratch);
                rows.iter()
                    .zip(scratch.z.as_chunks::<Q>().0)
                    .map(|(row, scores)| {
                        let logits = &scores[..P];
                        let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let sum: f64 = logits.iter().map(|score| (score - peak).exp()).sum();
                        (peak - logits[row[2] as usize]) + sum.ln()
                    })
                    .collect::<Vec<_>>()
            };
            // Subtract per example before summing to avoid cancellation of large batch totals.
            let measured = losses(1e-5)
                .into_iter()
                .zip(losses(-1e-5))
                .map(|(positive, negative)| positive - negative)
                .sum::<f64>()
                / 2e-5;
            assert!((measured - predicted).abs() < 1e-7 * (1.0 + predicted.abs()), "{measured} vs {predicted}");
        }
    }
}

#[test]
fn retying_the_classifier_recovers_logits_and_summed_gradients() {
    let mut configuration = Cfg::fast(1, 421);
    configuration.d = 256;
    let tied = Run::for_task(&configuration, Task::Addition, Architecture::Tied);
    let mut separate = Run::for_task(&configuration, Task::Addition, Architecture::Separate);
    let table = P * configuration.d;
    let offset = tied.w.len();
    assert_eq!(offset, 90_368);
    assert_eq!(&separate.w[..offset], &tied.w);
    assert_ne!(&separate.w[offset..], &tied.w[..table]);
    separate.w[offset..].copy_from_slice(&tied.w[..table]);
    let evaluate = |run: &Run| {
        let mut version = VersionTwo::new(&run.model, run.w.len());
        let mut scratch = run.model.scratch();
        let mut gradient = vec![f64::NAN; run.w.len()];
        version.gradient(&run.model, &run.w, &run.train[..BATCH], &mut scratch, &mut gradient);
        (scratch.z, gradient)
    };
    let (scores, gradient) = evaluate(&tied);
    let (separate_scores, separate_gradient) = evaluate(&separate);
    assert_eq!(scores, separate_scores);
    assert_eq!(&gradient[table..], &separate_gradient[table..offset]);
    for index in 0..table {
        let combined = separate_gradient[index] + separate_gradient[offset + index];
        assert!((combined - gradient[index]).abs() < 1e-9);
    }
}

#[test]
#[ignore = "requires the seed-421 addition checkpoint"]
fn addition_checkpoint_solves_every_pair_with_scalar_readout() {
    check_four_block_solution("runs/addition-seed-421/addition-v2-421-747.bin");
}

#[test]
#[ignore = "requires the seed-421 four-block addition checkpoints without warmup"]
fn addition_without_warmup_solves_every_pair_with_scalar_readout() {
    let directory = "runs/addition-width-32-depth-4-rate-0.1-decay-0.0001-seed-421";
    check_four_block_solution(&format!("{directory}/addition-v2-421-582.bin"));
    check_four_block_solution(&format!("{directory}/addition-v2-421-20000.bin"));
}

#[test]
#[ignore = "requires the seed-421 full-batch solution"]
fn full_batch_addition_solves_every_pair_with_scalar_readout() {
    check_four_block_solution(
        "runs/addition-full-batch-width-32-depth-4-rate-0.1-decay-0.0001-seed-421/addition-v2-full-421-377.bin",
    );
}

#[test]
#[ignore = "requires the seed-421 full-batch AMSGrad solution"]
fn full_batch_amsgrad_solves_every_pair_with_scalar_readout() {
    let margin = check_four_block_solution(
        "runs/addition-amsgrad-full-batch-width-32-depth-4-rate-0.1-decay-0.0001-seed-421/addition-v2-amsgrad-full-421-1007.bin",
    );
    assert!((margin - 0.000002475).abs() < 5e-10);
}

#[test]
#[ignore = "requires both seed-421 residual solutions with column epsilon"]
fn residual_solutions_with_column_epsilon_match_scalar_readout() {
    let adamw = "runs/addition-column-epsilon-adamw-full-batch-residual-seed-421";
    let amsgrad = "runs/addition-column-epsilon-amsgrad-full-batch-residual-seed-421";
    let adamw_margin = scalar_margin(&format!("{adamw}/addition-v2-full-421-366.bin"), EPS);
    let amsgrad_margin = scalar_margin(&format!("{amsgrad}/addition-v2-amsgrad-full-421-1078.bin"), EPS);
    assert!((adamw_margin - 0.005572052).abs() < 5e-10);
    assert!((amsgrad_margin - 0.001716658).abs() < 5e-10);
}

#[test]
#[ignore = "requires both seed-421 residual solutions without weight decay"]
fn residual_solutions_without_weight_decay_match_scalar_readout() {
    let adam = "runs/addition-without-weight-decay-adamw-full-batch-residual-seed-421";
    let amsgrad = "runs/addition-without-weight-decay-amsgrad-full-batch-residual-seed-421";
    let adam_margin = scalar_margin(&format!("{adam}/addition-v2-full-421-332.bin"), EPS);
    let amsgrad_margin = scalar_margin(&format!("{amsgrad}/addition-v2-amsgrad-full-421-932.bin"), EPS);
    assert!((adam_margin - 0.015549115).abs() < 5e-10);
    assert!((amsgrad_margin - 0.000641893).abs() < 5e-10);
}

#[test]
#[ignore = "requires the seed-421 full-batch gradient descent solution"]
fn full_batch_gradient_descent_solves_every_pair_with_scalar_readout() {
    let directory = "runs/addition-without-weight-decay-sgd-full-batch-residual-seed-421";
    let margin = scalar_margin(&format!("{directory}/addition-v2-sgd-full-421-6200.bin"), EPS);
    assert!((margin - 0.000763380).abs() < 5e-10);
}

fn check_four_block_solution(path: &str) -> f64 {
    scalar_margin(path, 0.0)
}

fn scalar_margin(path: &str, column_epsilon: f64) -> f64 {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len(), 7200 * 8);
    let weights: Vec<_> = bytes.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes).collect();
    let mut minimum_margin = f64::INFINITY;
    for left in 0..97 {
        for right in 0..97 {
            let answer = (left + right) % 97;
            let logits = reference::<32>(&weights, 4, [left, right, answer], column_epsilon);
            for (candidate, score) in logits.iter().enumerate() {
                if candidate != answer as usize {
                    let margin = logits[answer as usize] - score;
                    assert!(margin > 0.0, "wrong sum for {left} + {right}");
                    minimum_margin = minimum_margin.min(margin);
                }
            }
        }
    }
    minimum_margin
}

#[test]
#[ignore = "requires the seed-421 width-128 addition checkpoint"]
fn wide_addition_endpoint_matches_scalar_readout() {
    check_single_block::<128>("runs/addition-width-128-depth-1-seed-421", "v2", 20_000, 4704, 4675);
}

#[test]
#[ignore = "requires the seed-421 width-256 addition checkpoints"]
fn constant_rate_addition_matches_scalar_readout() {
    let tied = "runs/addition-width-256-depth-1-rate-0.001-decay-0.01-seed-421";
    let separate = "runs/addition-separate-width-256-depth-1-rate-0.001-decay-0.01-seed-421";
    check_single_block::<256>(tied, "v2", 0, 50, 47);
    check_single_block::<256>(separate, "v2-separate", 0, 42, 45);
    check_single_block::<256>(tied, "v2", 467, 4485, 44);
    check_single_block::<256>(separate, "v2-separate", 467, 4514, 0);
    check_single_block::<256>(tied, "v2", 20_000, 4704, 800);
}

#[test]
#[ignore = "requires the seed-421 tied addition checkpoints with weight decay 0.001"]
fn reduced_decay_addition_matches_scalar_readout() {
    let directory = "runs/addition-width-256-depth-1-rate-0.001-decay-0.001-seed-421";
    check_single_block::<256>(directory, "v2", 467, 4487, 44);
}

fn check_single_block<const WIDTH: usize>(
    directory: &str,
    version: &str,
    update: usize,
    training_correct: usize,
    held_correct: usize,
) {
    let tables = if version == "v2" { 1 } else { 2 };
    let parameters = (tables * P + WIDTH) * WIDTH;
    let weights = if update == 0 {
        crate::data::initial_with_variance(421, parameters, 1.0 / WIDTH as f64)
    } else {
        let bytes =
            std::fs::read(format!("{directory}/addition-{version}-width-{WIDTH}-depth-1-421-{update}.bin")).unwrap();
        assert_eq!(bytes.len(), parameters * 8);
        bytes.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes).collect()
    };
    let (training, held) = Task::Addition.split(421);
    let mut after_left = [[false; P]; P];
    let mut after_right = [[false; P]; P];
    for &[left, right, answer] in &training {
        after_left[left as usize][answer as usize] = true;
        after_right[right as usize][answer as usize] = true;
    }
    for (split, rows, expected) in [("training", training, training_correct), ("held", held, held_correct)] {
        let mut correct = 0;
        let mut copies = 0;
        let mut seen_with_both = 0;
        for [left, right, answer] in rows {
            assert_eq!(answer, (left + right) % 97);
            assert_eq!(after_left[left as usize][answer as usize], split == "training");
            assert_eq!(after_right[right as usize][answer as usize], split == "training");
            let logits = reference::<WIDTH>(&weights, 1, [left, right, answer], 0.0);
            let prediction = (0..P).max_by(|&first, &second| logits[first].total_cmp(&logits[second])).unwrap();
            assert!(logits.iter().enumerate().all(|(index, value)| index == prediction || *value < logits[prediction]));
            correct += usize::from(prediction == answer as usize);
            copies += usize::from(prediction == left as usize);
            seen_with_both +=
                usize::from(after_left[left as usize][prediction] && after_right[right as usize][prediction]);
        }
        eprintln!(
            "{version} width {WIDTH} update {update} {split} correct {correct} copies {copies} seen with both {seen_with_both}"
        );
        assert_eq!(correct, expected);
    }
}
