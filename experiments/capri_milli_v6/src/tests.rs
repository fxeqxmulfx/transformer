use crate::reference;
use capri_milli_mixed::Result;
use capri_milli_mixed::data::{self, Random};
use capri_milli_mixed::division::{Residual, shape};
use capri_milli_mixed::model::{self, P, Shape};
use capri_milli_mixed::recipe::{NONE, Recipe, Trainer};
use capri_milli_mixed::schedule::scalars;
use kernite_cuda::Cuda;

fn double(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(value)).collect()
}

fn relative_error(values: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(values.len(), reference.len());
    let difference: f64 = values.iter().zip(reference).map(|(value, exact)| (f64::from(*value) - exact).powi(2)).sum();
    let energy: f64 = reference.iter().map(|value| value * value).sum();
    (difference / energy).sqrt()
}

fn learned(shape: Shape) -> Vec<f32> {
    let mut weights = Residual::DepthAttention.initial(7, shape);
    let queries = &mut weights[shape.parameters()..];
    queries.copy_from_slice(&Random(331).normals(queries.len(), 0.7));
    weights
}

#[test]
fn the_only_new_parameters_are_zero_queries() -> Result<()> {
    let shape = shape(128, 4, 128, 4)?;
    let weights = Residual::DepthAttention.initial(7, shape);
    assert_eq!(&weights[..shape.parameters()], data::initial(7, shape));
    assert_eq!(weights.len(), 406_688);
    assert_eq!(&weights[shape.parameters()..], &[0.0; 1024]);
    Ok(())
}

#[test]
fn zero_queries_recover_every_input_of_version_five() -> Result<()> {
    for layers in [1, 3, 4] {
        let shape = shape(128, 4, 128, layers)?;
        let weights = double(&Residual::DepthAttention.initial(13, shape));
        for window in [[2, 5, 19], [0, 1, 0], [96, 96, 96]] {
            let original = model::trace(&weights[..shape.parameters()], shape, &window);
            let actual = reference::states(shape, &weights, &window);
            assert_eq!(actual.len(), original.states.len());
            for (read, expected) in actual.iter().zip(&original.states) {
                for (value, target) in read.iter().flatten().zip(expected.iter().flatten()) {
                    assert!((value - target).abs() < 1e-12);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn the_prior_is_inside_softmax_and_the_total_mass_outside() {
    let sources = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let query = [0.0, 2.0_f64.sqrt() * 2.0_f64.ln()];
    // The score increment ln(2) cancels the second source's half weight.
    for value in reference::read(&sources, &query, 0.5) {
        assert!((value - 0.75).abs() < 1e-14);
    }
    assert_eq!(reference::read(&sources, &[0.0, 5000.0], 0.5), [0.0, 1.5]);
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn every_width_group_and_partial_batch_matches_binary64() -> Result<()> {
    let cuda = Cuda::new()?;
    let windows: Vec<[u32; 3]> = (0..67).map(|index| [index, 96 - index, 3 * index % 97]).collect();
    for (width, heads, layers) in [(32, 2, 1), (128, 4, 4), (192, 6, 2), (320, 10, 2)] {
        let shape = shape(width, heads, width, layers)?;
        let weights = learned(shape);
        let mut model = Recipe::new_with_depth_reads(&cuda, shape, &weights, 3, 64, 1)?;
        let expected = reference::logits(shape, &double(&model.weights()?), &windows);
        let actual = model.last_logits(&windows)?;
        let error = relative_error(&actual, &expected);
        let other = Recipe::new(&cuda, shape, &weights[..shape.parameters()], 3, 64, 1)?.last_logits(&windows)?;
        let distance = relative_error(&other, &expected);
        println!("width {width} nonzero queries {error:.3e}, additive {distance:.3e}");
        assert!(error < 0.02 && distance > 5.0 * error);
        model.set(shape.parameters(), &vec![0.0; weights.len() - shape.parameters()])?;
        let additive = relative_error(&model.last_logits(&windows)?, &double(&other));
        println!("width {width} zero queries against additive {additive:.3e}");
        assert!(additive < 0.02);
    }
    Ok(())
}

fn load_batch(model: &mut Recipe, windows: &[[u32; 3]]) -> Result<()> {
    let tokens: Vec<_> = (0..3).flat_map(|position| windows.iter().map(move |window| window[position])).collect();
    let mut targets = vec![NONE; tokens.len()];
    targets[2 * windows.len()..].fill(4);
    model.load(&tokens, &targets, &scalars(1, 1.0, 0.001, 0.01))
}

/// Check each coordinate of the full v6 decoder by central differences of a linear
/// functional of all logits. The GPU takes the same vector through its reverse pass.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn all_gradients_match_central_differences() -> Result<()> {
    let cuda = Cuda::new()?;
    let shape = shape(16, 1, 16, 2)?;
    let weights = learned(shape);
    let windows = [[8, 15, 11], [23, 34, 25], [77, 2, 11]];
    let mut model =
        Recipe::new_with_depth_reads(&cuda, shape, &weights, windows.len(), 64, 1)?.with_trainer(Trainer::Fused);
    load_batch(&mut model, &windows)?;
    let mut parameters = double(&model.weights()?);
    let direction: Vec<f32> = (0..P * windows.len()).map(|index| (index % 7) as f32 - 3.0).collect();
    let gradient = model.transposed_jacobian(&direction)?;
    let step = 1e-5;
    let mut expected = vec![0.0; parameters.len()];
    let mut separate = vec![0.0; parameters.len()];
    let gains = shape.gains()..shape.offsets();
    // Opposite signs can make the batch norm arbitrarily small. Keep the individual gain
    // derivatives as well as their sum and check that the GPU adds them correctly.
    for (position, window) in windows.iter().enumerate() {
        let mut single = vec![0.0; direction.len()];
        let range = position * P..(position + 1) * P;
        single[range.clone()].copy_from_slice(&direction[range.clone()]);
        let estimate = model.transposed_jacobian(&single)?;
        let objective = |parameters: &[f64]| -> f64 {
            reference::logits(shape, parameters, std::slice::from_ref(window))
                .iter()
                .zip(&direction[range.clone()])
                .map(|(logit, value)| logit * f64::from(*value))
                .sum()
        };
        let mut exact = vec![0.0; parameters.len()];
        for index in 0..parameters.len() {
            let original = parameters[index];
            parameters[index] = original + step;
            let above = objective(&parameters);
            parameters[index] = original - step;
            let below = objective(&parameters);
            parameters[index] = original;
            exact[index] = (above - below) / (2.0 * step);
            expected[index] += exact[index];
            separate[index] += f64::from(estimate[index]);
        }
        let error = relative_error(&estimate[gains.clone()], &exact[gains.clone()]);
        println!("gains for {window:?} {error:.3e}");
        assert!(error < 0.02);
    }
    assert_eq!(gradient.len(), expected.len());
    assert!(relative_error(&gradient, &separate) < 1e-5);
    assert!(relative_error(&gradient[gains.clone()], &separate[gains.clone()]) < 1e-5);
    let mut starts = vec![0];
    for layer in 0..shape.layers {
        starts.extend([
            shape.q(layer),
            shape.k(layer),
            shape.v(layer),
            shape.out(layer),
            shape.up(layer),
            shape.down(layer),
        ]);
    }
    starts.extend([shape.gains(), shape.offsets()]);
    starts.extend((shape.parameters()..=weights.len()).step_by(shape.width));
    for range in starts.windows(2) {
        let block = range[0]..range[1];
        let error = relative_error(&gradient[block.clone()], &expected[block.clone()]);
        println!("gradient {block:?} {error:.3e}");
        if block != gains {
            assert!(error < 0.04, "gradient {block:?}, relative error {error}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn zero_queries_learn_and_reload() -> Result<()> {
    let cuda = Cuda::new()?;
    let shape = shape(128, 4, 128, 4)?;
    let weights = Residual::DepthAttention.initial(3, shape);
    let windows = [[1, 2, 3], [91, 19, 2], [14, 28, 19]];
    let mut model =
        Recipe::new_with_depth_reads(&cuda, shape, &weights, windows.len(), 64, 1)?.with_trainer(Trainer::Fused);
    load_batch(&mut model, &windows)?;
    let before = model.last_logits(&windows)?;
    model.update(0)?;
    let trained = model.weights()?;
    for query in trained[shape.parameters()..].chunks_exact(shape.width) {
        assert!(query.iter().all(|value| value.is_finite()));
        assert!(query.iter().any(|value| value.abs() > 1e-5));
    }
    let after = model.last_logits(&windows)?;
    assert_ne!(before, after);
    let mut restored = Recipe::new_with_depth_reads(&cuda, shape, &trained, 64, 64, 1)?;
    assert_eq!(after, restored.last_logits(&windows)?);
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn one_head_and_one_layer_update_unpaired_controls() -> Result<()> {
    let cuda = Cuda::new()?;
    let shape = shape(16, 1, 16, 1)?;
    let weights = learned(shape);
    let windows = [[3, 5, 7], [11, 13, 17]];
    let mut model = Recipe::new_with_depth_reads(&cuda, shape, &weights, windows.len(), 64, 1)?;
    load_batch(&mut model, &windows)?;
    let gradient = model.loss_gradient(0)?;
    model.update(0)?;
    let trained = model.weights()?;
    assert_ne!(trained[shape.gains()], weights[shape.gains()]);
    for index in (shape.gains()..shape.offsets()).chain(shape.parameters()..trained.len()) {
        let change = 0.001 * gradient[index] / (gradient[index].abs() + 1e-8);
        assert!((weights[index] - change - trained[index]).abs() < 2e-7);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn accumulated_batches_include_every_query() -> Result<()> {
    use capri_milli_mixed::recipe::accumulate::Total;
    let cuda = Cuda::new()?;
    let shape = shape(32, 2, 32, 3)?;
    let weights = learned(shape);
    let mut model = Recipe::new_with_depth_reads(&cuda, shape, &weights, 1, 64, 2)?;
    let mut total = Total::new(&cuda, &model)?;
    model.load(&[1, 2, 3, 4, 5, 6], &[NONE, NONE, 52, NONE, NONE, 65], &[0.0; 6])?;
    let first = model.loss_gradient(0)?;
    let second = model.loss_gradient(1)?;
    let combined = model.loss_gradient_over(0..2, &mut total)?;
    let expected: Vec<_> =
        first.iter().zip(&second).map(|(left, right)| (f64::from(*left) + f64::from(*right)) / 2.0).collect();
    for start in (shape.parameters()..weights.len()).step_by(shape.width) {
        let query = start..start + shape.width;
        assert!(relative_error(&combined[query.clone()], &expected[query]) < 1e-5);
    }
    Ok(())
}
