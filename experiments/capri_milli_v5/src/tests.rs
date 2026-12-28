use capri_milli_mixed::Result;
use capri_milli_mixed::data::{self, Divide};
use capri_milli_mixed::division::shape as capri_milli_v5;
use capri_milli_mixed::model;
use capri_milli_mixed::model::{Activation, Shape};
use capri_milli_mixed::recipe::Recipe;
use kernite_cuda::Cuda;

/// Windows of the held-out half, and their 97 scores at `c` in binary64 with `activation` between Up and Down.
fn reference(weights: &[f32], shape: Shape, windows: &[[u32; 3]]) -> Vec<f64> {
    let weights: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
    let rows = model::rows(&weights, shape);
    let last = |window: &[u32; 3]| model::trace(&weights, shape, window).states[2 * shape.layers][2].clone();
    windows.iter().flat_map(|window| model::scores(&rows, &last(window))).collect()
}

fn relative_error(values: &[f32], reference: &[f64]) -> f64 {
    let difference: f64 = values.iter().zip(reference).map(|(&value, exact)| (f64::from(value) - exact).powi(2)).sum();
    (difference / reference.iter().map(|exact| exact * exact).sum::<f64>()).sqrt()
}

/// v5 is v2 but for the function between Up and Down: the same weights, in number and in value.
#[test]
fn only_the_activation_differs_from_v2() {
    let (v2, v5) = (Shape::new(128, 4, 128, 4), capri_milli_v5(128, 4, 128, 4).unwrap());
    assert_eq!((v2.activation, v5.activation), (Activation::Silu, Activation::BoundedSilu));
    assert_eq!(v5.with_activation(Activation::Silu), v2);
    assert_eq!(data::initial(7, v5), data::initial(7, v2));
}

/// Near 0 the function is SiLU, and it stays inside `(−6, 6)` where SiLU does not.
#[test]
fn the_activation_is_silu_near_zero_and_bounded() {
    let (bounded, silu) = (Activation::BoundedSilu, Activation::Silu);
    for step in -1000..=1000 {
        let input = f64::from(step) / 1e4;
        assert!((bounded.of(input) - silu.of(input)).abs() <= input.abs().powi(3) / 108.0 + 1e-15);
    }
    assert!((-3000..=3000).all(|step| bounded.of(f64::from(step) / 100.0).abs() < 6.0));
    assert!(silu.of(30.0) > 29.0);
}

/// The scores that the GPU gives are those of the binary64 model with the bounded SiLU, not with SiLU. Up is
/// four times its first size, so that the two functions are far apart.
#[test]
#[ignore = "needs a GPU"]
fn the_scores_are_those_of_v5() -> Result<()> {
    let shape = capri_milli_v5(128, 4, 128, 4)?;
    let mut weights = data::initial(7, shape);
    for layer in 0..shape.layers {
        weights[shape.up(layer)..shape.down(layer)].iter_mut().for_each(|weight| *weight *= 4.0);
    }
    let windows: Vec<[u32; 3]> = Divide::new(7).held[..64].iter().map(|&[a, b, c, _]| [a, b, c]).collect();
    let cuda = Cuda::new()?;
    let scores = Recipe::new(&cuda, shape, &weights, 64, 64, 1)?.last_logits(&windows)?;
    let v5 = relative_error(&scores, &reference(&weights, shape, &windows));
    let v2 = relative_error(&scores, &reference(&weights, shape.with_activation(Activation::Silu), &windows));
    println!("relative error {v5:.2e} of v5, {v2:.2e} of v2");
    assert!(v5 < 0.02 && v2 > 10.0 * v5, "{v5} of v5, {v2} of v2");
    Ok(())
}
