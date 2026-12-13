//! The BF16 recipe against the FP32 engine of `engine.rs`, which `tests.rs` checks against
//! binary64, on the same weights, the table and matrices BF16 values: one forward and backward
//! pass, then one update. BF16 activations move each by up to 2⁻⁸ of itself, so the two agree
//! to a few in a hundred, each weight's block of the gradient as a whole.

use super::{NONE, Recipe};
use crate::Result;
use crate::data::{self, Divide};
use crate::engine::Engine;
use crate::model::{P, Shape};
use crate::tensor::{bf16, value};
use kernite_cuda::Cuda;

/// `‖a − b‖ / ‖b‖`.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        d += (f64::from(x) - f64::from(y)).powi(2);
        n += f64::from(y).powi(2);
    }
    (d / n).sqrt()
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn one_step_matches_the_fp32_engine() -> Result<()> {
    let shape = Shape { width: 128, heads: 4, ffn: 128, layers: 2 };
    let mut weights = data::initial(5, shape);
    weights[..shape.gains()].iter_mut().for_each(|x| *x = value(bf16(*x)));
    // Gains and offsets away from 1 and 0, so that their gradients and LeRoPE's turns are not
    // those of the start alone.
    for (i, x) in weights[shape.gains()..].iter_mut().enumerate() {
        *x += 0.3 * ((i as f32 * 0.7).sin());
    }
    let windows = 64;
    let rows: Vec<_> = Divide::new(3).seen[..windows].to_vec();
    let cuda = Cuda::new()?;
    let mut recipe = Recipe::new(&cuda, shape, &weights, windows, 8, 1)?;
    let (mut tokens, mut targets) = (vec![0; 3 * windows], vec![NONE; 3 * windows]);
    for (w, &[a, b, c, q]) in rows.iter().enumerate() {
        (tokens[w], tokens[windows + w], tokens[2 * windows + w]) = (a, b, c);
        targets[2 * windows + w] = q;
    }
    // AdamW's scalars of its first update at rate 10⁻³ and decay 10⁻⁴.
    recipe.load(&tokens, &targets, &[1.0 - 1e-7, 1e-2, 0.02f32.sqrt()])?;
    recipe.backward(0)?;
    let mut engine = Engine::new(&cuda, shape, &weights, windows)?;
    engine.forward(&rows)?;
    engine.backward(windows)?;
    // Logits and the mean loss.
    let (got, want) = (recipe.logits_at(windows, 2)?, engine.read_logits(windows)?);
    let logits = apart(&got, &want);
    println!("logits {logits:.2e}");
    assert!(logits < 0.02, "logits {logits}");
    let loss: f64 = want
        .chunks(P)
        .zip(&rows)
        .map(|(z, row)| {
            let top = z.iter().cloned().fold(f32::MIN, f32::max);
            let sum: f64 = z.iter().map(|&v| f64::from(v - top).exp()).sum();
            f64::from(top) + sum.ln() - f64::from(z[row[3] as usize])
        })
        .sum();
    let got = recipe.train_loss()?;
    println!("loss {got:.4} of {loss:.4}");
    assert!((got - loss).abs() < 0.01 * loss, "loss {got} of {loss}");
    // The gradient, block by block.
    let (got, want) = (recipe.gradient()?, engine.gradient()?);
    let s = shape;
    let mut blocks = vec![("table", 0..s.q(0))];
    for l in 0..s.layers {
        blocks.push(("qkv", s.q(l)..s.out(l)));
        blocks.push(("out", s.out(l)..s.up(l)));
        blocks.push(("up", s.up(l)..s.down(l)));
        blocks.push(("down", s.down(l)..s.q(l + 1)));
    }
    blocks.push(("gains", s.gains()..s.offsets()));
    blocks.push(("offsets", s.offsets()..s.parameters()));
    for (name, range) in blocks {
        let d = apart(&got[range.clone()], &want[range.clone()]);
        println!("{name:>8} {:>7} {d:.2e}", range.start);
        assert!(d < 0.05, "{name} at {}: {d}", range.start);
    }
    // One update moves each weight by at most about the rate, and the decayed ones are rounded
    // into their BF16 copies.
    recipe.step(0)?;
    let after = recipe.weights()?;
    let moved = after.iter().zip(&weights).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    println!("largest move {moved:.2e}");
    assert!(0.0 < moved && moved < 2e-3, "moved {moved}");
    let low = recipe.low_values()?;
    assert_eq!(low.len(), shape.gains());
    assert!(low.iter().zip(&after).all(|(&l, &p)| l == value(bf16(p))), "BF16 copies");
    Ok(())
}
