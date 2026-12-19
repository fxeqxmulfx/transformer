//! The BF16 recipe against the FP32 engine of `engine.rs`, which `tests.rs` checks against
//! binary64, on the same weights, the table and matrices BF16 values: one forward and backward
//! pass, then one update, of several widths, heads, FFNs and depths. BF16 activations move each
//! by up to 2⁻⁸ of itself, so the two agree to a few in a hundred, each weight's block of the
//! gradient as a whole.

use super::{NONE, Recipe};
use crate::Result;
use crate::data::{self, BOS, Divide, EOS, OVER, PLUS};
use crate::engine::Engine;
use crate::model::{self, P, Shape};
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
    let cuda = Cuda::new()?;
    // Of 64 windows, and of 39, a batch of rows of no 8s whose attention's blocks have idle lanes.
    let shapes = [
        (128, 4, 128, 2, 64),
        (128, 4, 128, 2, 39),
        (32, 2, 48, 3, 64),
        (32, 2, 48, 3, 39),
        (96, 3, 192, 2, 64),
        (256, 8, 512, 1, 64),
        (512, 8, 512, 1, 64),
    ];
    for (width, heads, ffn, layers, windows) in shapes {
        one_step_of(&cuda, Shape::new(width, heads, ffn, layers), windows)?;
    }
    Ok(())
}

/// One forward and backward pass and one update of a model of `shape` over `windows` windows.
fn one_step_of(cuda: &Cuda, shape: Shape, windows: usize) -> Result<()> {
    println!("{shape:?}, {windows} windows");
    let mut weights = data::initial(5, shape);
    weights[..shape.gains()].iter_mut().for_each(|x| *x = value(bf16(*x)));
    // Gains and offsets away from 1 and 0, so that their gradients and LeRoPE's turns are not
    // those of the start alone.
    for (i, x) in weights[shape.gains()..].iter_mut().enumerate() {
        *x += 0.3 * ((i as f32 * 0.7).sin());
    }
    let rows: Vec<_> = Divide::new(3).seen[..windows].to_vec();
    let mut recipe = Recipe::new(cuda, shape, &weights, windows, 8, 1)?;
    let (mut tokens, mut targets) = (vec![0; 3 * windows], vec![NONE; 3 * windows]);
    for (w, &[a, b, c, q]) in rows.iter().enumerate() {
        (tokens[w], tokens[windows + w], tokens[2 * windows + w]) = (a, b, c);
        targets[2 * windows + w] = q;
    }
    // AdamW's scalars of its first update at rate 10⁻³ and decay 10⁻⁴.
    recipe.load(&tokens, &targets, &[1.0 - 1e-7, 1e-2, 0.02f32.sqrt()])?;
    recipe.backward(0)?;
    let mut engine = Engine::new(cuda, shape, &weights, windows)?;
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

/// A window's logits are the same bit for bit of a training pass over a batch of 512 windows and
/// of a scoring pass over 20 of them in another order, padded to 64: no kernel of the forward pass
/// sums in an order that its batch sets, so that a model scores, and would sample, what it trained
/// on.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn a_windows_logits_are_the_same_in_any_batch() -> Result<()> {
    let cuda = Cuda::new()?;
    for (width, heads, ffn, layers) in [(128, 4, 128, 2), (32, 2, 48, 3), (512, 16, 512, 1)] {
        let shape = Shape::new(width, heads, ffn, layers);
        let weights = data::initial(7, shape);
        let windows = 512;
        let rows: Vec<_> = Divide::new(3).seen[..windows].to_vec();
        let mut recipe = Recipe::new(&cuda, shape, &weights, windows, 32, 1)?;
        let (mut tokens, mut targets) = (vec![0; 3 * windows], vec![NONE; 3 * windows]);
        for (w, &[a, b, c, q]) in rows.iter().enumerate() {
            (tokens[w], tokens[windows + w], tokens[2 * windows + w]) = (a, b, c);
            targets[2 * windows + w] = q;
        }
        recipe.load(&tokens, &targets, &[1.0 - 1e-7, 1e-2, 0.02f32.sqrt()])?;
        recipe.backward(0)?;
        let trained = recipe.logits_at(windows, 2)?;
        // 20 of the windows, from the last back by 3s, in a batch of their own.
        let some: Vec<usize> = (0..20).map(|i| windows - 1 - 3 * i).collect();
        let w = super::padded(some.len(), 3);
        let mut tokens = vec![0; 3 * w];
        for (i, &at) in some.iter().enumerate() {
            for t in 0..3 {
                tokens[t * w + i] = rows[at][t];
            }
        }
        recipe.stokens.part_mut(0..3 * w)?.write(&tokens)?;
        recipe.forward(w, None)?;
        let scored = recipe.logits.part(2 * w * super::PADDED..3 * w * super::PADDED)?.read()?;
        for (i, &at) in some.iter().enumerate() {
            let (got, want) = (&scored[i * super::PADDED..][..P], &trained[at * P..][..P]);
            let same = got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{shape:?}: window {at} scored as {i} of {w}: {:?} against {:?}", &got[..4], &want[..4]);
        }
        println!("{shape:?}: {} windows the same", some.len());
    }
    Ok(())
}

/// Two runs of the same updates from the same weights end in the same weights, bit for bit, and
/// say the same losses: no sum of the backward pass or of the loss is in an order that the GPU's
/// timing sets.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn two_runs_end_in_the_same_weights() -> Result<()> {
    let cuda = Cuda::new()?;
    for (width, heads, ffn, layers, windows) in [(128, 4, 128, 4, 2048), (64, 2, 64, 2, 512), (512, 16, 512, 1, 256)] {
        let shape = Shape::new(width, heads, ffn, layers);
        let weights = data::initial(9, shape);
        let rows = &Divide::new(3).seen;
        let run = || -> Result<(Vec<f32>, Vec<f64>)> {
            let mut recipe = Recipe::new(&cuda, shape, &weights, windows, 32, 3)?;
            let (mut tokens, mut targets) = (vec![0; 9 * windows], vec![NONE; 9 * windows]);
            for i in 0..3 {
                for w in 0..windows {
                    let [a, b, c, q] = rows[(i * windows + w) % rows.len()];
                    let at = 3 * windows * i;
                    (tokens[at + w], tokens[at + windows + w], tokens[at + 2 * windows + w]) = (a, b, c);
                    targets[at + 2 * windows + w] = q;
                }
            }
            let hyper: Vec<f32> = (0..3).flat_map(|_| [1.0 - 1e-7, 1e-2, 0.02f32.sqrt()]).collect();
            recipe.load(&tokens, &targets, &hyper)?;
            let mut losses = vec![];
            for i in 0..3 {
                recipe.update(i)?;
                losses.push(recipe.train_loss()?);
            }
            Ok((recipe.weights()?, losses))
        };
        let ((first, lost), (second, lost_again)) = (run()?, run()?);
        let differ = first.iter().zip(&second).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!(
            "{shape:?}, {windows} windows: {differ} of {} weights differ, losses {lost:?} {lost_again:?}",
            first.len()
        );
        assert_eq!(differ, 0, "{shape:?}");
        assert_eq!(lost, lost_again, "{shape:?}");
    }
    Ok(())
}

/// Windows of 6 positions and a table of 101 tokens, `BOS a op b q EOS` asked `q` at `b`, against
/// the binary64 reference of `model.rs` on the same weights, the table and matrices BF16 values:
/// the logits at `b` within 2%, the summed loss within 1%, and within 10% the gradient along a
/// direction in the table, in each matrix of each block, in the SSMax gains and in the LeRoPE
/// offsets, against central differences of the binary64 mean loss; on 2026-12-14 the worst was
/// 4.3%.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn six_positions_match_binary64() -> Result<()> {
    let shape = Shape::new(128, 4, 128, 2).window(data::TOKENS, data::OP_POSITIONS);
    let mut weights = data::initial(9, shape);
    weights[..shape.gains()].iter_mut().for_each(|x| *x = value(bf16(*x)));
    for (i, x) in weights[shape.gains()..].iter_mut().enumerate() {
        *x += 0.3 * ((i as f32 * 0.7).sin());
    }
    let (windows, p) = (8, P as u32);
    let pairs = &Divide::new(3).pairs;
    let picked: Vec<[u32; 6]> = (0..windows)
        .map(|w| {
            let [a, b, _, q] = pairs[1163 * w + 5];
            if w % 2 == 0 { [BOS, a, OVER, b, q, EOS] } else { [BOS, a, PLUS, b, (a + b) % p, EOS] }
        })
        .collect();
    let cuda = Cuda::new()?;
    let mut recipe = Recipe::new(&cuda, shape, &weights, windows, 8, 1)?;
    let (mut tokens, mut targets) = (vec![0; 6 * windows], vec![NONE; 6 * windows]);
    for (w, x) in picked.iter().enumerate() {
        (0..6).for_each(|t| tokens[t * windows + w] = x[t]);
        targets[3 * windows + w] = x[4];
    }
    recipe.load(&tokens, &targets, &[1.0, 1e-2, 0.02f32.sqrt()])?;
    recipe.backward(0)?;
    let w: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
    let asked: Vec<(Vec<u32>, u32)> = picked.iter().map(|x| (x[..4].to_vec(), x[4])).collect();
    let want: Vec<f32> = asked.iter().flat_map(|(x, _)| model::logits(&w, shape, x)).map(|z| z as f32).collect();
    let logits = apart(&recipe.logits_at(windows, 3)?, &want);
    println!("logits {logits:.2e}");
    assert!(logits < 0.02, "logits {logits}");
    let (got, loss) = (recipe.train_loss()?, windows as f64 * model::loss_of(&w, shape, &asked));
    println!("loss {got:.4} of {loss:.4}");
    assert!((got - loss).abs() < 0.01 * loss, "loss {got} of {loss}");
    let grad = recipe.gradient()?;
    let s = shape;
    let mut groups = vec![("table", 0..s.q(0))];
    for l in 0..s.layers {
        groups.extend([("q", s.q(l)..s.k(l)), ("k", s.k(l)..s.v(l)), ("v", s.v(l)..s.out(l))]);
        groups.extend([("out", s.out(l)..s.up(l)), ("up", s.up(l)..s.down(l)), ("down", s.down(l)..s.q(l + 1))]);
    }
    groups.extend([("gains", s.gains()..s.offsets()), ("offsets", s.offsets()..s.parameters())]);
    for (name, group) in groups {
        let (mut plus, mut minus, mut analytic) = (w.clone(), w.clone(), 0.0);
        let h = 1e-6;
        for i in group.clone() {
            let direction = (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0;
            plus[i] += h * direction;
            minus[i] -= h * direction;
            analytic += f64::from(grad[i]) * direction;
        }
        let numerical = (model::loss_of(&plus, s, &asked) - model::loss_of(&minus, s, &asked)) / (2.0 * h);
        let off = (analytic - numerical).abs() / numerical.abs();
        println!("{name:>8} {:>7}: GPU {analytic:+.5e}, binary64 {numerical:+.5e}, {off:.2e} apart", group.start);
        assert!(off < 0.1, "{name} at {}: GPU {analytic}, binary64 {numerical}", group.start);
    }
    Ok(())
}

/// How many of the logits at the last position that a training pass over `rows` makes differ in any
/// bit from those of [`Recipe::last_logits`] on a model made anew of the same saved weights, with
/// the windows in another order and in batches of another size; and the largest KL divergence
/// between the two distributions of a window.
fn training_against_scoring(cuda: &Cuda, recipe: &mut Recipe, rows: &[[u32; 4]]) -> Result<(usize, f64)> {
    let windows = rows.len();
    let (mut tokens, mut targets) = (vec![0; 3 * windows], vec![NONE; 3 * windows]);
    for (w, &[a, b, c, q]) in rows.iter().enumerate() {
        (tokens[w], tokens[windows + w], tokens[2 * windows + w]) = (a, b, c);
        targets[2 * windows + w] = q;
    }
    recipe.load(&tokens, &targets, &[1.0 - 1e-7, 1e-2, 0.02f32.sqrt()])?;
    recipe.backward(0)?;
    let trained = recipe.logits_at(windows, 2)?;
    let mut anew = Recipe::new(cuda, recipe.shape, &recipe.weights()?, 512, 1500, 1)?;
    let reversed: Vec<[u32; 3]> = rows.iter().rev().map(|&[a, b, c, _]| [a, b, c]).collect();
    let scored = anew.last_logits(&reversed)?;
    let (mut differ, mut most) = (0, 0f64);
    for (want, got) in trained.chunks(P).zip(scored.chunks(P).rev()) {
        differ += want.iter().zip(got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let logs = |logits: &[f32]| -> Vec<f64> {
            let sum: f64 = logits.iter().map(|&z| f64::from(z).exp()).sum();
            logits.iter().map(|&z| f64::from(z) - sum.ln()).collect()
        };
        let divergence: f64 = logs(want).iter().zip(logs(got)).map(|(p, q)| p.exp() * (p - q)).sum();
        most = most.max(divergence.abs());
    }
    Ok((differ, most))
}

/// What `spectral` reads of saved weights is what training saw: after 50 updates, of every window of
/// the next batch the KL divergence between the training pass and the scoring one is 0.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn scoring_saved_weights_is_the_training_pass() -> Result<()> {
    let cuda = Cuda::new()?;
    let shape = Shape::new(128, 4, 128, 4);
    let (windows, updates) = (2048, 50);
    let rows = Divide::new(3).seen;
    let mut recipe = Recipe::new(&cuda, shape, &data::initial(7, shape), windows, 32, 1)?;
    for update in 0..updates {
        let batch = &rows[update * windows..][..windows];
        let (mut tokens, mut targets) = (vec![0; 3 * windows], vec![NONE; 3 * windows]);
        for (w, &[a, b, c, q]) in batch.iter().enumerate() {
            (tokens[w], tokens[windows + w], tokens[2 * windows + w]) = (a, b, c);
            targets[2 * windows + w] = q;
        }
        recipe.load(&tokens, &targets, &[1.0 - 1e-5, 1e-3, 1.0])?;
        recipe.update(0)?;
    }
    let found = training_against_scoring(&cuda, &mut recipe, &rows[updates * windows..][..windows])?;
    assert_eq!(found, (0, 0.0));
    Ok(())
}
