//! The BF16 recipe against the FP32 engine of `engine.rs`, which `tests.rs` checks against
//! binary64, on the same weights, the table and matrices BF16 values: one forward and backward
//! pass, then one update, of several widths, heads, FFNs and depths. BF16 activations move each
//! by up to 2⁻⁸ of itself, so the two agree to a few in a hundred, each weight's block of the
//! gradient as a whole.

use super::{Decayed, NONE, Recipe, Trainer};
use crate::Result;
use crate::data::{self, BOS, Divide, EOS, OVER, PLUS};
use crate::engine::Engine;
use crate::model::{self, Activation, P, Shape};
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
    one_step_of_each(Trainer::Recipe)
}

/// The same of the fused trainer.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn one_step_of_the_fused_trainer_matches_the_fp32_engine() -> Result<()> {
    one_step_of_each(Trainer::Fused)
}

fn one_step_of_each(trainer: Trainer) -> Result<()> {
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
        one_step_of(&cuda, Shape::new(width, heads, ffn, layers), windows, trainer)?;
    }
    Ok(())
}

/// One forward and backward pass and one update of a model of `shape` over `windows` windows.
fn one_step_of(cuda: &Cuda, shape: Shape, windows: usize, trainer: Trainer) -> Result<()> {
    println!("{shape:?}, {windows} windows, the {} trainer", trainer.name());
    let mut weights = data::initial(5, shape);
    weights[..shape.gains()].iter_mut().for_each(|x| *x = value(bf16(*x)));
    // Gains and offsets away from 1 and 0, so that their gradients and LeRoPE's turns are not
    // those of the start alone.
    for (i, x) in weights[shape.gains()..].iter_mut().enumerate() {
        *x += 0.3 * ((i as f32 * 0.7).sin());
    }
    let rows: Vec<_> = Divide::new(3).seen[..windows].to_vec();
    let mut recipe = Recipe::new(cuda, shape, &weights, windows, 8, 1)?.with_trainer(trainer);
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
    let shapes = [(128, 4, 128, 2), (32, 2, 48, 3), (512, 16, 512, 1)];
    let activations = [Activation::Silu, Activation::BoundedSilu];
    for (activation, (width, heads, ffn, layers)) in activations.into_iter().flat_map(|a| shapes.map(|s| (a, s))) {
        let shape = Shape::new(width, heads, ffn, layers).with_activation(activation);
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
    two_runs_of(Trainer::Recipe, Activation::Silu)
}

/// The same of the fused trainer and the bounded SiLU.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn two_runs_of_the_fused_trainer_end_in_the_same_weights() -> Result<()> {
    two_runs_of(Trainer::Fused, Activation::BoundedSilu)
}

/// At the shape of the runs, 2,048 windows of width 128 and 4 blocks, of 2,048 attention blocks a
/// layer, so that the fused trainer's tree is 32 chunks of 64 blocks: its gradient is the recipe's
/// but for the order of its sums. The table's, of the null stream, is the recipe's bit for bit;
/// each matrix's of each block, of the side stream's splits of one block, and the gains' and the
/// offsets', of the tree, are within FP32's rounding of the recipe's, and not all the same.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn the_fused_trainers_gradient_is_the_recipes_but_for_its_sums() -> Result<()> {
    let cuda = Cuda::new()?;
    let shape = Shape::new(128, 4, 128, 4).with_activation(Activation::BoundedSilu);
    let (weights, windows) = (data::initial(9, shape), 2048);
    let (mut tokens, mut targets) = (vec![0; 3 * windows], vec![NONE; 3 * windows]);
    for (w, &[a, b, c, q]) in Divide::new(3).seen[..windows].iter().enumerate() {
        (tokens[w], tokens[windows + w], tokens[2 * windows + w]) = (a, b, c);
        targets[2 * windows + w] = q;
    }
    let gradient = |trainer: Trainer| -> Result<Vec<f32>> {
        let mut recipe = Recipe::new(&cuda, shape, &weights, windows, 32, 1)?.with_trainer(trainer);
        recipe.load(&tokens, &targets, &[1.0 - 1e-7, 1e-2, 0.02f32.sqrt()])?;
        recipe.loss_gradient(0)
    };
    let (recipe, fused) = (gradient(Trainer::Recipe)?, gradient(Trainer::Fused)?);
    let table = 0..shape.tokens * shape.width;
    let differ = table.clone().filter(|&i| recipe[i].to_bits() != fused[i].to_bits()).count();
    println!("{differ} of the table's {} values differ", table.len());
    assert_eq!(differ, 0);
    let (width, ffn) = (shape.width, shape.ffn);
    let mut summed = vec![("gains and offsets", shape.gains()..shape.parameters())];
    for l in 0..shape.layers {
        summed.push(("Q, K and V", shape.q(l)..shape.q(l) + 3 * width * width));
        summed.push(("Out", shape.out(l)..shape.out(l) + width * width));
        summed.push(("Up", shape.up(l)..shape.up(l) + ffn * width));
        summed.push(("Down", shape.down(l)..shape.down(l) + width * ffn));
    }
    let mut most = 0.0f64;
    for (name, range) in summed {
        let distance = apart(&fused[range.clone()], &recipe[range.clone()]);
        println!("{name:>17} {:>7} {distance:.2e}", range.start);
        assert!(distance < 1e-5, "{name} at {}: {distance}", range.start);
        most = most.max(distance);
    }
    assert!(most > 0.0, "the fused trainer's sums are the recipe's");
    Ok(())
}

fn two_runs_of(trainer: Trainer, activation: Activation) -> Result<()> {
    let cuda = Cuda::new()?;
    for (width, heads, ffn, layers, windows) in [(128, 4, 128, 4, 2048), (64, 2, 64, 2, 512), (512, 16, 512, 1, 256)] {
        let shape = Shape::new(width, heads, ffn, layers).with_activation(activation);
        let weights = data::initial(9, shape);
        let rows = &Divide::new(3).seen;
        let run = || -> Result<(Vec<f32>, Vec<f64>)> {
            let mut recipe = Recipe::new(&cuda, shape, &weights, windows, 32, 3)?.with_trainer(trainer);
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
    six_positions_of(Activation::Silu, Trainer::Recipe)
}

/// The same of Capri-Milli v3's bounded SiLU between Up and Down.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn the_bounded_silu_matches_binary64() -> Result<()> {
    six_positions_of(Activation::BoundedSilu, Trainer::Recipe)
}

/// The same of the fused trainer and the bounded SiLU.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn the_fused_trainer_matches_binary64() -> Result<()> {
    six_positions_of(Activation::BoundedSilu, Trainer::Fused)
}

fn six_positions_of(activation: Activation, trainer: Trainer) -> Result<()> {
    let shape = Shape::new(128, 4, 128, 2).window(data::TOKENS, data::OP_POSITIONS).with_activation(activation);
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
    let mut recipe = Recipe::new(&cuda, shape, &weights, windows, 8, 1)?.with_trainer(trainer);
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
    scoring_saved_weights_of(Activation::Silu)
}

/// The same of Capri-Milli v3's bounded SiLU between Up and Down.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn scoring_saved_weights_of_the_bounded_silu_is_the_training_pass() -> Result<()> {
    scoring_saved_weights_of(Activation::BoundedSilu)
}

fn scoring_saved_weights_of(activation: Activation) -> Result<()> {
    let cuda = Cuda::new()?;
    let shape = Shape::new(128, 4, 128, 4).with_activation(activation);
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

/// The scores do not see the scale of the table, Q, K, V, Out and Down, an RMSNorm after each, and
/// see that of Up, though little, as its SiLU is near a ReLU there: of the FP32 engine at random weights of the size that trained ones have, where the
/// RMSNorms' ε is small against the rows, as BF16's rounding alone moves the scores of
/// the recipe by up to a hundredth.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn only_the_scale_of_up_is_seen() -> Result<()> {
    let cuda = Cuda::new()?;
    let shape = Shape::new(128, 4, 128, 4);
    let mut weights = data::initial(5, shape);
    weights[..shape.gains()].iter_mut().for_each(|weight| *weight *= 7.0);
    let rows = Divide::new(3).seen[..512].to_vec();
    let logits = |factor: f32, up: bool| -> Result<Vec<f32>> {
        let mut weights = weights.clone();
        for (at, weight) in weights[..shape.gains()].iter_mut().enumerate() {
            let is_up = (0..shape.layers).any(|l| (shape.up(l)..shape.down(l)).contains(&at));
            if is_up == up {
                *weight *= factor;
            }
        }
        let mut engine = Engine::new(&cuda, shape, &weights, rows.len())?;
        engine.forward(&rows)?;
        engine.read_logits(rows.len())
    };
    let plain = logits(1.0, false)?;
    for factor in [0.5, 2.0, 8.0] {
        let (unseen, seen) = (apart(&logits(factor, false)?, &plain), apart(&logits(factor, true)?, &plain));
        println!("scaled by {factor}: unseen {unseen:.2e}, Up {seen:.2e}");
        assert!(unseen < 1e-3, "{unseen}");
        assert!(seen > 50.0 * unseen, "{seen}");
    }
    Ok(())
}

/// The transposed Jacobian gives the loss's gradient from the loss's own cotangents, and the change of
/// `cotangents · logits` of the FP32 engine along a move of the weights.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn the_transposed_jacobian_is_the_backward_pass() -> Result<()> {
    let cuda = Cuda::new()?;
    let (shape, count) = (Shape::new(128, 4, 128, 2), 512);
    let weights = data::initial(5, shape);
    let rows: Vec<_> = Divide::new(3).seen[..count].to_vec();
    let windows: Vec<[u32; 3]> = rows.iter().map(|&[a, b, c, _]| [a, b, c]).collect();
    let mut recipe = Recipe::new(&cuda, shape, &weights, count, count, 1)?;
    let (mut tokens, mut targets) = (vec![0; 3 * count], vec![NONE; 3 * count]);
    for (w, &[a, b, c, q]) in rows.iter().enumerate() {
        (tokens[w], tokens[count + w], tokens[2 * count + w]) = (a, b, c);
        targets[2 * count + w] = q;
    }
    recipe.load(&tokens, &targets, &[1.0, 0.0, 1.0])?;
    recipe.backward(0)?;
    let want = recipe.gradient()?;
    let logits = recipe.last_logits(&windows)?;
    let mut cotangents = Vec::new();
    for (z, row) in logits.chunks(P).zip(&rows) {
        let top = z.iter().copied().fold(f32::MIN, f32::max);
        let sum: f32 = z.iter().map(|&v| (v - top).exp()).sum();
        let own = row[3] as usize;
        cotangents.extend(z.iter().enumerate().map(|(q, &v)| {
            ((v - top).exp() / sum - f32::from(u8::from(q == own))) / count as f32
        }));
    }
    let off = apart(&recipe.transposed_jacobian(&cotangents)?, &want);
    println!("the loss's own cotangents: {off:.2e}");
    assert!(off < 1e-2, "{off}");
    // A move of every weight by up to 3 thousandths of itself.
    let cotangents: Vec<f32> = (0..count * P).map(|at| ((at % P) as f32 * 0.3).cos() / count as f32).collect();
    let gradient = recipe.transposed_jacobian(&cotangents)?;
    let moved: Vec<f32> = (0..weights.len()).map(|at| 0.003 * weights[at] * (at as f32 * 0.7).sin()).collect();
    let value = |sign: f32| -> Result<f64> {
        let weights: Vec<f32> = weights.iter().zip(&moved).map(|(weight, move_)| weight + sign * move_).collect();
        let mut engine = Engine::new(&cuda, shape, &weights, count)?;
        engine.forward(&rows)?;
        let logits = engine.read_logits(count)?;
        Ok(logits.iter().zip(&cotangents).map(|(&z, &g)| f64::from(z) * f64::from(g)).sum())
    };
    let change = (value(1.0)? - value(-1.0)?) / 2.0;
    let said: f64 = gradient.iter().zip(&moved).map(|(&g, &d)| f64::from(g) * f64::from(d)).sum();
    println!("along a move: {said:.4e} said, {change:.4e} measured");
    assert!((said / change - 1.0).abs() < 0.02, "{said} of {change}");
    Ok(())
}

/// `decay_only` shrinks the weights it names and no others: of an update at a rate of 0, by a shrink
/// of a half.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn the_decay_shrinks_what_it_is_told_to() -> Result<()> {
    let cuda = Cuda::new()?;
    let (shape, count) = (Shape::new(128, 4, 128, 2), 64);
    let weights = data::initial(5, shape);
    let targets = [vec![NONE; 2 * count], vec![3; count]].concat();
    for which in [Decayed::All, Decayed::Unseen, Decayed::Up] {
        let mut recipe = Recipe::new(&cuda, shape, &weights, count, 64, 1)?;
        let before = recipe.weights()?;
        recipe.decay_only(which);
        recipe.load(&vec![5; 3 * count], &targets, &[0.5, 0.0, 1.0])?;
        recipe.update(0)?;
        let (after, low) = (recipe.weights()?, recipe.low_values()?);
        for at in 0..shape.parameters() {
            let up = (0..shape.layers).any(|l| (shape.up(l)..shape.down(l)).contains(&at));
            let shrinks = at < shape.gains()
                && match which {
                    Decayed::All => true,
                    Decayed::Unseen => !up,
                    Decayed::Up => up,
                };
            assert_eq!(after[at], if shrinks { 0.5 } else { 1.0 } * before[at], "{which:?}: weight {at}");
            assert!(at >= shape.gains() || low[at] == value(bf16(after[at])), "{which:?}: BF16 copy {at}");
        }
    }
    Ok(())
}

/// `freeze` holds the weights of its range and no others, whichever weights decay.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn frozen_weights_stay() -> Result<()> {
    let cuda = Cuda::new()?;
    let (shape, count) = (Shape::new(128, 4, 128, 2), 64);
    let weights = data::initial(5, shape);
    let targets = [vec![NONE; 2 * count], vec![3; count]].concat();
    let ranges = [0..shape.q(0), shape.q(0)..shape.up(0), shape.up(0)..shape.q(1), shape.up(1)..shape.gains()];
    // The weights that a model starts from are rounded.
    let first = Recipe::new(&cuda, shape, &weights, count, 64, 1)?.weights()?;
    for (range, which) in ranges.into_iter().flat_map(|range| [(range.clone(), Decayed::All), (range, Decayed::Up)]) {
        let moved = |freeze: bool| -> Result<Vec<f32>> {
            let mut recipe = Recipe::new(&cuda, shape, &weights, count, 64, 1)?;
            recipe.decay_only(which);
            if freeze {
                recipe.freeze(range.clone());
            }
            recipe.load(&vec![5; 3 * count], &targets, &[0.5, 0.1, 1.0])?;
            recipe.update(0)?;
            recipe.weights()
        };
        let (free, held) = (moved(false)?, moved(true)?);
        for at in 0..shape.parameters() {
            let want = if range.contains(&at) { first[at] } else { free[at] };
            assert_eq!(held[at], want, "{range:?}, {which:?}: weight {at}");
        }
    }
    Ok(())
}

/// `update_by` with the loss's own cotangents is `update`, to the rounding of the cotangents, which the
/// device makes of its own logits.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn an_update_by_the_same_loss_is_the_update() -> Result<()> {
    let cuda = Cuda::new()?;
    let (shape, count) = (Shape::new(128, 4, 128, 2), 512);
    let weights = data::initial(5, shape);
    let rows: Vec<_> = Divide::new(3).seen[..count].to_vec();
    let (mut tokens, mut targets) = (vec![0; 3 * count], vec![NONE; 3 * count]);
    for (w, &[a, b, c, q]) in rows.iter().enumerate() {
        (tokens[w], tokens[count + w], tokens[2 * count + w]) = (a, b, c);
        targets[2 * count + w] = q;
    }
    let cotangents = |logits: &[f32]| -> Vec<f32> {
        let of = |(row, &[.., q]): (&[f32], &[u32; 4])| {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|&z| (z - top).exp()).sum();
            let one = |(at, &z): (usize, &f32)| ((z - top).exp() / sum - f32::from(u8::from(at == q as usize))) / count as f32;
            row.iter().enumerate().map(one).collect::<Vec<f32>>()
        };
        logits.chunks(P).zip(&rows).flat_map(of).collect()
    };
    let mut moves = Vec::new();
    for by in [false, true] {
        let mut recipe = Recipe::new(&cuda, shape, &weights, count, 64, 1)?;
        let before = recipe.weights()?;
        // After one update from 0 the first moment is the gradient times a constant.
        recipe.load(&tokens, &targets, &[1.0, 1e-3, 1.0])?;
        if by { recipe.update_by(0, cotangents)? } else { recipe.update(0)? }
        let after = recipe.weights()?;
        assert!(apart(&after, &before) > 1e-4);
        moves.push(recipe.moments()?.0);
    }
    let gap = apart(&moves[1], &moves[0]);
    assert!(gap < 2e-2, "{gap}");
    Ok(())
}

/// A shake is seen by one pass and gone after its step: at a rate of 0 the next pass is that of the model at rest.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn a_shake_lasts_for_one_pass() -> Result<()> {
    let cuda = Cuda::new()?;
    let (shape, count) = (Shape::new(128, 4, 128, 2), 64);
    let mut recipe = Recipe::new(&cuda, shape, &data::initial(5, shape), count, 64, 1)?;
    recipe.load(&vec![5; 3 * count], &vec![NONE; 3 * count], &[1.0, 0.0, 1.0])?;
    let mut seen = Vec::new();
    let mut pass = |recipe: &mut Recipe| {
        recipe.update_by(0, |logits| {
            seen.push(logits.to_vec());
            vec![0.0; logits.len()]
        })
    };
    pass(&mut recipe)?;
    let before = recipe.low_values()?;
    let moves: Vec<f32> = (0..shape.gains()).map(|at| if at % 3 == 0 { 0.1 } else { -0.05 }).collect();
    recipe.shake(&moves)?;
    pass(&mut recipe)?;
    assert_eq!(recipe.low_values()?, before);
    pass(&mut recipe)?;
    assert!(apart(&seen[1], &seen[0]) > 1e-2);
    assert_eq!(seen[2], seen[0]);
    Ok(())
}
