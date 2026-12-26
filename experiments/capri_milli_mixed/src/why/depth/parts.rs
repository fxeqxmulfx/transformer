//! Parts of a network taken out. A part whose weights are all 0 stays there under AdamW: its units and heads give 0, so
//! no gradient reaches the weights that read them, and what they are read by gets none as its input is 0. So the choice of
//! the first weights is enough to train a network without the part, in the shape and by the kernels of the whole one.

use crate::Result;
use crate::model::Shape;

/// What to take out, blocks counted from 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    /// `attention:K`: Q, K, V and Out of block `K` at 0.
    Attention(usize),
    /// `feed-forward:K`: Up and Down of block `K` at 0.
    FeedForward(usize),
    /// `units:N`: all but the first `N` units of every feed-forward layer at 0.
    Units(usize),
    /// `heads:N`: all but the first `N` heads of every block at 0.
    Heads(usize),
    /// `drop:K`: a network without block `K`, one block shorter, its `γ` that of the shorter network.
    Drop(usize),
}

/// The parts that `text` names, with commas between them.
pub fn named(text: &str) -> Result<Vec<Part>> {
    let part = |word: &str| -> Result<Part> {
        let (name, number) =
            word.split_once(':').ok_or(format!("{word} is no part: attention:K, feed-forward:K, ..."))?;
        let number = number.parse()?;
        match name {
            "attention" => Ok(Part::Attention(number)),
            "feed-forward" => Ok(Part::FeedForward(number)),
            "units" => Ok(Part::Units(number)),
            "heads" => Ok(Part::Heads(number)),
            "drop" => Ok(Part::Drop(number)),
            other => Err(format!("no part {other}").into()),
        }
    };
    text.split(',').map(part).collect()
}

/// Which weights of `shape` the parts hold at 0; [`Part::Drop`] holds none.
pub fn empty(shape: Shape, parts: &[Part]) -> Result<Vec<bool>> {
    let mut empty = vec![false; shape.parameters()];
    let (width, ffn, layers) = (shape.width, shape.ffn, shape.layers);
    // Of the matrix of `outputs × inputs` at `at`, the outputs from `first` on, or the inputs.
    let outputs = |empty: &mut [bool], at: usize, outputs: usize, inputs: usize, first: usize| {
        empty[at + first * inputs..at + outputs * inputs].fill(true);
    };
    let inputs = |empty: &mut [bool], at: usize, outputs: usize, inputs: usize, first: usize| {
        (0..outputs).for_each(|output| empty[at + output * inputs + first..at + (output + 1) * inputs].fill(true));
    };
    for &part in parts {
        let block = |number: usize| -> Result<usize> {
            if (1..=layers).contains(&number) {
                Ok(number - 1)
            } else {
                Err(format!("no block {number} of {layers}").into())
            }
        };
        match part {
            Part::Attention(number) => {
                let block = block(number)?;
                empty[shape.q(block)..shape.up(block)].fill(true);
            }
            Part::FeedForward(number) => {
                let block = block(number)?;
                empty[shape.up(block)..shape.q(block + 1)].fill(true);
            }
            Part::Units(kept) => {
                for block in 0..layers {
                    outputs(&mut empty, shape.up(block), ffn, width, kept.min(ffn));
                    inputs(&mut empty, shape.down(block), width, ffn, kept.min(ffn));
                }
            }
            Part::Heads(kept) => {
                let first = (kept * shape.head()).min(width);
                for block in 0..layers {
                    for matrix in [shape.q(block), shape.k(block), shape.v(block)] {
                        outputs(&mut empty, matrix, width, width, first);
                    }
                    inputs(&mut empty, shape.out(block), width, width, first);
                }
            }
            Part::Drop(number) => {
                block(number)?;
            }
        }
    }
    Ok(empty)
}

/// `weights` of `shape` without `parts`: those at 0 first, by the blocks of `shape`, then the blocks that are dropped.
pub fn cut(weights: &[f32], shape: Shape, parts: &[Part]) -> Result<(Vec<f32>, Shape)> {
    let empty = empty(shape, parts)?;
    let held: Vec<f32> = weights.iter().zip(&empty).map(|(&weight, &empty)| if empty { 0.0 } else { weight }).collect();
    let kept: Vec<usize> = (0..shape.layers).filter(|&block| !parts.contains(&Part::Drop(block + 1))).collect();
    let mut shorter = held[..shape.q(0)].to_vec();
    kept.iter().for_each(|&block| shorter.extend(&held[shape.q(block)..shape.q(block + 1)]));
    let gains = |block: usize| shape.gains() + block * shape.heads;
    kept.iter().for_each(|&block| shorter.extend(&held[gains(block)..gains(block + 1)]));
    shorter.extend(&held[shape.offsets()..]);
    let shape = Shape { layers: kept.len(), ..shape }.check()?;
    Ok((shorter, shape))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;
    use crate::model;

    const WINDOW: [u32; 3] = [5, 7, 11];

    fn state(weights: &[f32], shape: Shape, write: usize) -> Vec<f64> {
        let weights: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        model::trace(&weights, shape, &WINDOW).states[write][2].clone()
    }

    /// Each part takes out its own write and nothing before it, and a network without the last units or heads does not
    /// see their weights.
    #[test]
    fn a_part_takes_out_its_write() {
        let shape = Shape::new(32, 2, 48, 3);
        let whole = data::initial(1, shape);
        for (name, write) in [("attention:2", 3), ("feed-forward:2", 4)] {
            let (weights, same) = cut(&whole, shape, &named(name).unwrap()).unwrap();
            assert_eq!(same, shape);
            assert_eq!(state(&weights, shape, write - 1), state(&whole, shape, write - 1), "{name}");
            assert_eq!(state(&weights, shape, write), state(&weights, shape, write - 1), "{name}");
            assert_ne!(state(&whole, shape, write), state(&whole, shape, write - 1), "{name}");
        }
        // Units: the write is that of the first 20 columns of Down alone.
        let (weights, _) = cut(&whole, shape, &named("units:20").unwrap()).unwrap();
        let double: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        let trace = model::trace(&double, shape, &WINDOW);
        assert!(trace.units[0][2][..20].iter().all(|&unit| unit != 0.0));
        assert!(trace.units[0][2][20..].iter().all(|&unit| unit == 0.0));
        let held = weights.iter().filter(|&&weight| weight == 0.0).count();
        assert_eq!(held, 3 * 2 * 28 * 32 + shape.bands());
        // One head of two: half of Q, K, V and Out.
        let (weights, _) = cut(&whole, shape, &named("heads:1").unwrap()).unwrap();
        assert_eq!(weights.iter().filter(|&&weight| weight == 0.0).count(), 3 * 4 * 32 * 16 + shape.bands());
    }

    /// A network without block 2 has the weights of blocks 1 and 3, their gains and the offsets.
    #[test]
    fn a_dropped_block_leaves_the_others() {
        let shape = Shape::new(32, 2, 48, 3);
        let mut whole = data::initial(1, shape);
        (0..6).for_each(|gain| whole[shape.gains() + gain] = gain as f32);
        let (weights, shorter) = cut(&whole, shape, &named("drop:2").unwrap()).unwrap();
        assert_eq!(shorter, Shape::new(32, 2, 48, 2));
        assert_eq!(weights.len(), shorter.parameters());
        assert_eq!(weights[..shorter.q(1)], whole[..shape.q(1)]);
        assert_eq!(weights[shorter.q(1)..shorter.gains()], whole[shape.q(2)..shape.gains()]);
        assert_eq!(weights[shorter.gains()..shorter.offsets()], [0.0, 1.0, 4.0, 5.0]);
        assert!(cut(&whole, shape, &named("drop:4").unwrap()).is_err());
    }
}
