//! W32 capri-mini with a configurable inner ReLU layer and a learned down projection.

use super::{Cuda, Engine, F, Result, grid};
use crate::data::{BATCH, P, initial_with_ffn};
use std::f64::consts::SQRT_2;

#[cfg(test)]
mod tests;

const WIDTH: usize = 32;

pub(crate) fn parameters(depth: usize, hidden: usize) -> usize {
    WIDTH * (P + 2 * depth * hidden)
}

pub(super) fn initial(seed: u32, depth: usize, hidden: usize) -> Vec<f32> {
    let projection = WIDTH * hidden;
    let mut weights = initial_with_ffn(
        seed,
        WIDTH,
        depth,
        2 * projection,
        (2.0 / WIDTH as f64).sqrt(),
    );
    debug_assert_eq!(weights.len(), parameters(depth, hidden));
    let (embedding, blocks) = weights.split_at_mut(P * WIDTH);
    for weight in embedding {
        *weight = (f64::from(*weight) * SQRT_2) as f32;
    }
    let down_scale = (WIDTH as f64 / hidden as f64).sqrt();
    for block in blocks.chunks_exact_mut(2 * projection) {
        for weight in &mut block[projection..] {
            *weight = (f64::from(*weight) * down_scale) as f32;
        }
    }
    weights
}

struct Block {
    up: usize,
    down: usize,
    normalized: F,
    pre: F,
    activated: F,
    output: F,
}

pub(super) struct ProjectedStack {
    layers: Vec<Block>,
    hidden: usize,
    scale: f32,
    write: F,
    write_grad: F,
    hidden_grad: F,
}

impl ProjectedStack {
    pub(super) fn new(cuda: &Cuda, depth: usize, hidden: usize, scale: f32) -> Result<Self> {
        let projection = WIDTH * hidden;
        let layers = (0..depth)
            .map(|layer| {
                let up = P * WIDTH + layer * 2 * projection;
                Ok(Block {
                    up,
                    down: up + projection,
                    normalized: cuda.alloc(BATCH * WIDTH)?,
                    pre: cuda.alloc(BATCH * hidden)?,
                    activated: cuda.alloc(BATCH * hidden)?,
                    output: cuda.alloc(BATCH * WIDTH)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            hidden,
            scale,
            write: cuda.alloc(BATCH * WIDTH)?,
            write_grad: cuda.alloc(BATCH * WIDTH)?,
            hidden_grad: cuda.alloc(BATCH * hidden)?,
        })
    }

    pub(super) fn output(&self) -> &F {
        &self.layers.last().expect("stack depth is positive").output
    }

    pub(super) fn forward(&self, gpu: &Engine, rows: usize) -> Result<&F> {
        let hidden = self.hidden;
        let mut state = &gpu.raw;
        for block in &self.layers {
            gpu.rms(&block.normalized, state.ptr(), rows)?;
            gpu.forward_mm(
                block.pre.ptr(),
                block.normalized.ptr(),
                gpu.params.at(block.up).unwrap(),
                rows,
                hidden,
                WIDTH,
            )?;
            gpu.norm_kernel::<false>(
                block.activated.ptr(),
                block.pre.ptr(),
                block.pre.ptr(),
                rows,
                hidden,
            )?;
            gpu.activate::<false>(
                &block.activated,
                &block.activated,
                &block.activated,
                rows * hidden,
            )?;
            gpu.forward_mm(
                self.write.ptr(),
                block.activated.ptr(),
                gpu.params.at(block.down).unwrap(),
                rows,
                WIDTH,
                hidden,
            )?;
            // One thread for each element of the W32 residual.
            unsafe {
                gpu.dense.scaled_residual::<false, false>(
                    grid(rows * WIDTH),
                    block.output.ptr(),
                    block.normalized.ptr(),
                    self.write.ptr(),
                    self.scale,
                    (rows * WIDTH) as u32,
                )?;
            }
            state = &block.output;
        }
        Ok(self.output())
    }

    pub(super) fn backward(&self, gpu: &Engine, final_grad: &F, rows: usize) -> Result<()> {
        let hidden = self.hidden;
        let count = rows * WIDTH;
        let mut upstream = final_grad;
        for (layer, block) in self.layers.iter().enumerate().rev() {
            let input = if layer == 0 {
                &gpu.raw
            } else {
                &self.layers[layer - 1].output
            };
            unsafe {
                gpu.dense.scaled_residual::<true, false>(
                    grid(count),
                    self.write_grad.ptr(),
                    upstream.ptr(),
                    upstream.ptr(),
                    self.scale,
                    count as u32,
                )?;
            }
            gpu.mm(
                gpu.gradients.at(block.down).unwrap(),
                gpu.transpose(block.activated.ptr(), rows, hidden)?,
                self.write_grad.ptr(),
                hidden,
                WIDTH,
                rows,
            )?;
            gpu.mm(
                self.hidden_grad.ptr(),
                self.write_grad.ptr(),
                gpu.transpose(gpu.params.at(block.down).unwrap(), hidden, WIDTH)?,
                rows,
                hidden,
                WIDTH,
            )?;
            // The positive entries of the saved ReLU output identify the active coordinates.
            gpu.activate::<true>(
                &self.hidden_grad,
                &block.activated,
                &self.hidden_grad,
                rows * hidden,
            )?;
            gpu.norm_kernel::<true>(
                self.hidden_grad.ptr(),
                block.pre.ptr(),
                self.hidden_grad.ptr(),
                rows,
                hidden,
            )?;
            gpu.mm(
                gpu.gradients.at(block.up).unwrap(),
                gpu.transpose(block.normalized.ptr(), rows, WIDTH)?,
                self.hidden_grad.ptr(),
                WIDTH,
                hidden,
                rows,
            )?;
            gpu.mm(
                gpu.dinput.ptr(),
                self.hidden_grad.ptr(),
                gpu.transpose(gpu.params.at(block.up).unwrap(), WIDTH, hidden)?,
                rows,
                WIDTH,
                hidden,
            )?;
            gpu.add(&gpu.dinput, &gpu.dinput, upstream, count)?;
            gpu.rms_back(gpu.draw.ptr(), input.ptr(), &gpu.dinput, rows)?;
            upstream = &gpu.draw;
        }
        Ok(())
    }
}
