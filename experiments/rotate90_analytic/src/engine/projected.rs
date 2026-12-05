//! capri-mini with a configurable inner ReLU layer and a learned down projection.

use super::{Cuda, Engine, F, Placement, Result, grid};
use crate::data::{BATCH, P, initial_in_vocabulary};
use std::f64::consts::SQRT_2;

#[cfg(test)]
mod tests;

pub(crate) fn parameters(width: usize, depth: usize, hidden: usize) -> usize {
    parameters_in(P, width, depth, hidden)
}

/// The weights of the model with `vocabulary` tokens and classes.
pub(crate) fn parameters_in(vocabulary: usize, width: usize, depth: usize, hidden: usize) -> usize {
    width * (vocabulary + 2 * depth * hidden)
}

/// He normal initialization of `ups` Up matrices and Down in every layer.
pub(crate) fn initial(
    seed: u32,
    width: usize,
    depth: usize,
    hidden: usize,
    ups: usize,
) -> Vec<f32> {
    initial_in(P, seed, width, depth, hidden, ups)
}

/// `initial` with `vocabulary` embedding rows; 97 gives the same weights.
pub(crate) fn initial_in(
    vocabulary: usize,
    seed: u32,
    width: usize,
    depth: usize,
    hidden: usize,
    ups: usize,
) -> Vec<f32> {
    let projection = width * hidden;
    let mut weights = initial_in_vocabulary(
        vocabulary,
        seed,
        width,
        depth,
        (ups + 1) * projection,
        (2.0 / width as f64).sqrt(),
    );
    debug_assert_eq!(
        weights.len(),
        width * (vocabulary + (ups + 1) * depth * hidden)
    );
    let (embedding, blocks) = weights.split_at_mut(vocabulary * width);
    for weight in embedding {
        *weight = (f64::from(*weight) * SQRT_2) as f32;
    }
    let down_scale = (width as f64 / hidden as f64).sqrt();
    for block in blocks.chunks_exact_mut((ups + 1) * projection) {
        for weight in &mut block[ups * projection..] {
            *weight = (f64::from(*weight) * down_scale) as f32;
        }
    }
    weights
}

struct Block {
    up: usize,
    down: usize,
    normalized: Option<F>,
    pre: F,
    activated: F,
    normalized_activation: Option<F>,
    down_output: Option<F>,
    output: F,
}

pub(super) struct ProjectedStack {
    layers: Vec<Block>,
    width: usize,
    hidden: usize,
    scale: f32,
    normalize_input: bool,
    normalize_skip: bool,
    normalize_pre: bool,
    write: F,
    write_grad: F,
    hidden_grad: F,
}

impl ProjectedStack {
    pub(super) fn new(
        cuda: &Cuda,
        vocabulary: usize,
        width: usize,
        depth: usize,
        hidden: usize,
        scale: f32,
        mask: Placement,
    ) -> Result<Self> {
        let projection = width * hidden;
        let normalize_input = mask.has(Placement::FFN_INPUT);
        let normalize_skip = mask.has(Placement::SKIP);
        let residual = || cuda.alloc(BATCH * width);
        let inner = || cuda.alloc(BATCH * hidden);
        let layers = (0..depth)
            .map(|layer| {
                let up = vocabulary * width + layer * 2 * projection;
                Ok(Block {
                    up,
                    down: up + projection,
                    normalized: (normalize_input || normalize_skip)
                        .then(residual)
                        .transpose()?,
                    pre: inner()?,
                    activated: inner()?,
                    normalized_activation: mask.has(Placement::BRANCH).then(inner).transpose()?,
                    down_output: mask
                        .has(Placement::DOWN_OUTPUT)
                        .then(residual)
                        .transpose()?,
                    output: residual()?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            width,
            hidden,
            scale,
            normalize_input,
            normalize_skip,
            normalize_pre: mask.has(Placement::PRE_RELU),
            write: residual()?,
            write_grad: residual()?,
            hidden_grad: inner()?,
        })
    }

    pub(super) fn output(&self) -> &F {
        &self.layers.last().expect("stack depth is positive").output
    }

    // Operands still resident after backpropagating through the first block.
    #[cfg(test)]
    pub(super) fn first_layer_operands<'a>(&'a self, raw: &'a F) -> [(&'a F, &'a F); 2] {
        let block = &self.layers[0];
        [
            (self.ffn_input(block, raw), &self.hidden_grad),
            (
                block
                    .normalized_activation
                    .as_ref()
                    .unwrap_or(&block.activated),
                &self.write_grad,
            ),
        ]
    }

    fn ffn_input<'a>(&self, block: &'a Block, state: &'a F) -> &'a F {
        if self.normalize_input {
            block.normalized.as_ref().unwrap()
        } else {
            state
        }
    }

    pub(super) fn forward(&self, gpu: &Engine, rows: usize) -> Result<&F> {
        let (width, hidden) = (self.width, self.hidden);
        let mut state = &gpu.raw;
        for (layer, block) in self.layers.iter().enumerate() {
            if let Some(normalized) = &block.normalized {
                gpu.rms(normalized, state.ptr(), rows)?;
            }
            let skip = if self.normalize_skip {
                block.normalized.as_ref().unwrap()
            } else {
                state
            };
            gpu.linear(
                2 * layer,
                block.pre.ptr(),
                self.ffn_input(block, state).ptr(),
                gpu.params.at(block.up).unwrap(),
                rows,
                hidden,
                width,
            )?;
            let pre = if self.normalize_pre {
                gpu.norm_kernel::<false>(
                    block.activated.ptr(),
                    block.pre.ptr(),
                    block.pre.ptr(),
                    rows,
                    hidden,
                )?;
                &block.activated
            } else {
                &block.pre
            };
            gpu.activate::<false>(&block.activated, pre, &block.activated, rows * hidden)?;
            let down_input = if let Some(normalized) = &block.normalized_activation {
                gpu.norm_kernel::<false>(
                    normalized.ptr(),
                    block.activated.ptr(),
                    block.activated.ptr(),
                    rows,
                    hidden,
                )?;
                normalized
            } else {
                &block.activated
            };
            gpu.linear(
                2 * layer + 1,
                block.down_output.as_ref().unwrap_or(&self.write).ptr(),
                down_input.ptr(),
                gpu.params.at(block.down).unwrap(),
                rows,
                width,
                hidden,
            )?;
            if let Some(raw) = &block.down_output {
                gpu.rms(&self.write, raw.ptr(), rows)?;
            }
            // One thread for each element of the residual.
            unsafe {
                gpu.dense.scaled_residual::<false, false>(
                    grid(rows * width),
                    block.output.ptr(),
                    skip.ptr(),
                    self.write.ptr(),
                    self.scale,
                    (rows * width) as u32,
                )?;
            }
            state = &block.output;
        }
        Ok(self.output())
    }

    pub(super) fn backward(&self, gpu: &Engine, final_grad: &F, rows: usize) -> Result<()> {
        let (width, hidden) = (self.width, self.hidden);
        let count = rows * width;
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
            if let Some(raw) = &block.down_output {
                gpu.rms_back(self.write_grad.ptr(), raw.ptr(), &self.write_grad, rows)?;
            }
            let down_input = block
                .normalized_activation
                .as_ref()
                .unwrap_or(&block.activated);
            gpu.backward_mm(
                2 * layer + 1,
                true,
                gpu.gradients.at(block.down).unwrap(),
                gpu.transpose(
                    gpu.saved_left(2 * layer + 1, down_input.ptr()),
                    rows,
                    hidden,
                )?,
                self.write_grad.ptr(),
                hidden,
                width,
                rows,
            )?;
            gpu.backward_mm(
                2 * layer + 1,
                false,
                self.hidden_grad.ptr(),
                self.write_grad.ptr(),
                gpu.saved_right(
                    2 * layer + 1,
                    gpu.transpose(gpu.params.at(block.down).unwrap(), hidden, width)?,
                ),
                rows,
                hidden,
                width,
            )?;
            if block.normalized_activation.is_some() {
                gpu.norm_kernel::<true>(
                    self.hidden_grad.ptr(),
                    block.activated.ptr(),
                    self.hidden_grad.ptr(),
                    rows,
                    hidden,
                )?;
            }
            // SiLU needs the preactivation. Micro v1 uses mask 675 (raw Up output).
            gpu.activate::<true>(
                &self.hidden_grad,
                if gpu.micro_silu {
                    &block.pre
                } else {
                    &block.activated
                },
                &self.hidden_grad,
                rows * hidden,
            )?;
            if self.normalize_pre {
                gpu.norm_kernel::<true>(
                    self.hidden_grad.ptr(),
                    block.pre.ptr(),
                    self.hidden_grad.ptr(),
                    rows,
                    hidden,
                )?;
            }
            gpu.backward_mm(
                2 * layer,
                true,
                gpu.gradients.at(block.up).unwrap(),
                gpu.transpose(
                    gpu.saved_left(2 * layer, self.ffn_input(block, input).ptr()),
                    rows,
                    width,
                )?,
                self.hidden_grad.ptr(),
                width,
                hidden,
                rows,
            )?;
            gpu.backward_mm(
                2 * layer,
                false,
                gpu.dinput.ptr(),
                self.hidden_grad.ptr(),
                gpu.saved_right(
                    2 * layer,
                    gpu.transpose(gpu.params.at(block.up).unwrap(), width, hidden)?,
                ),
                rows,
                width,
                hidden,
            )?;
            gpu.stack_input_adjoint(
                input,
                upstream,
                self.normalize_input,
                self.normalize_skip,
                rows,
            )?;
            upstream = &gpu.draw;
        }
        Ok(())
    }
}
