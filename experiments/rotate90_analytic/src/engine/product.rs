//! Two-factor FFNs on the Rotate90 residual path. Argand uses packed
//! complex weights. The activation sweep uses real GLU projections with
//! the same parameter budget. RMSNorm acts separately on each factor.

use super::{Cuda, Engine, F, P, Result, grid, warps};
use crate::activations::Activation;
use crate::data::{BATCH, initial_with_ffn};
use crate::stacks::gpu as activation_gpu;

mod kernels;
mod projection;
#[cfg(test)]
mod stress;
#[cfg(test)]
mod tests;
use kernels::kernels as gpu;
use projection::Projection;

const WIDTH: usize = 32;
const HIDDEN: usize = 22;
const GATED_HIDDEN: usize = HIDDEN / 2;
const PARAMETERS_PER_PROJECTION: usize = WIDTH * HIDDEN / 2;
const PARAMETERS_PER_BLOCK: usize = 3 * PARAMETERS_PER_PROJECTION;

pub(super) fn initial(seed: u32, depth: usize) -> Vec<f32> {
    initial_with_ffn(seed, WIDTH, depth, PARAMETERS_PER_BLOCK, 0.02)
}

pub(super) fn initial_gate(seed: u32, depth: usize) -> Vec<f32> {
    initial_with_ffn(
        seed,
        WIDTH,
        depth,
        PARAMETERS_PER_BLOCK,
        (2.0 / WIDTH as f64).sqrt(),
    )
}

struct Block {
    gate: Projection,
    up: Projection,
    down: Projection,
    normalized: F,
    raw_gate: F,
    raw_up: F,
    norm_gate: F,
    norm_up: F,
    product: F,
    output: F,
}

pub(super) struct ProductStack {
    layers: Vec<Block>,
    kernels: gpu::Kernels,
    gate: Option<(Activation, activation_gpu::Kernels)>,
    scale: f32,
    write: F,
    product_grad: F,
    gate_grad: F,
    up_grad: F,
    input_grad_from_up: F,
    matrix_grad: F,
}

impl ProductStack {
    pub(super) fn new(
        cuda: &Cuda,
        depth: usize,
        scale: f32,
        activation: Option<Activation>,
    ) -> Result<Self> {
        let complex = activation.is_none();
        let hidden_width = if complex { HIDDEN } else { GATED_HIDDEN };
        let channels = || cuda.alloc(BATCH * WIDTH);
        let hidden = || cuda.alloc(BATCH * hidden_width);
        let layers = (0..depth)
            .map(|layer| {
                let offset = P * WIDTH + layer * PARAMETERS_PER_BLOCK;
                Ok(Block {
                    gate: Projection::new(cuda, offset, WIDTH, hidden_width, complex)?,
                    up: Projection::new(
                        cuda,
                        offset + PARAMETERS_PER_PROJECTION,
                        WIDTH,
                        hidden_width,
                        complex,
                    )?,
                    down: Projection::new(
                        cuda,
                        offset + 2 * PARAMETERS_PER_PROJECTION,
                        hidden_width,
                        WIDTH,
                        complex,
                    )?,
                    normalized: channels()?,
                    raw_gate: hidden()?,
                    raw_up: hidden()?,
                    norm_gate: hidden()?,
                    norm_up: hidden()?,
                    product: hidden()?,
                    output: channels()?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            kernels: gpu::Kernels::load(cuda)?,
            gate: match activation {
                Some(kind) => Some((kind, activation_gpu::Kernels::load(cuda)?)),
                None => None,
            },
            scale,
            write: channels()?,
            product_grad: hidden()?,
            gate_grad: hidden()?,
            up_grad: hidden()?,
            input_grad_from_up: channels()?,
            matrix_grad: cuda.alloc(WIDTH * HIDDEN)?,
        })
    }

    pub(super) fn output(&self) -> &F {
        &self.layers.last().expect("stack depth is positive").output
    }

    fn factor_norm<const BACK: bool>(
        &self,
        gpu: &Engine,
        dst: &F,
        src: &F,
        grad: &F,
        rows: usize,
    ) -> Result<()> {
        // Each warp normalizes one full projected row.
        unsafe {
            if self.gate.is_some() {
                gpu.dense.norm::<GATED_HIDDEN, BACK>(
                    warps(rows),
                    dst.ptr(),
                    src.ptr(),
                    grad.ptr(),
                    rows as u32,
                    gpu.rms_epsilon,
                )?;
            } else {
                gpu.dense.norm::<HIDDEN, BACK>(
                    warps(rows),
                    dst.ptr(),
                    src.ptr(),
                    grad.ptr(),
                    rows as u32,
                    gpu.rms_epsilon,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn forward(&self, gpu: &Engine, rows: usize) -> Result<&F> {
        let pairs = rows * (HIDDEN / 2);
        let count = rows * WIDTH;
        let mut state = &gpu.raw;
        for block in &self.layers {
            gpu.rms(&block.normalized, state.ptr(), rows)?;
            block
                .gate
                .forward(gpu, &self.kernels, rows, &block.normalized, &block.raw_gate)?;
            block
                .up
                .forward(gpu, &self.kernels, rows, &block.normalized, &block.raw_up)?;
            self.factor_norm::<false>(
                gpu,
                &block.norm_gate,
                &block.raw_gate,
                &block.raw_gate,
                rows,
            )?;
            self.factor_norm::<false>(gpu, &block.norm_up, &block.raw_up, &block.raw_up, rows)?;
            // Each thread writes one channel of the product.
            unsafe {
                if let Some((kind, device)) = &self.gate {
                    device.gate::<false>(
                        grid(pairs),
                        block.product.ptr(),
                        self.up_grad.ptr(),
                        block.norm_gate.ptr(),
                        block.norm_up.ptr(),
                        self.product_grad.ptr(),
                        pairs as u32,
                        kind.0,
                    )?;
                } else {
                    self.kernels.multiply(
                        grid(pairs),
                        block.product.ptr(),
                        block.norm_gate.ptr(),
                        block.norm_up.ptr(),
                        pairs as u32,
                    )?;
                }
            }
            block
                .down
                .forward(gpu, &self.kernels, rows, &block.product, &self.write)?;
            // Skip and write both cover the full W32 state.
            unsafe {
                gpu.dense.scaled_residual::<false, false>(
                    grid(count),
                    block.output.ptr(),
                    block.normalized.ptr(),
                    self.write.ptr(),
                    self.scale,
                    count as u32,
                )?;
            }
            state = &block.output;
        }
        Ok(self.output())
    }

    pub(super) fn backward(&self, gpu: &Engine, grad: &F, rows: usize) -> Result<()> {
        let pairs = rows * (HIDDEN / 2);
        let count = rows * WIDTH;
        let mut upstream = grad;
        for (layer, block) in self.layers.iter().enumerate().rev() {
            let input = if layer == 0 {
                &gpu.raw
            } else {
                &self.layers[layer - 1].output
            };
            // The branch derivative of the linear residual write is just its scale.
            unsafe {
                gpu.dense.scaled_residual::<true, false>(
                    grid(count),
                    gpu.dact.ptr(),
                    upstream.ptr(),
                    upstream.ptr(),
                    self.scale,
                    count as u32,
                )?;
            }
            block.down.backward(
                gpu,
                &self.kernels,
                &self.matrix_grad,
                rows,
                (&block.product, &gpu.dact, &self.product_grad),
            )?;
            // These derivatives have one disjoint destination per factor.
            unsafe {
                if let Some((kind, device)) = &self.gate {
                    device.gate::<true>(
                        grid(pairs),
                        self.gate_grad.ptr(),
                        self.up_grad.ptr(),
                        block.norm_gate.ptr(),
                        block.norm_up.ptr(),
                        self.product_grad.ptr(),
                        pairs as u32,
                        kind.0,
                    )?;
                } else {
                    self.kernels.multiply_backward(
                        grid(pairs),
                        self.gate_grad.ptr(),
                        self.up_grad.ptr(),
                        block.norm_gate.ptr(),
                        block.norm_up.ptr(),
                        self.product_grad.ptr(),
                        pairs as u32,
                    )?;
                }
            }
            self.factor_norm::<true>(gpu, &self.gate_grad, &block.raw_gate, &self.gate_grad, rows)?;
            self.factor_norm::<true>(gpu, &self.up_grad, &block.raw_up, &self.up_grad, rows)?;
            block.gate.backward(
                gpu,
                &self.kernels,
                &self.matrix_grad,
                rows,
                (&block.normalized, &self.gate_grad, &gpu.dinput),
            )?;
            block.up.backward(
                gpu,
                &self.kernels,
                &self.matrix_grad,
                rows,
                (&block.normalized, &self.up_grad, &self.input_grad_from_up),
            )?;
            // All three gradients now refer to the same normalized input.
            gpu.add(&gpu.dinput, &gpu.dinput, &self.input_grad_from_up, count)?;
            gpu.add(&gpu.dinput, &gpu.dinput, upstream, count)?;
            gpu.rms_back(gpu.draw.ptr(), input.ptr(), &gpu.dinput, rows)?;
            upstream = &gpu.draw;
        }
        Ok(())
    }
}
