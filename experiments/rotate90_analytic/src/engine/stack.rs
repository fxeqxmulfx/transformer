use super::{Arm, Cuda, Engine, F, P, Result, grid};
use crate::data::BATCH;

const WIDTH: usize = 32;

struct Block {
    matrix: usize,
    normalized: F,
    pre: F,
    output: F,
}

pub(super) struct Stack {
    layers: Vec<Block>,
    scale: f32,
}

impl Stack {
    pub(super) fn new(cuda: &Cuda, arm: Arm) -> Result<Option<Self>> {
        if !arm.is_stack() {
            return Ok(None);
        }
        let mut layers = Vec::with_capacity(arm.depth());
        for i in 0..arm.depth() {
            layers.push(Block {
                matrix: (P + i * WIDTH) * WIDTH,
                normalized: cuda.alloc(BATCH * WIDTH)?,
                pre: cuda.alloc(BATCH * WIDTH)?,
                output: cuda.alloc(BATCH * WIDTH)?,
            });
        }
        Ok(Some(Self {
            layers,
            scale: arm.stack_scale(),
        }))
    }

    pub(super) fn output(&self) -> &F {
        &self.layers.last().expect("stack depth is positive").output
    }

    pub(super) fn forward(&self, gpu: &Engine, rows: usize) -> Result<&F> {
        let count = rows * WIDTH;
        let mut state = &gpu.raw;
        for block in &self.layers {
            gpu.rms(&block.normalized, state.ptr(), rows)?;
            gpu.mm(
                block.pre.ptr(),
                block.normalized.ptr(),
                gpu.params.at(block.matrix).unwrap(),
                rows,
                WIDTH,
                WIDTH,
            )?;
            // All three activation buffers have one complete W32 vector per row.
            unsafe {
                gpu.dense.scaled_residual::<false>(
                    grid(count),
                    block.output.ptr(),
                    state.ptr(),
                    block.pre.ptr(),
                    self.scale,
                    count as u32,
                )?;
            }
            state = &block.output;
        }
        Ok(self.output())
    }

    pub(super) fn backward(&self, gpu: &Engine, final_grad: &F, rows: usize) -> Result<()> {
        let count = rows * WIDTH;
        let mut upstream = final_grad;
        for (i, block) in self.layers.iter().enumerate().rev() {
            let input = if i == 0 {
                &gpu.raw
            } else {
                &self.layers[i - 1].output
            };
            unsafe {
                gpu.dense.scaled_residual::<true>(
                    grid(count),
                    gpu.dpre.ptr(),
                    upstream.ptr(),
                    block.pre.ptr(),
                    self.scale,
                    count as u32,
                )?;
            }
            gpu.mm(
                gpu.gradients.at(block.matrix).unwrap(),
                gpu.transpose(block.normalized.ptr(), rows, WIDTH)?,
                gpu.dpre.ptr(),
                WIDTH,
                WIDTH,
                rows,
            )?;
            gpu.mm(
                gpu.dinput.ptr(),
                gpu.dpre.ptr(),
                gpu.transpose(gpu.params.at(block.matrix).unwrap(), WIDTH, WIDTH)?,
                rows,
                WIDTH,
                WIDTH,
            )?;
            // The rowwise RMS adjoint reads its complete row before overwriting it.
            gpu.rms_back(gpu.dinput.ptr(), input.ptr(), &gpu.dinput, rows)?;
            gpu.add(&gpu.draw, upstream, &gpu.dinput, count)?;
            upstream = &gpu.draw;
        }
        Ok(())
    }
}
