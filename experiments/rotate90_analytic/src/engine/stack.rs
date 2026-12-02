use super::product::ProductStack;
use super::projected::ProjectedStack;
use super::{Arm, Cuda, Engine, F, P, Placement, Result, grid};
use crate::data::BATCH;

struct Block {
    matrix: usize,
    normalized: Option<F>,
    pre: F,
    normalized_pre: Option<F>,
    branch: Option<Branch>,
    output: F,
}

struct Branch {
    activated: F,
    normalized: F,
}

pub(super) enum Stack {
    Relu(ReluStack),
    Product(ProductStack),
    Projected(ProjectedStack),
}

impl Stack {
    pub(super) fn new(cuda: &Cuda, arm: Arm, vocabulary: usize) -> Result<Option<Self>> {
        if !arm.is_stack() {
            Ok(None)
        } else if matches!(arm, Arm::ArgandStack { .. }) {
            Ok(Some(Self::Product(ProductStack::new(
                cuda,
                arm.depth(),
                arm.stack_scale(),
                None,
            )?)))
        } else if let Arm::GatedStack(_, activation) = arm {
            Ok(Some(Self::Product(ProductStack::new(
                cuda,
                arm.depth(),
                arm.stack_scale(),
                Some(activation),
            )?)))
        } else if let Arm::CapriProjectedStack { hidden, mask, .. } = arm {
            Ok(Some(Self::Projected(ProjectedStack::new(
                cuda,
                vocabulary,
                arm.width(),
                arm.depth(),
                hidden,
                arm.stack_scale(),
                mask,
            )?)))
        } else {
            Ok(Some(Self::Relu(ReluStack::new(cuda, arm)?)))
        }
    }

    pub(super) fn output(&self) -> &F {
        match self {
            Self::Relu(stack) => stack.output(),
            Self::Product(stack) => stack.output(),
            Self::Projected(stack) => stack.output(),
        }
    }

    pub(super) fn forward(&self, gpu: &Engine, rows: usize) -> Result<&F> {
        match self {
            Self::Relu(stack) => stack.forward(gpu, rows),
            Self::Product(stack) => stack.forward(gpu, rows),
            Self::Projected(stack) => stack.forward(gpu, rows),
        }
    }

    pub(super) fn backward(&self, gpu: &Engine, grad: &F, rows: usize) -> Result<()> {
        match self {
            Self::Relu(stack) => stack.backward(gpu, grad, rows),
            Self::Product(stack) => stack.backward(gpu, grad, rows),
            Self::Projected(stack) => stack.backward(gpu, grad, rows),
        }
    }
}

pub(super) struct ReluStack {
    layers: Vec<Block>,
    scale: f32,
    normalize_input: bool,
    normalize_skip: bool,
}

impl ReluStack {
    fn new(cuda: &Cuda, arm: Arm) -> Result<Self> {
        let width = arm.width();
        let normalize_input = !arm.uses_raw_ffn_input();
        let normalize_skip = arm.normalizes_sum();
        let channels = || cuda.alloc(BATCH * width);
        let mut layers = Vec::with_capacity(arm.depth());
        for i in 0..arm.depth() {
            layers.push(Block {
                matrix: (P + i * width) * width,
                normalized: (normalize_input || normalize_skip)
                    .then(channels)
                    .transpose()?,
                pre: channels()?,
                normalized_pre: arm
                    .grid_site(Placement::PRE_RELU)
                    .then(channels)
                    .transpose()?,
                branch: if arm.normalizes_ffn_output() {
                    Some(Branch {
                        activated: channels()?,
                        normalized: channels()?,
                    })
                } else {
                    None
                },
                output: channels()?,
            });
        }
        Ok(Self {
            layers,
            scale: arm.stack_scale(),
            normalize_input,
            normalize_skip,
        })
    }

    pub(super) fn output(&self) -> &F {
        &self.layers.last().expect("stack depth is positive").output
    }

    pub(super) fn forward(&self, gpu: &Engine, rows: usize) -> Result<&F> {
        let width = gpu.arm.width();
        let count = rows * width;
        let mut state = &gpu.raw;
        for block in &self.layers {
            if let Some(normalized) = &block.normalized {
                gpu.rms(normalized, state.ptr(), rows)?;
            }
            let (ffn_input, skip) = self.inputs(block, state);
            gpu.forward_mm(
                block.pre.ptr(),
                ffn_input.ptr(),
                gpu.params.at(block.matrix).unwrap(),
                rows,
                width,
                width,
            )?;
            let pre = block.normalized_pre.as_ref().unwrap_or(&block.pre);
            if block.normalized_pre.is_some() {
                gpu.rms(pre, block.pre.ptr(), rows)?;
            }
            if let Some(branch) = &block.branch {
                gpu.activate::<false>(&branch.activated, pre, pre, count)?;
                gpu.rms(&branch.normalized, branch.activated.ptr(), rows)?;
            }
            // All three activation buffers have one complete vector per row.
            unsafe {
                if let Some(branch) = &block.branch {
                    gpu.dense.scaled_residual::<false, false>(
                        grid(count),
                        block.output.ptr(),
                        skip.ptr(),
                        branch.normalized.ptr(),
                        self.scale,
                        count as u32,
                    )?;
                } else {
                    gpu.dense.scaled_residual::<false, true>(
                        grid(count),
                        block.output.ptr(),
                        skip.ptr(),
                        pre.ptr(),
                        self.scale,
                        count as u32,
                    )?;
                }
            }
            state = &block.output;
        }
        Ok(self.output())
    }

    fn inputs<'a>(&self, block: &'a Block, state: &'a F) -> (&'a F, &'a F) {
        let normalized = block.normalized.as_ref().unwrap_or(state);
        (
            if self.normalize_input {
                normalized
            } else {
                state
            },
            if self.normalize_skip {
                normalized
            } else {
                state
            },
        )
    }

    pub(super) fn backward(&self, gpu: &Engine, final_grad: &F, rows: usize) -> Result<()> {
        let width = gpu.arm.width();
        let count = rows * width;
        let mut upstream = final_grad;
        for (i, block) in self.layers.iter().enumerate().rev() {
            let input = if i == 0 {
                &gpu.raw
            } else {
                &self.layers[i - 1].output
            };
            let (ffn_input, _) = self.inputs(block, input);
            let pre = block.normalized_pre.as_ref().unwrap_or(&block.pre);
            if let Some(branch) = &block.branch {
                unsafe {
                    gpu.dense.scaled_residual::<true, false>(
                        grid(count),
                        gpu.dact.ptr(),
                        upstream.ptr(),
                        branch.activated.ptr(),
                        self.scale,
                        count as u32,
                    )?;
                }
                gpu.rms_back(gpu.dact.ptr(), branch.activated.ptr(), &gpu.dact, rows)?;
                gpu.activate::<true>(&gpu.dpre, pre, &gpu.dact, count)?;
            } else {
                unsafe {
                    gpu.dense.scaled_residual::<true, true>(
                        grid(count),
                        gpu.dpre.ptr(),
                        upstream.ptr(),
                        pre.ptr(),
                        self.scale,
                        count as u32,
                    )?;
                }
            }
            if block.normalized_pre.is_some() {
                gpu.rms_back(gpu.dpre.ptr(), block.pre.ptr(), &gpu.dpre, rows)?;
            }
            gpu.mm(
                gpu.gradients.at(block.matrix).unwrap(),
                gpu.transpose(ffn_input.ptr(), rows, width)?,
                gpu.dpre.ptr(),
                width,
                width,
                rows,
            )?;
            gpu.mm(
                gpu.dinput.ptr(),
                gpu.dpre.ptr(),
                gpu.transpose(gpu.params.at(block.matrix).unwrap(), width, width)?,
                rows,
                width,
                width,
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

impl Engine {
    /// Combine the FFN input gradient in dinput with the skip gradient into draw.
    pub(super) fn stack_input_adjoint(
        &self,
        input: &F,
        upstream: &F,
        normalize_input: bool,
        normalize_skip: bool,
        rows: usize,
    ) -> Result<()> {
        let count = rows * self.arm.width();
        match (normalize_input, normalize_skip) {
            (true, true) => {
                self.add(&self.dinput, upstream, &self.dinput, count)?;
                self.rms_back(self.draw.ptr(), input.ptr(), &self.dinput, rows)
            }
            (true, false) => {
                self.rms_back(self.dinput.ptr(), input.ptr(), &self.dinput, rows)?;
                self.add(&self.draw, upstream, &self.dinput, count)
            }
            (false, true) => {
                self.rms_back(self.draw.ptr(), input.ptr(), upstream, rows)?;
                self.add(&self.draw, &self.draw, &self.dinput, count)
            }
            (false, false) => self.add(&self.draw, upstream, &self.dinput, count),
        }
    }
}
