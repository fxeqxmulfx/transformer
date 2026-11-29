use super::{Cuda, Engine, F, Result, gpu, grid};

/// A dense projection with a real expansion for packed complex weights.
pub(super) struct Projection {
    offset: usize,
    inputs: usize,
    outputs: usize,
    matrix: Option<F>,
}

impl Projection {
    pub fn new(
        cuda: &Cuda,
        offset: usize,
        inputs: usize,
        outputs: usize,
        complex: bool,
    ) -> Result<Self> {
        Ok(Self {
            offset,
            inputs,
            outputs,
            matrix: complex.then(|| cuda.alloc(inputs * outputs)).transpose()?,
        })
    }

    pub fn forward(
        &self,
        gpu: &Engine,
        ops: &gpu::Kernels,
        rows: usize,
        src: &F,
        dst: &F,
    ) -> Result<()> {
        let weights = gpu.params.at(self.offset).unwrap();
        if let Some(matrix) = &self.matrix {
            let (inputs, outputs) = (self.inputs / 2, self.outputs / 2);
            // Each thread expands the two compact parameters into both real rows.
            unsafe {
                ops.projection::<false>(
                    grid(inputs * outputs),
                    matrix.ptr(),
                    weights,
                    inputs as u32,
                    outputs as u32,
                )?;
            }
        }
        gpu.mm(
            dst.ptr(),
            src.ptr(),
            self.matrix.as_ref().map_or(weights, F::ptr),
            rows,
            self.outputs,
            self.inputs,
        )
    }

    pub fn backward(
        &self,
        gpu: &Engine,
        ops: &gpu::Kernels,
        matrix_grad: &F,
        rows: usize,
        (src, upstream, grad): (&F, &F, &F),
    ) -> Result<()> {
        let weight_grad = gpu.gradients.at(self.offset).unwrap();
        let expanded_grad = if self.matrix.is_some() {
            matrix_grad.ptr()
        } else {
            weight_grad
        };
        gpu.mm(
            expanded_grad,
            gpu.transpose(src.ptr(), rows, self.inputs)?,
            upstream.ptr(),
            self.inputs,
            self.outputs,
            rows,
        )?;
        let weights = if let Some(matrix) = &self.matrix {
            let (inputs, outputs) = (self.inputs / 2, self.outputs / 2);
            // Each thread folds four gradient entries into one pair.
            unsafe {
                ops.projection::<true>(
                    grid(inputs * outputs),
                    weight_grad,
                    expanded_grad,
                    inputs as u32,
                    outputs as u32,
                )?;
            }
            matrix.ptr()
        } else {
            gpu.params.at(self.offset).unwrap()
        };
        gpu.mm(
            grad.ptr(),
            upstream.ptr(),
            gpu.transpose(weights, self.inputs, self.outputs)?,
            rows,
            self.inputs,
            self.outputs,
        )
    }
}
