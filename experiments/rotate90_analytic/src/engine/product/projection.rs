use super::{Cuda, Engine, F, Result, gpu, grid};

/// A packed complex matrix and the current real expansion used by GEMM.
pub(super) struct Projection {
    offset: usize,
    inputs: usize,
    outputs: usize,
    matrix: F,
}

impl Projection {
    pub fn new(cuda: &Cuda, offset: usize, inputs: usize, outputs: usize) -> Result<Self> {
        Ok(Self {
            offset,
            inputs,
            outputs,
            matrix: cuda.alloc(inputs * outputs)?,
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
        let (inputs, outputs) = (self.inputs / 2, self.outputs / 2);
        // The compact weights contain two scalars per complex entry, and
        // the expansion contains four. Each thread owns both expanded rows.
        unsafe {
            ops.projection::<false>(
                grid(inputs * outputs),
                self.matrix.ptr(),
                gpu.params.at(self.offset).unwrap(),
                inputs as u32,
                outputs as u32,
            )?;
        }
        gpu.mm(
            dst.ptr(),
            src.ptr(),
            self.matrix.ptr(),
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
        gpu.mm(
            matrix_grad.ptr(),
            gpu.transpose(src.ptr(), rows, self.inputs)?,
            upstream.ptr(),
            self.inputs,
            self.outputs,
            rows,
        )?;
        let (inputs, outputs) = (self.inputs / 2, self.outputs / 2);
        // Each thread reduces exactly the four expanded entries of one parameter pair.
        unsafe {
            ops.projection::<true>(
                grid(inputs * outputs),
                gpu.gradients.at(self.offset).unwrap(),
                matrix_grad.ptr(),
                inputs as u32,
                outputs as u32,
            )?;
        }
        gpu.mm(
            grad.ptr(),
            upstream.ptr(),
            gpu.transpose(self.matrix.ptr(), self.inputs, self.outputs)?,
            rows,
            self.inputs,
            self.outputs,
        )
    }
}
