//! Section 4 and Appendix B of arXiv:2509.25149v2, decoded before GEMM.
use super::*;

impl Quartet {
    pub(super) fn nv_quantize<const TRANSPOSE: bool, const ROTATE: bool, const TILE: bool, const SR: bool>(
        &self,
        operand: &Operand,
        src: Address,
        dst: Address,
        rows: usize,
        cols: usize,
        out_cols: usize,
        key: u32,
    ) -> Result<()> {
        let padded = cols.next_multiple_of(16);
        let size = rows * padded;
        assert!(out_cols <= padded && size <= operand.rotated.len());
        unsafe {
            self.kernel.nv_stage::<TRANSPOSE, ROTATE>(
                grid(size),
                operand.rotated.ptr(),
                src,
                rows as u32,
                cols as u32,
                padded as u32,
                self.sign_key.get(),
            )?;
            self.kernel
                .clear_peak(Grid::new(1, 1), operand.peak.ptr())?;
            self.kernel.abspeak(
                grid(size),
                operand.peak.ptr(),
                operand.rotated.ptr(),
                size as u32,
            )?;
            self.kernel.nv_quant::<TILE, SR>(
                grid(size),
                dst,
                operand.rotated.ptr(),
                operand.peak.ptr(),
                rows as u32,
                padded as u32,
                out_cols as u32,
                key,
            )?;
        }
        Ok(())
    }

    pub(super) fn nv_forward(
        &self,
        gpu: &Engine,
        saved: &(F, F),
        out: Address,
        a: Address,
        w: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.nv_quantize::<false, false, false, false>(&self.left, a, saved.0.ptr(), m, k, k, 0)?;
        self.nv_quantize::<true, false, true, false>(&self.right, w, saved.1.ptr(), n, k, k, 0)?;
        unsafe {
            gpu.ops.transpose(
                grid(n * k),
                self.transposed.ptr(),
                saved.1.ptr(),
                n as u32,
                k as u32,
            )?;
        }
        gpu.mm(out, saved.0.ptr(), self.transposed.ptr(), m, n, k)
    }

    pub(in super::super) fn nv_backward(
        &self,
        gpu: &Engine,
        wgrad: bool,
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let key = self.sequence.get().wrapping_add(0x9e3779b9);
        self.sequence.set(key);
        if wgrad {
            // a is the raw transposed forward activation. b is the output gradient.
            let padded = k.next_multiple_of(16);
            self.nv_quantize::<false, true, false, false>(
                &self.left,
                a,
                self.left.decoded.ptr(),
                m,
                k,
                padded,
                0,
            )?;
            self.nv_quantize::<true, true, false, true>(
                &self.right,
                b,
                self.right.decoded.ptr(),
                n,
                k,
                padded,
                key,
            )?;
            unsafe {
                gpu.ops.transpose(
                    grid(n * padded),
                    self.transposed.ptr(),
                    self.right.decoded.ptr(),
                    n as u32,
                    padded as u32,
                )?;
            }
            gpu.mm(
                out,
                self.left.decoded.ptr(),
                self.transposed.ptr(),
                m,
                n,
                padded,
            )
        } else {
            // b is the very same decoded weight used during Fprop.
            self.nv_quantize::<false, false, false, true>(
                &self.left,
                a,
                self.left.decoded.ptr(),
                m,
                k,
                k,
                key,
            )?;
            gpu.mm(out, self.left.decoded.ptr(), b, m, n, k)
        }
    }
}
