//! Native TF32 projection products. One warp computes a 16-by-8
//! output tile. Boundary lanes supply zeros to the warp-wide MMA.
use super::{Address, Cuda, Grid, Result};

pub(crate) enum Tf32Gradients {
    Off,
    Ffn,
    All,
}

#[derive(Clone, Copy)]
pub(crate) enum MmaFactors {
    Bf16,
    Tf32,
}

pub(super) struct Tf32Products {
    kernels: kernels::Kernels,
    pub forward: Option<MmaFactors>,
    pub backward_slots: usize,
}

impl Tf32Products {
    pub fn new(cuda: &Cuda, forward: Option<MmaFactors>, backward_slots: usize) -> Result<Self> {
        Ok(Self {
            kernels: kernels::Kernels::load(cuda)?,
            forward,
            backward_slots,
        })
    }

    pub fn multiply(
        &self,
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let grid = Grid {
            blocks: [n.div_ceil(8) as u32, m.div_ceil(16) as u32, 1],
            ..Grid::new(1, 32)
        };
        unsafe {
            self.kernels
                .multiply(grid, out, a, b, m as u32, n as u32, k as u32)?;
        }
        Ok(())
    }
}

#[kernite_macros::kernels]
mod kernels {
    fn factor(value: tf32, base: u64, row: u32, col: u32, rows: u32, cols: u32) {
        let (row_ok, col_ok, valid): (pred, pred, pred);
        setp.lt.u32(row_ok, row, rows);
        setp.lt.u32(col_ok, col, cols);
        and.pred(valid, row_ok, col_ok);
        let x: f32;
        mov.f32(x, 0.0);
        if valid {
            let (index, address): (u32, u64);
            mad.lo.u32(index, row, cols, col);
            mad.wide.u32(address, index, 4, base);
            ld.global.f32(x, [address]);
        }
        cvt.rna.tf32.f32(value, x);
    }

    #[reqntid(32)]
    pub unsafe extern "ptx-kernel" fn multiply(
        dst: *mut f32,
        a: *const f32,
        b: *const f32,
        m: u32,
        n: u32,
        k: u32,
    ) {
        let (lane, group, member, bx, by): (u32, u32, u32, u32, u32);
        mov.u32(lane, tid.x);
        shr.u32(group, lane, 2);
        and.b32(member, lane, 3);
        mov.u32(bx, ctaid.x);
        mov.u32(by, ctaid.y);
        let (row0, row1, bcol, col0, inner): (u32, u32, u32, u32, u32);
        mad.lo.u32(row0, by, 16, group);
        add.u32(row1, row0, 8);
        mad.lo.u32(bcol, bx, 8, group);
        shl.b32(col0, bx, 3);
        mad.lo.u32(col0, member, 2, col0);
        mov.u32(inner, member);
        let sums: [f32; 4];
        for i in 0..4 {
            mov.f32(sums[i], 0.0);
        }
        let start: u32;
        mov.u32(start, 0);
        label(step);
        let (top, bottom, right): (tf32, tf32, tf32);
        factor(top, a, row0, inner, m, k);
        factor(bottom, a, row1, inner, m, k);
        factor(right, b, inner, bcol, k, n);
        mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32(
            (sums[0], sums[1], sums[2], sums[3]),
            (top, bottom),
            (right,),
            (sums[0], sums[1], sums[2], sums[3]),
        );
        add.u32(inner, inner, 4);
        add.u32(start, start, 4);
        let more: pred;
        setp.lt.u32(more, start, k);
        if more {
            bra.uni(step);
        }

        for i in 0..4 {
            let (row, col, index, address): (u32, u32, u32, u64);
            let (row_ok, col_ok, valid): (pred, pred, pred);
            add.u32(row, row0, 8 * (i / 2));
            add.u32(col, col0, i % 2);
            setp.lt.u32(row_ok, row, m);
            setp.lt.u32(col_ok, col, n);
            and.pred(valid, row_ok, col_ok);
            if valid {
                mad.lo.u32(index, row, n, col);
                mad.wide.u32(address, index, 4, dst);
                st.global.f32([address], sums[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an NVIDIA GPU with TF32 Tensor Cores"]
    fn tf32_mma_rounds_both_factors_and_handles_partial_tiles() -> Result<()> {
        let cuda = Cuda::new()?;
        let mma = Tf32Products::new(&cuda, Some(MmaFactors::Tf32), 1)?;
        for (m, n, k) in [(16, 16, 512), (48, 16, 97), (97, 16, 48), (19, 13, 7)] {
            // Small multiples of 1/8 have exactly summable products. Each
            // perturbation changes the FP32 value but rounds back in TF32.
            let left = |i: usize| ((i * 3 % 23) as f32 - 11.0) / 8.0;
            let right = |i: usize| ((i * 7 % 29) as f32 - 14.0) / 8.0;
            let perturb = 1.0 + 1.0 / 4096.0;
            let a = cuda.upload(&(0..m * k).map(|i| left(i) * perturb).collect::<Vec<_>>())?;
            let b = cuda.upload(&(0..k * n).map(|i| right(i) * perturb).collect::<Vec<_>>())?;
            let c = cuda.alloc::<f32>(m * n)?;
            mma.multiply(c.ptr(), a.ptr(), b.ptr(), m, n, k)?;
            let result = c.read()?;
            for row in 0..m {
                for col in 0..n {
                    let expected: f32 =
                        (0..k).map(|i| left(row * k + i) * right(i * n + col)).sum();
                    assert_eq!(
                        result[row * n + col],
                        expected,
                        "row {row}, col {col}, shape {m}x{n}x{k}"
                    );
                }
            }
        }
        Ok(())
    }
}
