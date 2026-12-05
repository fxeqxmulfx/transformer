//! Training-time comparisons for the Quartet backward encoders. All methods
//! decode to FP32 before GEMM, so these timings measure software emulation.
use super::{Address, Cuda, Engine, F, Result, grid, quartet_kernels::kernels};
use crate::data::BATCH;
use kernite_cuda::Grid;
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Rounding {
    Pivot,
    Lane,
    Variance,
    Stratified,
    Eden,
    Nvidia,
    EdenMixed,
}

impl Rounding {
    pub(crate) fn parse(name: &str) -> Result<Self> {
        match name {
            "pivot" => Ok(Self::Pivot),
            "lane" => Ok(Self::Lane),
            "variance" => Ok(Self::Variance),
            "stratified" => Ok(Self::Stratified),
            "eden" => Ok(Self::Eden),
            _ => Err(format!("unknown backward encoder {name}").into()),
        }
    }
}

struct Operand {
    rotated: F,
    peak: F,
    low: F,
    high: F,
    decoded: F,
}

impl Operand {
    fn new(cuda: &Cuda, entries: usize) -> Result<Self> {
        Ok(Self {
            rotated: cuda.alloc(entries)?,
            peak: cuda.alloc(1)?,
            low: cuda.alloc(entries)?,
            high: cuda.alloc(entries)?,
            decoded: cuda.alloc(entries)?,
        })
    }
}

pub(super) struct Quartet {
    kernel: kernels::Kernels,
    mode: Rounding,
    left: Operand,
    right: Operand,
    gram: F,
    transposed: F,
    sequence: Cell<u32>,
    sign_key: Cell<u32>,
    saved: Vec<(F, F)>,
}

impl Quartet {
    pub(super) fn new(cuda: &Cuda, mode: Rounding, widest: usize) -> Result<Self> {
        let dimension = BATCH.max(widest);
        let panels = dimension.div_ceil(128);
        let entries = dimension * panels * 128;
        Ok(Self {
            kernel: kernels::Kernels::load(cuda)?,
            mode,
            left: Operand::new(cuda, entries)?,
            right: Operand::new(cuda, entries)?,
            gram: cuda.alloc(panels * 128 * 128)?,
            transposed: cuda.alloc(entries)?,
            sequence: Cell::new(0),
            sign_key: Cell::new(0),
            saved: Vec::new(),
        })
    }

    pub(super) fn save_forward(
        &mut self,
        cuda: &Cuda,
        width: usize,
        depth: usize,
        hidden: usize,
        vocabulary: usize,
    ) -> Result<()> {
        let mut saved = Vec::with_capacity(2 * depth + 1);
        for _ in 0..depth {
            saved.push((cuda.alloc(BATCH * width)?, cuda.alloc(hidden * width)?));
            saved.push((cuda.alloc(BATCH * hidden)?, cuda.alloc(width * hidden)?));
        }
        saved.push((cuda.alloc(BATCH * width)?, cuda.alloc(vocabulary * width)?));
        self.saved = saved;
        Ok(())
    }

    pub(super) fn saved(&self, slot: usize) -> Option<&(F, F)> {
        self.saved.get(slot).filter(|_| self.active(slot))
    }

    pub(super) fn nvidia(&self) -> bool {
        self.mode == Rounding::Nvidia
    }

    pub(super) fn active(&self, slot: usize) -> bool {
        // The final Down map and tied output head retain high precision.
        !matches!(self.mode, Rounding::Nvidia | Rounding::EdenMixed) || slot + 2 < self.saved.len()
    }

    pub(super) fn forward(
        &self,
        gpu: &Engine,
        saved: &(F, F),
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if self.nvidia() {
            return self.nv_forward(gpu, saved, out, a, b, m, n, k);
        }
        let padded = k.next_multiple_of(16);
        // Preserve both dequantized operands until their two backward products.
        unsafe {
            for (src, len, peak) in [(a, m * k, &self.left.peak), (b, n * k, &self.right.peak)] {
                self.kernel.clear_peak(Grid::new(1, 1), peak.ptr())?;
                self.kernel
                    .abspeak(grid(len), peak.ptr(), src, len as u32)?;
            }
            self.kernel.forward46::<false>(
                grid(m * padded),
                saved.0.ptr(),
                a,
                self.left.peak.ptr(),
                m as u32,
                k as u32,
                padded as u32,
            )?;
            self.kernel.forward46::<true>(
                grid(n * padded),
                saved.1.ptr(),
                b,
                self.right.peak.ptr(),
                n as u32,
                k as u32,
                padded as u32,
            )?;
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

    pub(super) fn reset(&self, seed: u32) {
        self.sign_key.set(seed ^ 0xa511e9b3);
        self.sequence.set(seed.wrapping_mul(0x85ebca6b));
    }

    fn prepare<const RIGHT: bool>(
        &self,
        operand: &Operand,
        src: Address,
        rows: usize,
        k: usize,
        panels: usize,
        rotation: u32,
        key: u32,
    ) -> Result<()> {
        let blocks = (rows * panels) as u32;
        let launch = Grid::new(blocks, 128);
        assert!(rows * panels * 128 <= operand.rotated.len());
        // Each block owns 128 outputs; only an integer maximum is shared across blocks.
        unsafe {
            self.kernel
                .clear_peak(Grid::new(1, 1), operand.peak.ptr())?;
            self.kernel.rotate::<RIGHT>(
                launch,
                operand.rotated.ptr(),
                operand.peak.ptr(),
                src,
                rows as u32,
                k as u32,
                panels as u32,
                rotation,
            )?;
            if matches!(self.mode, Rounding::Variance | Rounding::Stratified) {
                let tail_period = if self.mode == Rounding::Stratified {
                    ((k - 1) % 128 + 1).next_power_of_two() as u32
                } else {
                    128
                };
                self.kernel.variance_round(
                    launch,
                    operand.decoded.ptr(),
                    operand.rotated.ptr(),
                    operand.peak.ptr(),
                    panels as u32,
                    tail_period,
                    key,
                )?;
            } else if matches!(self.mode, Rounding::Eden | Rounding::EdenMixed) {
                self.kernel.encode::<true>(
                    launch,
                    operand.decoded.ptr(),
                    operand.high.ptr(),
                    operand.rotated.ptr(),
                    operand.peak.ptr(),
                    key,
                )?;
            } else {
                self.kernel.encode::<false>(
                    launch,
                    operand.low.ptr(),
                    operand.high.ptr(),
                    operand.rotated.ptr(),
                    operand.peak.ptr(),
                    key,
                )?;
                if self.mode == Rounding::Lane {
                    self.kernel.independent(
                        launch,
                        operand.decoded.ptr(),
                        operand.rotated.ptr(),
                        operand.low.ptr(),
                        operand.high.ptr(),
                        key,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn pivot(
        &self,
        operand: &Operand,
        rows: usize,
        refs: &F,
        ref_rows: usize,
        panels: usize,
        key: u32,
    ) -> Result<()> {
        let count = rows * panels;
        // The Gram has one contiguous 128-by-128 square per contraction panel.
        unsafe {
            self.kernel.gram(
                grid(panels * 128 * 128),
                self.gram.ptr(),
                refs.ptr(),
                ref_rows as u32,
                (panels * 128) as u32,
            )?;
            self.kernel.pivot(
                grid(count),
                operand.decoded.ptr(),
                operand.rotated.ptr(),
                operand.low.ptr(),
                operand.high.ptr(),
                self.gram.ptr(),
                panels as u32,
                count as u32,
                key,
            )?;
        }
        Ok(())
    }

    pub(super) fn multiply(
        &self,
        gpu: &Engine,
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let step = self.sequence.get().wrapping_add(0x9e3779b9);
        self.sequence.set(step);
        let (left_key, right_key) = (step ^ 0x243f6a88, step ^ 0xb7e15162);
        let panels = k.div_ceil(128);
        self.prepare::<false>(&self.left, a, m, k, panels, step, left_key)?;
        self.prepare::<true>(&self.right, b, n, k, panels, step, right_key)?;
        if self.mode == Rounding::Pivot {
            self.pivot(&self.left, m, &self.right.rotated, n, panels, left_key)?;
            self.pivot(&self.right, n, &self.left.decoded, m, panels, right_key)?;
        }
        let padded = panels * 128;
        // Right rows are contraction vectors for the encoder; GEMM reads their transpose.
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
    }
}

mod nvidia;

#[cfg(test)]
mod tests;
