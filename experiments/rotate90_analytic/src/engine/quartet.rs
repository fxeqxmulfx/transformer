//! Four-bit training encoders and decoded or native matrix products.
mod native;
use super::{Address, Cuda, Engine, F, Result, grid, quartet_kernels::kernels};
use crate::data::BATCH;
use kernite_cuda::Grid;
use native::{Native, Packed};
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Coins {
    Word24,
    /// Cyclic 24-bit ranks on repeated Walsh coordinates.
    Stratified24,
    /// Also fit each block scale to the variance of the sum of those copies.
    Fitted24,
    /// Fit just the two readout products and stratify the other projections.
    Head24,
    /// One hash word per eight coordinates, four bits each, highest nibble first.
    Word4x8,
    /// Fit covering scales and stratify midpoint ranks across padded RHT copies.
    Fitted4x8,
    Eager4,
    ThreePlusOne,
    TwoPlusTwo,
    Fixed3,
}

impl Coins {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Word24 => "24",
            Self::Stratified24 => "24-stratified",
            Self::Fitted24 => "24-fitted",
            Self::Head24 => "24-head",
            Self::Word4x8 => "4x8",
            Self::Fitted4x8 => "4x8-fit",
            Self::Eager4 => "4",
            Self::ThreePlusOne => "3+1",
            Self::TwoPlusTwo => "2+2",
            Self::Fixed3 => "3",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Coverage {
    Recipe,
    AllProjections,
    AllWeights,
    /// Original training forward values and NVFP4 in every backward product.
    /// Evaluation uses the same mixed forward casts as Recipe.
    BackwardOnly,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BlockGrid {
    Mxfp4,
    Int4,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Rounding {
    Pivot,
    Lane,
    Variance,
    Stratified,
    Eden,
    Nvidia,
    EdenMixed,
    FourOverSixNvidia,
    Mosaic,
    CapriNvfp4,
    CapriNvfp4Identity,
    CapriBlock { grid: BlockGrid, identity: bool },
}

impl Rounding {
    /// Both handwritten kernels target SM120a. Other devices use decoded
    /// products with the same Capri rounding decisions. Capri NVFP4 draws
    /// four bits per coordinate from one hash word per eight coordinates.
    pub(crate) fn default_nvfp4(self, sm: u32) -> (bool, Coins) {
        match self {
            Self::CapriNvfp4 | Self::CapriNvfp4Identity => (sm == 120, Coins::Word4x8),
            _ => (false, Coins::Word24),
        }
    }

    pub(crate) fn is_capri(self) -> bool {
        matches!(
            self,
            Self::CapriNvfp4 | Self::CapriNvfp4Identity | Self::CapriBlock { .. }
        )
    }

    pub(crate) fn with_rotation(self, identity: bool) -> Result<Self> {
        match self {
            Self::CapriNvfp4 if identity => Ok(Self::CapriNvfp4Identity),
            Self::CapriNvfp4 => Ok(self),
            Self::CapriBlock { grid, .. } => Ok(Self::CapriBlock { grid, identity }),
            _ => Err("--backward-rotation requires a Capri four-bit recipe".into()),
        }
    }

    pub(crate) fn mixed_precision(self) -> bool {
        matches!(
            self,
            Self::Nvidia | Self::EdenMixed | Self::FourOverSixNvidia | Self::Mosaic
        ) || self.is_capri()
    }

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
    low: F,
    high: F,
    decoded: F,
}

impl Operand {
    fn new(cuda: &Cuda, entries: usize, native: bool) -> Result<Self> {
        Ok(Self {
            rotated: cuda.alloc(entries)?,
            low: cuda.alloc(if native { 1 } else { entries })?,
            high: cuda.alloc(if native { 1 } else { entries })?,
            decoded: cuda.alloc(if native { 1 } else { entries })?,
        })
    }
}

pub(super) struct Quartet {
    kernel: kernels::Kernels,
    peaks: F,
    next_peak: Cell<usize>,
    mode: Rounding,
    native: Option<Native>,
    pub(super) coins: Coins,
    pub(super) coverage: Coverage,
    left: Operand,
    right: Operand,
    gram: F,
    transposed: F,
    sequence: Cell<u32>,
    #[cfg(test)]
    remaining_quantized_products: Cell<Option<usize>>,
    sign_key: Cell<u32>,
    saved: Vec<(F, F)>,
}

impl Quartet {
    #[cfg(test)]
    pub(super) fn new(cuda: &Cuda, mode: Rounding, widest: usize) -> Result<Self> {
        Self::with_backend(cuda, mode, widest, false)
    }

    pub(super) fn with_backend(
        cuda: &Cuda,
        mode: Rounding,
        widest: usize,
        native: bool,
    ) -> Result<Self> {
        if native
            && !matches!(
                mode,
                Rounding::Mosaic | Rounding::CapriNvfp4 | Rounding::CapriNvfp4Identity
            )
        {
            return Err("native NVFP4 requires a Mosaic or Capri NVFP4 recipe".into());
        }
        let dimension = BATCH.max(widest);
        let panels = dimension.div_ceil(128);
        let entries = dimension * panels * 128;
        // Both backends consume maxima on the same stream. Clear the next
        // 256 scalars together instead of launching once per operand.
        let peak_slots = if matches!(mode, Rounding::CapriNvfp4 | Rounding::CapriNvfp4Identity) {
            256
        } else {
            1
        };
        Ok(Self {
            kernel: kernels::Kernels::load(cuda)?,
            peaks: cuda.alloc(peak_slots)?,
            next_peak: Cell::new(peak_slots),
            mode,
            coverage: Coverage::Recipe,
            coins: Coins::Word24,
            native: native
                .then(|| Native::new(cuda, entries, widest))
                .transpose()?,
            left: Operand::new(cuda, entries, native)?,
            right: Operand::new(cuda, entries, native)?,
            gram: cuda.alloc(if native { 1 } else { panels * 128 * 128 })?,
            transposed: cuda.alloc(if native { 1 } else { entries })?,
            sequence: Cell::new(0),
            #[cfg(test)]
            remaining_quantized_products: Cell::new(None),
            sign_key: Cell::new(0),
            saved: Vec::new(),
        })
    }

    /// Each reduction and its consumers run in order on the training stream.
    /// Queue the next batch of zeros only after the last consumer of the old batch.
    fn fresh_peak(&self) -> Result<Address> {
        let mut slot = self.next_peak.get();
        if slot == self.peaks.len() {
            unsafe {
                self.kernel
                    .clear_peaks(Grid::new(1, slot as u32), self.peaks.ptr())?;
            }
            slot = 0;
        }
        self.next_peak.set(slot + 1);
        Ok(self.peaks.at(slot).unwrap())
    }

    pub(super) fn enable_conversion(&mut self, cuda: &Cuda) -> Result<()> {
        if !matches!(
            self.mode,
            Rounding::CapriNvfp4 | Rounding::CapriNvfp4Identity
        ) {
            return Err("native E2M1 conversion requires Capri NVFP4 backward".into());
        }
        self.native
            .as_mut()
            .ok_or("native conversion requires packed NVFP4")?
            .enable_conversion(cuda)
    }

    pub(super) fn save_forward(
        &mut self,
        cuda: &Cuda,
        width: usize,
        depth: usize,
        hidden: usize,
        vocabulary: usize,
    ) -> Result<()> {
        let activations = |features| {
            if self.native.is_some() {
                1
            } else {
                BATCH * features
            }
        };
        let mut saved = Vec::with_capacity(2 * depth + 1);
        for _ in 0..depth {
            saved.push((cuda.alloc(activations(width))?, cuda.alloc(hidden * width)?));
            saved.push((
                cuda.alloc(activations(hidden))?,
                cuda.alloc(width * hidden)?,
            ));
        }
        saved.push((
            cuda.alloc(activations(width))?,
            cuda.alloc(vocabulary * width)?,
        ));
        self.saved = saved;
        Ok(())
    }

    pub(super) fn saved(&self, slot: usize) -> Option<&(F, F)> {
        // Evaluation can leave a decoded weight in this slot. The backward-only
        // trainer must read the original weight even immediately after scoring.
        self.saved
            .get(slot)
            .filter(|_| self.coverage != Coverage::BackwardOnly && self.active(slot))
    }

    pub(super) fn nvidia_backward(&self) -> bool {
        matches!(self.mode, Rounding::Nvidia | Rounding::FourOverSixNvidia)
    }

    pub(super) fn raw_wgrad_activation(&self) -> bool {
        self.nvidia_backward() || self.mode == Rounding::Mosaic || self.mode.is_capri()
    }

    pub(super) fn active(&self, slot: usize) -> bool {
        self.coverage != Coverage::Recipe
            || !self.mode.mixed_precision()
            || slot + 2 < self.saved.len()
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
        if self.mode == Rounding::Nvidia {
            return self.nv_forward(gpu, saved, out, a, b, m, n, k);
        }
        self.cast_forward::<true>(
            saved.1.ptr(),
            b,
            self.packed_weight(saved),
            n,
            k,
            true,
        )?;
        self.forward_with_saved_weight(gpu, saved, out, a, m, n, k)
    }

    fn packed_weight(&self, saved: &(F, F)) -> Option<&Packed> {
        self.native.as_ref().map(|backend| {
            if self
                .saved
                .last()
                .is_some_and(|head| std::ptr::eq(head, saved))
            {
                &backend.head
            } else {
                &backend.right
            }
        })
    }

    fn cast_forward<const TRANSPOSE: bool>(
        &self,
        dst: Address,
        src: Address,
        packed: Option<&Packed>,
        rows: usize,
        k: usize,
        keep_decoded: bool,
    ) -> Result<()> {
        if let Rounding::CapriBlock { grid: block, .. } = self.mode {
            let padded = k.next_multiple_of(32);
            unsafe {
                self.kernel.capri_block::<TRANSPOSE, false>(
                    grid(rows * padded),
                    dst,
                    src,
                    rows as u32,
                    k as u32,
                    padded as u32,
                    u32::from(block == BlockGrid::Int4),
                    0,
                )?;
            }
            return Ok(());
        }
        let padded = k.next_multiple_of(if packed.is_some() { 64 } else { 16 });
        let (data, scales, tensor) = Packed::addresses(packed);
        unsafe {
            let peak = self.fresh_peak()?;
            self.kernel
                .abspeak(grid(rows * k), peak, src, (rows * k) as u32)?;
            self.kernel.forward46::<TRANSPOSE>(
                grid(rows * padded),
                dst,
                data,
                scales,
                tensor,
                u32::from(keep_decoded),
                src,
                peak,
                rows as u32,
                k as u32,
                padded as u32,
            )?;
        }
        Ok(())
    }

    /// Cast the normalized vocabulary rows once for both lookup and readout.
    pub(super) fn tied_table(&self, src: Address, rows: usize, width: usize) -> Result<&(F, F)> {
        let head = self
            .saved
            .last()
            .expect("the tied head has a forward cache");
        self.cast_forward::<false>(
            head.1.ptr(),
            src,
            self.packed_weight(head),
            rows,
            width,
            true,
        )?;
        Ok(head)
    }

    pub(super) fn forward_with_saved_weight(
        &self,
        gpu: &Engine,
        saved: &(F, F),
        out: Address,
        a: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.cast_forward::<false>(
            saved.0.ptr(),
            a,
            self.native.as_ref().map(|v| &v.left),
            m,
            k,
            self.native.is_none(),
        )?;
        if let Some(native) = &self.native {
            return native.multiply(out, self.packed_weight(saved).unwrap(), m, n, k);
        }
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

    pub(super) fn reset(&self, seed: u32) {
        self.sign_key.set(seed ^ 0xa511e9b3);
        self.sequence.set(seed.wrapping_mul(0x85ebca6b));
    }

    fn prepare<const RIGHT: bool>(
        &self,
        encoder: Rounding,
        coins: Coins,
        operand: &Operand,
        src: Address,
        rows: usize,
        k: usize,
        panels: usize,
        rotation: u32,
        key: u32,
    ) -> Result<()> {
        let (data, scales, tensor) = Packed::addresses(
            self.native
                .as_ref()
                .map(|v| if RIGHT { &v.right } else { &v.left }),
        );
        let blocks = (rows * panels) as u32;
        // Whole panels and identity rotations have no repeated Walsh entries.
        // Keep the original 24-bit path, including the native conversion kernel.
        let coins = if coins == Coins::Stratified24
            && (encoder != Rounding::CapriNvfp4 || (k - 1) % 128 >= 64)
        {
            Coins::Word24
        } else {
            coins
        };
        let launch = Grid::new(blocks, 128);
        assert!(rows * panels * 128 <= operand.rotated.len());
        // Each block owns 128 outputs; only an integer maximum is shared across blocks.
        unsafe {
            let peak = self.fresh_peak()?;
            let stage = if matches!(
                encoder,
                Rounding::CapriNvfp4Identity | Rounding::CapriBlock { identity: true, .. }
            ) {
                kernels::Kernels::rotate::<RIGHT, false>
            } else {
                kernels::Kernels::rotate::<RIGHT, true>
            };
            stage(
                &self.kernel,
                launch,
                operand.rotated.ptr(),
                peak,
                src,
                rows as u32,
                k as u32,
                panels as u32,
                rotation,
            )?;
            if let Rounding::CapriBlock { grid, .. } = encoder {
                let padded = (panels * 128) as u32;
                self.kernel.capri_block::<false, true>(
                    launch,
                    operand.decoded.ptr(),
                    operand.rotated.ptr(),
                    rows as u32,
                    padded,
                    padded,
                    u32::from(grid == BlockGrid::Int4),
                    key,
                )?;
            } else if encoder == Rounding::Mosaic {
                // Already rotated, padded and contiguous, including the right operand.
                let padded = (panels * 128) as u32;
                self.kernel.forward46::<false>(
                    launch,
                    operand.decoded.ptr(),
                    data,
                    scales,
                    tensor,
                    u32::from(self.native.is_none()),
                    operand.rotated.ptr(),
                    peak,
                    rows as u32,
                    padded,
                    padded,
                )?;
            } else if matches!(
                coins,
                Coins::Fitted4x8 | Coins::Stratified24 | Coins::Fitted24
            ) {
                let conversion = self
                    .native
                    .as_ref()
                    .and_then(|native| native.cover.as_ref());
                let tail_period = if encoder == Rounding::CapriNvfp4 {
                    ((k - 1) % 128 + 1).next_power_of_two().max(8)
                } else {
                    128
                };
                let dst = if conversion.is_some() {
                    operand.rotated.ptr()
                } else {
                    operand.decoded.ptr()
                };
                let encode = match coins {
                    Coins::Fitted4x8 => kernels::Kernels::fitted_4x8,
                    Coins::Stratified24 => kernels::Kernels::stratified_cover::<false>,
                    Coins::Fitted24 => kernels::Kernels::stratified_cover::<true>,
                    _ => unreachable!("only stratified encoders use the tail period"),
                };
                encode(
                    &self.kernel,
                    launch,
                    dst,
                    data,
                    scales,
                    tensor,
                    operand.rotated.ptr(),
                    peak,
                    key,
                    panels as u32,
                    tail_period as u32,
                    u32::from(conversion.is_some()),
                )?;
                if let Some(module) = conversion {
                    let codes = dst.addr();
                    module.launch(
                        2,
                        Grid::new(blocks, 64),
                        &[
                            std::ptr::from_ref(&data).cast(),
                            std::ptr::from_ref(&codes).cast(),
                        ],
                    )?;
                }
            } else if matches!(encoder, Rounding::CapriNvfp4 | Rounding::CapriNvfp4Identity) {
                if let Some(native) = &self.native {
                    let packed = if RIGHT { &native.right } else { &native.left };
                    if native.cover(packed, operand.rotated.ptr(), peak, key, coins, blocks)? {
                        return Ok(());
                    }
                }
                let round = match coins {
                    Coins::Word24 => kernels::Kernels::covering_sr::<false, false, false, false>,
                    Coins::Word4x8 => kernels::Kernels::covering_sr::<false, false, false, true>,
                    Coins::Fitted4x8 | Coins::Fitted24 | Coins::Stratified24 | Coins::Head24 => {
                        unreachable!("handled by stratified encoder")
                    }
                    Coins::Eager4 => kernels::Kernels::covering_sr::<true, false, false, false>,
                    Coins::ThreePlusOne => {
                        kernels::Kernels::covering_sr::<true, true, false, false>
                    }
                    Coins::Fixed3 => kernels::Kernels::covering_sr::<true, false, true, false>,
                    Coins::TwoPlusTwo => kernels::Kernels::covering_sr::<true, true, true, false>,
                };
                round(
                    &self.kernel,
                    launch,
                    operand.decoded.ptr(),
                    data,
                    scales,
                    tensor,
                    operand.rotated.ptr(),
                    peak,
                    key,
                )?;
            } else if matches!(encoder, Rounding::Variance | Rounding::Stratified) {
                let tail_period = if encoder == Rounding::Stratified {
                    ((k - 1) % 128 + 1).next_power_of_two() as u32
                } else {
                    128
                };
                self.kernel.variance_round(
                    launch,
                    operand.decoded.ptr(),
                    operand.rotated.ptr(),
                    peak,
                    panels as u32,
                    tail_period,
                    key,
                )?;
            } else if matches!(encoder, Rounding::Eden | Rounding::EdenMixed) {
                self.kernel.encode::<true>(
                    launch,
                    operand.decoded.ptr(),
                    operand.high.ptr(),
                    data,
                    scales,
                    tensor,
                    operand.rotated.ptr(),
                    peak,
                    key,
                )?;
            } else {
                self.kernel.encode::<false>(
                    launch,
                    operand.low.ptr(),
                    operand.high.ptr(),
                    data,
                    scales,
                    tensor,
                    operand.rotated.ptr(),
                    peak,
                    key,
                )?;
                if encoder == Rounding::Lane {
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
        slot: usize,
        wgrad: bool,
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        // Diagnostics measure the effect on the final gradient by finishing
        // each prefix of quantized products with a deterministic suffix.
        #[cfg(test)]
        if let Some(remaining) = self.remaining_quantized_products.get() {
            assert_eq!(self.coverage, Coverage::BackwardOnly);
            if remaining == 0 {
                return gpu.mm(out, a, b, m, n, k);
            }
            self.remaining_quantized_products.set(Some(remaining - 1));
        }
        let step = self.sequence.get().wrapping_add(0x9e3779b9);
        self.sequence.set(step);
        let (left_mode, right_mode, key) = if self.mode == Rounding::Mosaic {
            // Section 4.1 reuses the corrected-scale rounding pattern; the
            // rotation itself still resamples. One pattern per layer and GEMM.
            let key =
                self.sign_key.get() ^ (slot as u32).wrapping_mul(0x85ebca6b) ^ u32::from(wgrad);
            if wgrad {
                (Rounding::Mosaic, Rounding::Eden, key)
            } else {
                (Rounding::Eden, Rounding::Mosaic, key)
            }
        } else {
            (self.mode, self.mode, step)
        };
        let (left_key, right_key) = (key ^ 0x243f6a88, key ^ 0xb7e15162);
        let panels = k.div_ceil(128);
        let coins = match self.coins {
            Coins::Head24 if slot == 2 * gpu.arm.depth() => Coins::Fitted24,
            Coins::Head24 => Coins::Stratified24,
            other => other,
        };
        self.prepare::<false>(
            left_mode, coins, &self.left, a, m, k, panels, step, left_key,
        )?;
        self.prepare::<true>(
            right_mode,
            coins,
            &self.right,
            b,
            n,
            k,
            panels,
            step,
            right_key,
        )?;
        if self.mode == Rounding::Pivot {
            self.pivot(&self.left, m, &self.right.rotated, n, panels, left_key)?;
            self.pivot(&self.right, n, &self.left.decoded, m, panels, right_key)?;
        }
        let padded = panels * 128;
        if let Some(native) = &self.native {
            return native.multiply(out, &native.right, m, n, padded);
        }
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

#[cfg(test)]
mod dispersion;

#[cfg(test)]
mod word_trials;

#[cfg(test)]
mod backward_only;
