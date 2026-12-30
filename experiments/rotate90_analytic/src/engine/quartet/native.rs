//! Native SM120a NVFP4 products. Each row contains a whole number of
//! 64-element MMA fragments, with one E4M3 scale per 16 packed elements.
use super::{Address, Cuda, F, Grid, Result};
use kernite_cuda::{Buffer, Module};
use std::ptr::from_ref;

pub(super) struct Packed {
    pub(super) codes: Buffer<u8>,
    pub(super) scales: Buffer<u8>,
    pub(super) tensor: F,
}

impl Packed {
    fn new(cuda: &Cuda, entries: usize) -> Result<Self> {
        Ok(Self {
            codes: cuda.alloc(entries / 2)?,
            scales: cuda.alloc(entries / 16)?,
            tensor: cuda.alloc(1)?,
        })
    }

    pub(super) fn addresses(packed: Option<&Self>) -> (u64, u64, u64) {
        packed.map_or((0, 0, 0), |p| {
            (
                p.codes.ptr().addr(),
                p.scales.ptr().addr(),
                p.tensor.ptr().addr(),
            )
        })
    }
}

pub(super) struct Native {
    module: Module,
    pub(super) cover: Option<Module>,
    pub(super) left: Packed,
    pub(super) right: Packed,
    // The tied table is cast before the stack and consumed after its last block.
    pub(super) head: Packed,
}

impl Native {
    pub(super) fn new(cuda: &Cuda, entries: usize, widest: usize) -> Result<Self> {
        Ok(Self {
            module: Module::load(cuda, include_str!("native_mma.ptx"), &["packed_mm"], &[])?,
            cover: None,
            left: Packed::new(cuda, entries)?,
            right: Packed::new(cuda, entries)?,
            head: Packed::new(cuda, widest * widest.next_multiple_of(64))?,
        })
    }

    pub(super) fn enable_conversion(&mut self, cuda: &Cuda) -> Result<()> {
        self.cover = Some(Module::load(
            cuda,
            include_str!("native_cover.ptx"),
            &["cover_pack", "cover_pack8", "pack_chosen_pairs"],
            &[],
        )?);
        Ok(())
    }

    pub(super) fn cover(
        &self,
        packed: &Packed,
        src: Address,
        peak: Address,
        key: u32,
        coins: super::Coins,
        blocks: u32,
    ) -> Result<bool> {
        let Some(module) = &self.cover else {
            return Ok(false);
        };
        // cover_pack: one 64-thread block per 128-wide chunk, the policy as last
        // argument. cover_pack8: one warp per two chunks, the chunk count as last
        // argument, which bounds an odd final chunk.
        let (kernel, grid, last) = match coins {
            super::Coins::Word24 => (0, Grid::new(blocks, 64), 0u32),
            super::Coins::Eager4 => (0, Grid::new(blocks, 64), 1),
            super::Coins::ThreePlusOne => (0, Grid::new(blocks, 64), 2),
            super::Coins::Fixed3 => (0, Grid::new(blocks, 64), 3),
            super::Coins::TwoPlusTwo => (0, Grid::new(blocks, 64), 4),
            super::Coins::Word4x8 => (1, Grid::new(blocks.div_ceil(2), 32), blocks),
            super::Coins::Fitted4x8
            | super::Coins::Stratified24
            | super::Coins::Fitted24
            | super::Coins::Head24 => return Ok(false),
        };
        let (codes, scales, tensor) = Packed::addresses(Some(packed));
        unsafe {
            module.launch(
                kernel,
                grid,
                &[
                    from_ref(&codes).cast(),
                    from_ref(&scales).cast(),
                    from_ref(&tensor).cast(),
                    from_ref(&src).cast(),
                    from_ref(&peak).cast(),
                    from_ref(&key).cast(),
                    from_ref(&last).cast(),
                ],
            )?;
        }
        Ok(true)
    }

    pub(super) fn multiply(
        &self,
        out: Address,
        right: &Packed,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let tiles_k = k.div_ceil(64) as u32;
        let m = u32::try_from(m)?;
        let n = u32::try_from(n)?;
        let blocks = (m.div_ceil(16) * n.div_ceil(8)).div_ceil(4);
        let (a, sa, ta) = Packed::addresses(Some(&self.left));
        let (b, sb, tb) = Packed::addresses(Some(right));
        unsafe {
            self.module.launch(
                0,
                Grid::new(blocks, 128),
                &[
                    from_ref(&out).cast(),
                    from_ref(&a).cast(),
                    from_ref(&b).cast(),
                    from_ref(&sa).cast(),
                    from_ref(&sb).cast(),
                    from_ref(&ta).cast(),
                    from_ref(&tb).cast(),
                    from_ref(&m).cast(),
                    from_ref(&n).cast(),
                    from_ref(&tiles_k).cast(),
                ],
            )?;
        }
        Ok(())
    }
}
