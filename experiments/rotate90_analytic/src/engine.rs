use crate::adamw_plan::AdamWPlan;
use crate::batch::Scalars;
use crate::data::{self, BATCH, P, PARAMETERS, Row};
use crate::deep::Scorer;
use crate::initialization::Initialization;
use crate::{AdamW, Arm, Placement, Result, dense, gemm, lookup, ops};
use kernite_cuda::{Buffer, Cuda, Grid, Ptr};

mod gradient_replay;
pub(crate) use gradient_replay::GradientReplay;
mod prediction;
#[cfg(test)]
pub(crate) mod probe;
mod product;
mod projected;
mod quartet;
mod quartet_kernels;
pub(crate) use quartet::{BlockGrid, Coins, Coverage, Rounding};
mod stack;
mod tf32;
pub(crate) use tf32::{MmaFactors, Tf32Gradients};
use stack::Stack;

pub(crate) use projected::{
    initial as projected_initial, initial_in as projected_initial_in,
    parameters as projected_parameters, parameters_in as projected_parameters_in,
};

type F = Buffer<f32>;
type Address = Ptr<f32>;

fn grid(n: usize) -> Grid {
    Grid::new(n.div_ceil(256) as u32, 256)
}
fn warps(rows: usize) -> Grid {
    grid(rows * 32)
}

pub(crate) const DEFAULT_RMS_EPSILON: f64 = 1e-5;

pub struct Engine {
    pub cuda: Cuda,
    pub params: F,
    pub gradients: F,
    moments: F,
    variances: F,
    pub(crate) micro_silu: bool,
    pub(crate) rms_epsilon: f64,
    pub(crate) narrow_products: bool,
    quartet: Option<quartet::Quartet>,
    tf32: Option<tf32::Tf32Products>,
    arm: Arm,
    ops: ops::kernels::Kernels,
    dense: dense::kernels::Kernels,
    lookup: lookup::kernels::Kernels,
    gemm: gemm::kernels::Kernels,
    tokens: Buffer<u32>,
    labels: Buffer<u32>,
    embedding: F,
    embedding_grad: F,
    raw: F,
    input: F,
    module_input: F,
    pre: F,
    normalized_pre: F,
    act: F,
    write: F,
    residual: F,
    stack: Option<Stack>,
    /// The fast scoring path of a residual stack.
    scorer: Option<Scorer>,
    hidden: F,
    dhidden: F,
    dresidual: F,
    dact: F,
    dpre: F,
    dinput: F,
    draw: F,
    scratch: F,
    rounded_operands: Option<[F; 2]>,
    logits: F,
    normalized_logits: F,
    raw_logit_grad: F,
    dlogits: F,
    losses: F,
    hits: Buffer<u32>,
    /// The tokens and the classes.
    vocabulary: usize,
}

impl Engine {
    pub fn new(arm: Arm, seed: u32) -> Result<Self> {
        Self::with_vocabulary(arm, seed, P)
    }

    /// An engine whose tokens and classes are `0..vocabulary`. Only capri-micro, the projected stack,
    /// has a loss for other vocabularies than 97: 2, 4, 17 and 193, without a norm of its logits.
    pub(crate) fn with_vocabulary(arm: Arm, seed: u32, vocabulary: usize) -> Result<Self> {
        let projected = matches!(arm, Arm::CapriProjectedStack { .. });
        if vocabulary != P
            && (!projected
                || arm.grid_site(Placement::LOGITS)
                || ![2, 4, 17, 193].contains(&vocabulary))
        {
            return Err(format!("no loss for {vocabulary} classes in this model").into());
        }
        let cuda = Cuda::new()?;
        let width = arm.width();
        let ffn_width = match arm {
            Arm::CapriProjectedStack { hidden, .. } => hidden,
            _ => width,
        };
        // A forward product reads a batch of the residual or of the FFN, and the readout transposes
        // the class table, so the scratch and the rounded left operand hold the widest of them.
        let scratch_width = ffn_width.max(width).max(vocabulary);
        let round_operands = matches!(arm, Arm::Capri64Stack(..) | Arm::CapriProjectedStack { .. });
        let channels = || cuda.alloc(BATCH * width);
        let mut initial = if matches!(arm, Arm::ArgandStack { .. }) {
            product::initial(seed, arm.depth())
        } else if matches!(arm, Arm::GatedStack(..)) {
            product::initial_gate(seed, arm.depth())
        } else if let Arm::CapriProjectedStack { hidden, .. } = arm {
            projected::initial_in(vocabulary, seed, width, arm.depth(), hidden, 1)
        } else if matches!(arm, Arm::Capri64Stack(..)) {
            Initialization::EMBEDDING_HE.weights(seed, width, arm.depth())?
        } else {
            data::initial(seed, width, arm.depth())
        };
        if arm == Arm::PeriGain {
            initial.push(1.0);
        }
        let mut result = Self {
            micro_silu: false,
            rms_epsilon: DEFAULT_RMS_EPSILON,
            narrow_products: false,
            quartet: None,
            tf32: None,
            params: cuda.upload(&initial)?,
            gradients: cuda.alloc(initial.len())?,
            moments: cuda.alloc(initial.len())?,
            variances: cuda.alloc(initial.len())?,
            arm,
            ops: ops::kernels::Kernels::load(&cuda)?,
            dense: dense::kernels::Kernels::load(&cuda)?,
            lookup: lookup::kernels::Kernels::load(&cuda)?,
            gemm: gemm::kernels::Kernels::load(&cuda)?,
            tokens: cuda.alloc(2 * BATCH)?,
            labels: cuda.alloc(BATCH)?,
            embedding: cuda.alloc(vocabulary * width)?,
            embedding_grad: cuda.alloc(vocabulary * width)?,
            raw: channels()?,
            input: channels()?,
            module_input: channels()?,
            pre: channels()?,
            normalized_pre: channels()?,
            act: channels()?,
            write: channels()?,
            residual: channels()?,
            stack: Stack::new(&cuda, arm, vocabulary)?,
            scorer: matches!(arm, Arm::Abmod32Stack(_))
                .then(|| Scorer::new(&cuda, arm.depth(), arm.stack_scale()))
                .transpose()?,
            hidden: channels()?,
            dhidden: channels()?,
            dresidual: channels()?,
            dact: channels()?,
            dpre: channels()?,
            dinput: channels()?,
            draw: channels()?,
            scratch: cuda.alloc(BATCH * scratch_width)?,
            rounded_operands: if round_operands {
                Some([
                    cuda.alloc(BATCH * ffn_width.max(width))?,
                    cuda.alloc(width * scratch_width)?,
                ])
            } else {
                None
            },
            logits: cuda.alloc(BATCH * vocabulary)?,
            normalized_logits: cuda.alloc(BATCH * vocabulary)?,
            raw_logit_grad: cuda.alloc(BATCH * vocabulary)?,
            dlogits: cuda.alloc(BATCH * vocabulary)?,
            losses: cuda.alloc(BATCH)?,
            hits: cuda.alloc(BATCH)?,
            vocabulary,
            cuda,
        };
        result.moments.zero()?;
        result.variances.zero()?;
        Ok(result)
    }

    fn readout_table(&self) -> Address {
        self.table(self.arm.normalizes_readout())
    }

    fn table(&self, normalized: bool) -> Address {
        if normalized {
            self.embedding.ptr()
        } else {
            self.params.ptr()
        }
    }

    fn ffn_input(&self) -> &F {
        if self.arm.uses_raw_ffn_input() {
            &self.raw
        } else if self.arm.has_second_input_norm() {
            &self.module_input
        } else {
            &self.input
        }
    }

    fn classifier_input(&self) -> &F {
        if self.arm.has_final_norm() {
            &self.hidden
        } else {
            self.residual_output()
        }
    }

    fn residual_output(&self) -> &F {
        self.stack.as_ref().map_or(&self.residual, Stack::output)
    }

    fn embedding_norm_backward(&self) -> Result<()> {
        self.rms_back(
            self.gradients.ptr(),
            self.params.ptr(),
            &self.embedding_grad,
            self.vocabulary,
        )
    }

    // All matrices passed here are contiguous row-major allocations of the stated shapes.
    // The E/A boundary and each base allocation are aligned to a multiple of four floats.
    fn mm(&self, out: Address, a: Address, b: Address, m: usize, n: usize, k: usize) -> Result<()> {
        if self.narrow_products && n <= 128 && k <= 512 {
            return self.narrow_mm::<false>(out, a, b, m, n, k);
        }
        let launch = Grid::new(
            (m.div_ceil(gemm::kernels::BM) * n.div_ceil(gemm::kernels::BN)) as u32,
            gemm::kernels::THREADS as u32,
        );
        unsafe {
            if n.is_multiple_of(4) && k.is_multiple_of(4) {
                self.gemm
                    .sgemm::<true>(launch, out, a, b, m as u32, n as u32, k as u32)?;
            } else {
                self.gemm
                    .sgemm::<false>(launch, out, a, b, m as u32, n as u32, k as u32)?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_rounding(
        &mut self,
        mode: Rounding,
        forward46: bool,
        coverage: Coverage,
    ) -> Result<()> {
        self.set_rounding_backend(mode, forward46, coverage, false, Coins::Word24)
    }

    pub(crate) fn set_rounding_backend(
        &mut self,
        mode: Rounding,
        forward46: bool,
        coverage: Coverage,
        native: bool,
        coins: Coins,
    ) -> Result<()> {
        if coins != Coins::Word24
            && !matches!(mode, Rounding::CapriNvfp4 | Rounding::CapriNvfp4Identity)
        {
            return Err("compressed rounding coins require Capri NVFP4".into());
        }
        let Arm::CapriProjectedStack {
            width,
            depth,
            hidden,
            ..
        } = self.arm
        else {
            return Err("Quartet requires a projected Micro stack".into());
        };
        if coverage != Coverage::Recipe && !mode.is_capri() {
            return Err("changing four-bit coverage requires a Capri four-bit recipe".into());
        }
        if coins == Coins::Head24 && coverage != Coverage::BackwardOnly {
            return Err("24-head requires --recipe=capri-nvfp4-backward".into());
        }
        if coverage == Coverage::BackwardOnly
            && (forward46 || !matches!(mode, Rounding::CapriNvfp4 | Rounding::CapriNvfp4Identity))
        {
            return Err("backward-only coverage requires Capri NVFP4 with an unrounded forward pass".into());
        }
        let readout_norm = self.arm.normalizes_readout();
        if coverage == Coverage::AllWeights
            && self.arm.operand_norms() != (readout_norm, readout_norm)
        {
            return Err(
                "the shared FP4 table requires identical lookup and readout normalization".into(),
            );
        }
        let mut q = quartet::Quartet::with_backend(
            &self.cuda,
            mode,
            self.vocabulary.max(width).max(hidden),
            native,
        )?;
        q.coverage = coverage;
        q.coins = coins;
        if forward46 || mode.mixed_precision() {
            q.save_forward(
                &self.cuda,
                width,
                depth.get() as usize,
                hidden,
                self.vocabulary,
            )?;
        }
        self.quartet = Some(q);
        Ok(())
    }

    pub(crate) fn enable_native_conversion(&mut self) -> Result<()> {
        self.quartet
            .as_mut()
            .ok_or("native conversion requires a rounding recipe")?
            .enable_conversion(&self.cuda)
    }

    pub(crate) fn reset_rounding(&self, seed: u32) {
        if let Some(q) = &self.quartet {
            q.reset(seed);
        }
    }

    fn saved_left(&self, slot: usize, raw: Address) -> Address {
        self.quartet
            .as_ref()
            .filter(|q| !q.raw_wgrad_activation())
            .and_then(|q| q.saved(slot))
            .map_or(raw, |s| s.0.ptr())
    }

    fn saved_right(&self, slot: usize, raw: Address) -> Address {
        self.quartet
            .as_ref()
            .and_then(|q| q.saved(slot))
            .map_or(raw, |s| s.1.ptr())
    }

    fn linear(
        &self,
        slot: usize,
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if let Some(tf32) = &self.tf32 && let Some(factors) = tf32.forward {
            let (a, b) = match factors {
                MmaFactors::Tf32 => (a, b),
                MmaFactors::Bf16 => self.round_bf16_pair(
                    self.rounded_operands.as_ref().ok_or("BF16 MMA requires a projected stack")?,
                    a, b, m, n, k,
                )?,
            };
            return tf32.multiply(out, a, b, m, n, k);
        }
        if let Some(q) = &self.quartet {
            if q.coverage == Coverage::BackwardOnly {
                // Skip the BF16 fallback too. Backpropagation needs the original trajectory.
                return self.mm(out, a, b, m, n, k);
            }
            if let Some(s) = q.saved(slot) {
                return q.forward(self, s, out, a, b, m, n, k);
            }
        }
        self.forward_mm(out, a, b, m, n, k)
    }

    fn backward_mm(
        &self,
        slot: usize,
        wgrad: bool,
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if let Some(tf32) = &self.tf32 && slot < tf32.backward_slots {
            return tf32.multiply(out, a, b, m, n, k);
        }
        match &self.quartet {
            Some(q) if !q.active(slot) => self.forward_mm(out, a, b, m, n, k),
            Some(q) if q.nvidia_backward() => q.nv_backward(self, wgrad, out, a, b, m, n, k),
            Some(q) => q.multiply(self, slot, wgrad, out, a, b, m, n, k),
            None => self.mm(out, a, b, m, n, k),
        }
    }

    /// Multiply in FP32 in the forward pass too, as the backward pass already does: no operand of
    /// a product is rounded to BF16, so every weight and activation stays an FP32 number.
    pub(crate) fn fp32_products(&mut self) {
        self.rounded_operands = None;
        self.narrow_products = false;
    }

    pub(crate) fn enable_tf32(&mut self, forward: Option<MmaFactors>, gradients: Tf32Gradients) -> Result<()> {
        let slots = match gradients {
            Tf32Gradients::Off => 0,
            Tf32Gradients::Ffn => 2 * self.arm.depth(),
            Tf32Gradients::All => 2 * self.arm.depth() + 1,
        };
        self.tf32 = Some(tf32::Tf32Products::new(&self.cuda, forward, slots)?);
        Ok(())
    }

    fn narrow_mm<const ROUND: bool>(
        &self,
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        // All dimensions are validated by the model constructor and batch loader.
        unsafe {
            self.dense.narrow_mm::<ROUND>(
                grid(m * n),
                out,
                a,
                b,
                (m * n) as u32,
                n as u32,
                k as u32,
            )?;
        }
        Ok(())
    }

    fn forward_mm(
        &self,
        out: Address,
        a: Address,
        b: Address,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let Some(buffers) = &self.rounded_operands else {
            return self.mm(out, a, b, m, n, k);
        };
        if self.narrow_products && n <= 128 && k <= 512 {
            return self.narrow_mm::<true>(out, a, b, m, n, k);
        }
        let (a, b) = self.round_bf16_pair(buffers, a, b, m, n, k)?;
        self.mm(out, a, b, m, n, k)
    }

    fn round_bf16_pair(
        &self, [left, right]: &[F; 2], a: Address, b: Address, m: usize, n: usize, k: usize,
    ) -> Result<(Address, Address)> {
        let pairs = [(left, a, m * k), (right, b, k * n)];
        for (dst, src, count) in pairs {
            assert!(count <= dst.len());
            unsafe {
                self.dense
                    .round_bf16(grid(count), dst.ptr(), src, count as u32)?;
            }
        }
        Ok((left.ptr(), right.ptr()))
    }

    fn transpose(&self, src: Address, rows: usize, cols: usize) -> Result<Address> {
        assert!(rows * cols <= self.scratch.len());
        unsafe {
            self.ops.transpose(
                grid(rows * cols),
                self.scratch.ptr(),
                src,
                rows as u32,
                cols as u32,
            )?;
        }
        Ok(self.scratch.ptr())
    }

    fn norm_kernel<const BACK: bool>(
        &self,
        dst: Address,
        x: Address,
        grad: Address,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        unsafe {
            let launch = warps(rows);
            let rows = rows as u32;
            match width {
                8 => self.dense.norm::<8, BACK>(launch, dst, x, grad, rows, self.rms_epsilon)?,
                16 => self.dense.norm::<16, BACK>(launch, dst, x, grad, rows, self.rms_epsilon)?,
                24 => self.dense.norm::<24, BACK>(launch, dst, x, grad, rows, self.rms_epsilon)?,
                32 => self.dense.norm::<32, BACK>(launch, dst, x, grad, rows, self.rms_epsilon)?,
                64 => self.dense.norm::<64, BACK>(launch, dst, x, grad, rows, self.rms_epsilon)?,
                128 => self.dense.norm::<128, BACK>(launch, dst, x, grad, rows, self.rms_epsilon)?,
                256 => self.dense.norm::<256, BACK>(launch, dst, x, grad, rows, self.rms_epsilon)?,
                512 => self.dense.norm::<512, BACK>(launch, dst, x, grad, rows, self.rms_epsilon)?,
                _ => unreachable!("unsupported engine width"),
            };
        }
        Ok(())
    }

    fn rms(&self, dst: &F, x: Address, rows: usize) -> Result<()> {
        self.norm_kernel::<false>(dst.ptr(), x, x, rows, self.arm.width())
    }

    fn rms_back(&self, dst: Address, x: Address, g: &F, rows: usize) -> Result<()> {
        self.norm_kernel::<true>(dst, x, g.ptr(), rows, self.arm.width())
    }

    fn activation<const BACK: bool>(&self, dst: &F, grad: &F, count: usize) -> Result<()> {
        let pre = if self.arm.grid_site(Placement::PRE_RELU) {
            &self.normalized_pre
        } else {
            &self.pre
        };
        self.activate::<BACK>(dst, pre, grad, count)
    }

    fn activate<const BACK: bool>(&self, dst: &F, pre: &F, grad: &F, count: usize) -> Result<()> {
        let launch = grid(count);
        let (dst, pre, grad) = (dst.ptr(), pre.ptr(), grad.ptr());
        unsafe {
            if self.arm.is_abmod32() && !self.micro_silu {
                self.dense
                    .relu::<BACK>(launch, dst, pre, grad, count as u32)?;
            } else {
                self.dense
                    .silu::<BACK>(launch, dst, pre, grad, count as u32)?;
            }
        }
        Ok(())
    }

    fn add(&self, dst: &F, x: &F, y: &F, n: usize) -> Result<()> {
        unsafe {
            self.ops
                .add(grid(n), dst.ptr(), x.ptr(), y.ptr(), n as u32)?;
        }
        Ok(())
    }

    fn forward_block(&self, n: usize) -> Result<()> {
        let width = self.arm.width();
        if self.arm.normalizes_sum() || !self.arm.uses_raw_ffn_input() {
            self.rms(&self.input, self.raw.ptr(), n)?;
        }
        if self.arm.has_second_input_norm() {
            self.rms(&self.module_input, self.input.ptr(), n)?;
        }
        self.mm(
            self.pre.ptr(),
            self.ffn_input().ptr(),
            self.params.at(self.vocabulary * width).unwrap(),
            n,
            width,
            width,
        )?;
        if self.arm.grid_site(Placement::PRE_RELU) {
            self.rms(&self.normalized_pre, self.pre.ptr(), n)?;
        }
        self.activation::<false>(&self.act, &self.pre, n * width)?;
        let branch = if self.arm.normalizes_ffn_output() {
            self.rms(&self.write, self.act.ptr(), n)?;
            &self.write
        } else {
            &self.act
        };
        let skip = if self.arm.normalizes_sum() {
            &self.input
        } else {
            &self.raw
        };
        if self.arm == Arm::PeriGain {
            unsafe {
                self.dense.gain_residual(
                    grid(n * width),
                    self.residual.ptr(),
                    skip.ptr(),
                    branch.ptr(),
                    self.params.at(PARAMETERS).unwrap(),
                    (n * width) as u32,
                )?;
            }
        } else {
            self.add(&self.residual, skip, branch, n * width)?;
        }
        Ok(())
    }

    fn upload_tokens(&mut self, rows: &[Row]) -> Result<()> {
        let n = rows.len();
        assert!((1..=BATCH).contains(&n));
        let tokens: Vec<_> = rows.iter().flat_map(|r| [r[0], r[1]]).collect();
        self.tokens.part_mut(..2 * n).unwrap().write(&tokens)?;
        Ok(())
    }

    fn half_readout(&self, dst: &F, src: &F, rows: usize) -> Result<()> {
        let count = rows * self.vocabulary;
        // Each thread reads and writes the same index, allowing in-place scaling.
        unsafe {
            self.dense
                .half_readout(grid(count), dst.ptr(), src.ptr(), count as u32)?;
        }
        Ok(())
    }

    fn forward_scores(&self, n: usize) -> Result<()> {
        let width = self.arm.width();
        let (norm_a, norm_b) = self.arm.operand_norms();
        if self.arm.normalizes_readout() || norm_a || norm_b {
            self.rms(&self.embedding, self.params.ptr(), self.vocabulary)?;
        }
        let tied = self
            .quartet
            .as_ref()
            .filter(|q| q.coverage == Coverage::AllWeights)
            .map(|q| {
                q.tied_table(self.readout_table(), self.vocabulary, width)
                    .map(|head| (q, head))
            })
            .transpose()?;
        let lookup = |norm| tied.map_or_else(|| self.table(norm), |(_, head)| head.1.ptr());
        // All ids are below the vocabulary. The activation buffers hold BATCH full rows.
        unsafe {
            self.lookup.embed(
                grid(n * width),
                self.raw.ptr(),
                lookup(norm_a),
                lookup(norm_b),
                self.tokens.ptr(),
                (n * width) as u32,
                width as u32,
            )?;
        }
        let last = if let Some(stack) = &self.stack {
            stack.forward(self, n)?
        } else {
            self.forward_block(n)?;
            &self.residual
        };
        if self.arm.has_final_norm() {
            self.rms(&self.hidden, last.ptr(), n)?;
        }
        if let Some((q, head)) = tied {
            q.forward_with_saved_weight(
                self,
                head,
                self.logits.ptr(),
                self.classifier_input().ptr(),
                n,
                self.vocabulary,
                width,
            )?;
        } else {
            self.linear(
                2 * self.arm.depth(),
                self.logits.ptr(),
                self.classifier_input().ptr(),
                self.transpose(self.readout_table(), self.vocabulary, width)?,
                n,
                self.vocabulary,
                width,
            )?;
        }
        if matches!(self.arm, Arm::ArgandStack { .. }) {
            self.half_readout(&self.logits, &self.logits, n)?;
        } else if self.arm.grid_site(Placement::LOGITS) {
            unsafe {
                self.dense.norm::<97, false>(
                    warps(n),
                    self.normalized_logits.ptr(),
                    self.logits.ptr(),
                    self.logits.ptr(),
                    n as u32,
                    self.rms_epsilon,
                )?;
            }
        }
        Ok(())
    }

    pub fn forward(&mut self, rows: &[Row]) -> Result<()> {
        let n = rows.len();
        self.upload_tokens(rows)?;
        let labels: Vec<_> = rows.iter().map(|r| r[2]).collect();
        self.labels.part_mut(..n).unwrap().write(&labels)?;
        self.forward_loaded(n)
    }

    // Reuse the current tokens and labels for the full-precision pass.
    fn forward_loaded(&self, n: usize) -> Result<()> {
        self.forward_scores(n)?;
        let (dlogits, losses, hits) = (self.dlogits.ptr(), self.losses.ptr(), self.hits.ptr());
        let (scores, labels, grid, n) = (
            self.class_scores().ptr(),
            self.labels.ptr(),
            warps(n),
            n as u32,
        );
        let loss = &self.dense;
        unsafe {
            match self.vocabulary {
                2 => loss.loss::<2>(grid, dlogits, losses, hits, scores, labels, n)?,
                4 => loss.loss::<4>(grid, dlogits, losses, hits, scores, labels, n)?,
                17 => loss.loss::<17>(grid, dlogits, losses, hits, scores, labels, n)?,
                193 => loss.loss::<193>(grid, dlogits, losses, hits, scores, labels, n)?,
                _ => loss.loss::<P>(grid, dlogits, losses, hits, scores, labels, n)?,
            }
        }
        Ok(())
    }

    pub fn backward(&mut self, n: usize) -> Result<()> {
        let width = self.arm.width();
        let e = self.vocabulary * width;
        let norm_readout = self.arm.normalizes_readout();
        let (norm_a, norm_b) = self.arm.operand_norms();
        let readout_grad = if norm_readout {
            self.embedding_grad.ptr()
        } else {
            self.gradients.ptr()
        };
        let dlogits = if matches!(self.arm, Arm::ArgandStack { .. }) {
            self.half_readout(&self.raw_logit_grad, &self.dlogits, n)?;
            &self.raw_logit_grad
        } else if self.arm.grid_site(Placement::LOGITS) {
            unsafe {
                self.dense.norm::<97, true>(
                    warps(n),
                    self.raw_logit_grad.ptr(),
                    self.logits.ptr(),
                    self.dlogits.ptr(),
                    n as u32,
                    self.rms_epsilon,
                )?;
            }
            &self.raw_logit_grad
        } else {
            &self.dlogits
        };
        self.backward_mm(
            2 * self.arm.depth(),
            false,
            self.dhidden.ptr(),
            dlogits.ptr(),
            self.saved_right(2 * self.arm.depth(), self.readout_table()),
            n,
            width,
            self.vocabulary,
        )?;
        self.backward_mm(
            2 * self.arm.depth(),
            true,
            readout_grad,
            self.transpose(dlogits.ptr(), n, self.vocabulary)?,
            self.saved_left(2 * self.arm.depth(), self.classifier_input().ptr()),
            self.vocabulary,
            width,
            n,
        )?;
        let dresidual = if self.arm.has_final_norm() {
            let last = self.residual_output();
            self.rms_back(self.dresidual.ptr(), last.ptr(), &self.dhidden, n)?;
            &self.dresidual
        } else {
            &self.dhidden
        };
        if let Some(stack) = &self.stack {
            stack.backward(self, dresidual, n)?;
        } else {
            self.backward_block(dresidual, n)?;
        }
        // Raw lookups contribute directly to E. Normalized lookups contribute to U = N(E).
        if norm_a || norm_b {
            if !norm_readout {
                self.embedding_grad.zero()?;
            }
            self.add_lookup_grad(self.embedding_grad.ptr(), norm_a, norm_b, n)?;
        }
        if norm_readout {
            self.embedding_norm_backward()?;
        } else if norm_a || norm_b {
            self.rms_back(
                self.scratch.ptr(),
                self.params.ptr(),
                &self.embedding_grad,
                self.vocabulary,
            )?;
            self.add(&self.gradients, &self.gradients, &self.scratch, e)?;
        }
        if !norm_a || !norm_b {
            self.add_lookup_grad(self.gradients.ptr(), !norm_a, !norm_b, n)?;
        }
        Ok(())
    }

    fn backward_block(&self, dresidual: &F, n: usize) -> Result<()> {
        let width = self.arm.width();
        let e = self.vocabulary * width;
        let dwrite = if self.arm == Arm::PeriGain {
            // The upstream cross-entropy gradient already includes 1 / batch size.
            unsafe {
                self.dense.gain_backward(
                    warps(n),
                    self.draw.ptr(),
                    self.scratch.ptr(),
                    dresidual.ptr(),
                    self.write.ptr(),
                    self.params.at(PARAMETERS).unwrap(),
                    n as u32,
                )?;
                self.dense.gain_sum(
                    Grid::new(1, 32),
                    self.gradients.at(PARAMETERS).unwrap(),
                    self.scratch.ptr(),
                    n as u32,
                )?;
            }
            &self.draw
        } else {
            dresidual
        };
        let dact = if self.arm.normalizes_ffn_output() {
            self.rms_back(self.dact.ptr(), self.act.ptr(), dwrite, n)?;
            &self.dact
        } else {
            dwrite
        };
        self.activation::<true>(&self.dpre, dact, n * width)?;
        if self.arm.grid_site(Placement::PRE_RELU) {
            // Each warp reads its entire row before writing the same row.
            self.rms_back(self.dpre.ptr(), self.pre.ptr(), &self.dpre, n)?;
        }
        self.mm(
            self.gradients.at(e).unwrap(),
            self.transpose(self.ffn_input().ptr(), n, width)?,
            self.dpre.ptr(),
            width,
            width,
            n,
        )?;
        self.mm(
            self.dinput.ptr(),
            self.dpre.ptr(),
            self.transpose(self.params.at(e).unwrap(), width, width)?,
            n,
            width,
            width,
        )?;
        if self.arm.normalizes_sum() && self.arm.uses_raw_ffn_input() {
            self.rms_back(self.draw.ptr(), self.raw.ptr(), dresidual, n)?;
            self.add(&self.draw, &self.draw, &self.dinput, n * width)?;
        } else if self.arm.normalizes_sum() {
            let dstate_from_ffn = if self.arm.has_second_input_norm() {
                self.rms_back(self.dact.ptr(), self.input.ptr(), &self.dinput, n)?;
                &self.dact
            } else {
                &self.dinput
            };
            self.add(&self.dinput, dstate_from_ffn, dresidual, n * width)?;
            self.rms_back(self.draw.ptr(), self.raw.ptr(), &self.dinput, n)?;
        } else if self.arm.uses_raw_ffn_input() {
            self.add(&self.draw, &self.dinput, dresidual, n * width)?;
        } else {
            self.rms_back(self.draw.ptr(), self.raw.ptr(), &self.dinput, n)?;
            self.add(&self.draw, &self.draw, dresidual, n * width)?;
        }
        Ok(())
    }

    fn add_lookup_grad(
        &self,
        dst: Address,
        numerator: bool,
        denominator: bool,
        n: usize,
    ) -> Result<()> {
        let width = self.arm.width();
        let entries = self.vocabulary * width;
        unsafe {
            self.lookup.embed_bwd(
                grid(entries),
                dst,
                self.draw.ptr(),
                self.tokens.ptr(),
                n as u32,
                width as u32,
                entries as u32,
                numerator.into(),
                denominator.into(),
            )?;
        }
        Ok(())
    }

    pub fn update(&self, step: u32, optimizer: AdamW) -> Result<()> {
        let rate = optimizer.learning_rate * (f64::from(step) / 10.0).min(1.0);
        let b1 = 1.0 - 0.9f64.powi(step as i32);
        let b2root = (1.0 - 0.98f64.powi(step as i32)).sqrt();
        let update_group = |start: usize, count: usize, decay: f32| -> Result<()> {
            unsafe {
                self.ops.adamw(
                    grid(count),
                    self.params.at(start).unwrap(),
                    self.moments.at(start).unwrap(),
                    self.variances.at(start).unwrap(),
                    self.gradients.at(start).unwrap(),
                    count as u32,
                    rate as f32,
                    decay,
                    b1 as f32,
                    b2root as f32,
                )?;
            }
            Ok(())
        };
        let count = self.params.len();
        if optimizer.embedding_decay == optimizer.weight_decay {
            return update_group(0, count, optimizer.weight_decay);
        }
        let entries = self.vocabulary * self.arm.width();
        update_group(0, entries, optimizer.embedding_decay)?;
        update_group(entries, count - entries, optimizer.weight_decay)
    }

    /// One AdamW update of a `budget` with the rate, moments and epsilon of `plan`.
    pub(crate) fn update_with_plan(
        &self,
        step: u32,
        budget: u32,
        optimizer: AdamW,
        plan: AdamWPlan,
    ) -> Result<()> {
        let scalars = Scalars::with_plan(step, budget, optimizer, plan);
        self.apply_adamw_scalars(optimizer, plan, scalars)
    }

    #[cfg(all(test, feature = "micro-checkpoints"))]
    pub(crate) fn update_at_rate(
        &self,
        step: u32,
        rate: f64,
        optimizer: AdamW,
        plan: AdamWPlan,
    ) -> Result<()> {
        let mut scalars = Scalars::with_plan(step, step, optimizer, plan);
        scalars.rate = rate as f32;
        self.apply_adamw_scalars(optimizer, plan, scalars)
    }

    fn apply_adamw_scalars(
        &self,
        optimizer: AdamW,
        plan: AdamWPlan,
        scalars: Scalars,
    ) -> Result<()> {
        let entries = self.vocabulary * self.arm.width();
        for (start, count, decay) in [
            (0, entries, optimizer.embedding_decay),
            (entries, self.params.len() - entries, optimizer.weight_decay),
        ] {
            unsafe {
                self.dense.adamw(
                    grid(count),
                    self.params.at(start).unwrap(),
                    self.moments.at(start).unwrap(),
                    self.variances.at(start).unwrap(),
                    self.gradients.at(start).unwrap(),
                    count as u32,
                    scalars.rate / scalars.bc1,
                    1.0 - scalars.rate * decay,
                    scalars.bc2root,
                    (1.0 - plan.beta1) as f32,
                    plan.beta2 as f32,
                    (1.0 - plan.beta2) as f32,
                    plan.epsilon,
                )?;
            }
        }
        Ok(())
    }

    /// Start again from `weights`, without moments.
    pub(crate) fn restart(&mut self, weights: &[f32]) -> Result<()> {
        self.params.write(weights)?;
        self.moments.zero()?;
        self.variances.zero()?;
        Ok(())
    }

    pub(crate) fn update_sgd(&self, rate: f32) -> Result<()> {
        let count = self.params.len();
        unsafe {
            self.dense.sgd(
                grid(count),
                self.params.ptr(),
                self.gradients.ptr(),
                count as u32,
                rate,
            )?;
        }
        Ok(())
    }

    fn class_scores(&self) -> &F {
        if self.arm.grid_site(Placement::LOGITS) {
            &self.normalized_logits
        } else {
            &self.logits
        }
    }

    pub fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        Ok(self
            .class_scores()
            .part(..rows * self.vocabulary)
            .unwrap()
            .read()?)
    }

    /// Per-row losses and hits of the last `forward`, for comparison with other kernels.
    #[cfg(test)]
    pub(crate) fn row_results(&self, n: usize) -> Result<(Vec<f32>, Vec<u32>)> {
        Ok((
            self.losses.part(..n).unwrap().read()?,
            self.hits.part(..n).unwrap().read()?,
        ))
    }

    pub fn branch_gain(&self) -> Result<f32> {
        Ok(self.params.part(PARAMETERS..=PARAMETERS).unwrap().read()?[0])
    }

    /// Right answers and mean loss, with a fused scorer for the fixed pre-norm stack.
    pub fn score(&mut self, rows: &[Row]) -> Result<(usize, f64)> {
        if let Some(scorer) = &mut self.scorer {
            return scorer.score(&self.cuda, &self.params, rows);
        }
        self.score_in_batches(rows)
    }

    /// `score`, one batch of at most `BATCH` rows after another, with the layer kernels.
    pub fn score_in_batches(&mut self, rows: &[Row]) -> Result<(usize, f64)> {
        let (correct, loss) = self.batch_score(rows)?;
        if !loss.is_finite() {
            return Err("nonfinite evaluation loss".into());
        }
        Ok((correct, loss))
    }

    /// Right answers and possibly nonfinite mean loss, for recording diverged sweep cases.
    pub(crate) fn batch_score(&mut self, rows: &[Row]) -> Result<(usize, f64)> {
        // Hold evaluation precision fixed across the three Capri NVFP4 recipes.
        if let Some(encoder) = &mut self.quartet
            && encoder.coverage == Coverage::BackwardOnly
        {
            encoder.coverage = Coverage::Recipe;
            let result = self.score_batches(rows);
            self.quartet.as_mut().unwrap().coverage = Coverage::BackwardOnly;
            return result;
        }
        self.score_batches(rows)
    }

    fn score_batches(&mut self, rows: &[Row]) -> Result<(usize, f64)> {
        let mut correct = 0;
        let mut total_loss = 0.0;
        for batch in rows.chunks(BATCH) {
            self.forward(batch)?;
            let n = batch.len();
            correct += self.hits.part(..n).unwrap().read()?.iter().sum::<u32>() as usize;
            total_loss += self
                .losses
                .part(..n)
                .unwrap()
                .read()?
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>();
        }
        Ok((correct, total_loss / rows.len() as f64))
    }
}
