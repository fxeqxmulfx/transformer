use crate::data::{self, BATCH, E, P, PARAMETERS, Row, W};
use crate::{Arm, Result, dense, gemm, ops, rotate};
use kernite_cuda::{Buffer, Cuda, Grid, Ptr};

type F = Buffer<f32>;
type Address = Ptr<f32>;

fn grid(n: usize) -> Grid {
    Grid::new(n.div_ceil(256) as u32, 256)
}
fn warps(rows: usize) -> Grid {
    grid(rows * 32)
}

pub struct Engine {
    pub cuda: Cuda,
    pub params: F,
    pub gradients: F,
    moments: F,
    variances: F,
    arm: Arm,
    ops: ops::kernels::Kernels,
    dense: dense::kernels::Kernels,
    rotate: rotate::kernels::Kernels,
    gemm: gemm::kernels::Kernels,
    tokens: Buffer<u32>,
    labels: Buffer<u32>,
    embedding: F,
    embedding_grad: F,
    raw: F,
    input: F,
    module_input: F,
    pre: F,
    act: F,
    write: F,
    residual: F,
    hidden: F,
    dhidden: F,
    dresidual: F,
    dact: F,
    dpre: F,
    dinput: F,
    draw: F,
    scratch: F,
    logits: F,
    dlogits: F,
    losses: F,
    hits: Buffer<u32>,
}

impl Engine {
    pub fn new(arm: Arm, seed: u32) -> Result<Self> {
        let cuda = Cuda::new()?;
        let channels = || cuda.alloc(BATCH * W);
        let mut initial = data::initial(seed);
        if arm == Arm::PeriGain {
            initial.push(1.0);
        }
        let mut result = Self {
            params: cuda.upload(&initial)?,
            gradients: cuda.alloc(initial.len())?,
            moments: cuda.alloc(initial.len())?,
            variances: cuda.alloc(initial.len())?,
            arm,
            ops: ops::kernels::Kernels::load(&cuda)?,
            dense: dense::kernels::Kernels::load(&cuda)?,
            rotate: rotate::kernels::Kernels::load(&cuda)?,
            gemm: gemm::kernels::Kernels::load(&cuda)?,
            tokens: cuda.alloc(2 * BATCH)?,
            labels: cuda.alloc(BATCH)?,
            embedding: cuda.alloc(E)?,
            embedding_grad: cuda.alloc(E)?,
            raw: channels()?,
            input: channels()?,
            module_input: channels()?,
            pre: channels()?,
            act: channels()?,
            write: channels()?,
            residual: channels()?,
            hidden: channels()?,
            dhidden: channels()?,
            dresidual: channels()?,
            dact: channels()?,
            dpre: channels()?,
            dinput: channels()?,
            draw: channels()?,
            scratch: channels()?,
            logits: cuda.alloc(BATCH * P)?,
            dlogits: cuda.alloc(BATCH * P)?,
            losses: cuda.alloc(BATCH)?,
            hits: cuda.alloc(BATCH)?,
            cuda,
        };
        result.moments.zero()?;
        result.variances.zero()?;
        Ok(result)
    }

    fn readout_table(&self) -> Address {
        match self.arm {
            Arm::Original => self.params.ptr(),
            _ => self.embedding.ptr(),
        }
    }

    fn ffn_input(&self) -> &F {
        if self.arm.has_second_input_norm() {
            &self.module_input
        } else {
            &self.input
        }
    }

    fn embedding_norm_backward(&self) -> Result<()> {
        self.rms_back(
            self.gradients.ptr(),
            self.params.ptr(),
            &self.embedding_grad,
            P,
        )
    }

    // All matrices passed here are contiguous row-major allocations of the stated shapes.
    // The E/A boundary and each base allocation are aligned to a multiple of four floats.
    fn mm(&self, out: Address, a: Address, b: Address, m: usize, n: usize, k: usize) -> Result<()> {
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

    fn rms(&self, dst: &F, x: Address, rows: usize) -> Result<()> {
        unsafe {
            self.dense
                .norm::<false>(warps(rows), dst.ptr(), x, x, rows as u32)?;
        }
        Ok(())
    }

    fn rms_back(&self, dst: Address, x: Address, g: &F, rows: usize) -> Result<()> {
        unsafe {
            self.dense
                .norm::<true>(warps(rows), dst, x, g.ptr(), rows as u32)?;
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

    pub fn forward(&mut self, rows: &[Row]) -> Result<()> {
        let n = rows.len();
        assert!((1..=BATCH).contains(&n));
        let tokens: Vec<_> = rows.iter().flat_map(|r| [r[0], r[1]]).collect();
        let labels: Vec<_> = rows.iter().map(|r| r[2]).collect();
        self.tokens.part_mut(..2 * n).unwrap().write(&tokens)?;
        self.labels.part_mut(..n).unwrap().write(&labels)?;
        if self.arm != Arm::Original {
            self.rms(&self.embedding, self.params.ptr(), P)?;
        }
        // All ids are residues of the division table. The activation buffers hold BATCH full rows.
        unsafe {
            self.rotate.embed(
                grid(n * W),
                self.raw.ptr(),
                if self.arm.normalizes_operands() {
                    self.embedding.ptr()
                } else {
                    self.params.ptr()
                },
                self.tokens.ptr(),
                (n * W) as u32,
            )?;
        }
        self.rms(&self.input, self.raw.ptr(), n)?;
        if self.arm.has_second_input_norm() {
            self.rms(&self.module_input, self.input.ptr(), n)?;
        }
        self.mm(
            self.pre.ptr(),
            self.ffn_input().ptr(),
            self.params.at(E).unwrap(),
            n,
            W,
            W,
        )?;
        unsafe {
            self.dense.silu::<false>(
                grid(n * W),
                self.act.ptr(),
                self.pre.ptr(),
                self.pre.ptr(),
                (n * W) as u32,
            )?;
        }
        match self.arm {
            Arm::Peri | Arm::PeriGain | Arm::Input { .. } => {
                self.rms(&self.write, self.act.ptr(), n)?;
                let skip = if self.arm.normalizes_sum() {
                    &self.input
                } else {
                    &self.raw
                };
                if self.arm == Arm::PeriGain {
                    unsafe {
                        self.dense.gain_residual(
                            grid(n * W),
                            self.residual.ptr(),
                            skip.ptr(),
                            self.write.ptr(),
                            self.params.at(PARAMETERS).unwrap(),
                            (n * W) as u32,
                        )?;
                    }
                } else {
                    self.add(&self.residual, skip, &self.write, n * W)?;
                }
            }
            Arm::Original => self.add(&self.residual, &self.raw, &self.act, n * W)?,
        }
        self.rms(&self.hidden, self.residual.ptr(), n)?;
        self.mm(
            self.logits.ptr(),
            self.hidden.ptr(),
            self.transpose(self.readout_table(), P, W)?,
            n,
            P,
            W,
        )?;
        unsafe {
            self.ops.loss(
                warps(n),
                self.dlogits.ptr(),
                self.losses.ptr(),
                self.hits.ptr(),
                self.logits.ptr(),
                self.labels.ptr(),
                n as u32,
            )?;
        }
        Ok(())
    }

    pub fn backward(&self, n: usize) -> Result<()> {
        let du = match self.arm {
            Arm::Peri | Arm::PeriGain | Arm::Input { .. } => self.embedding_grad.ptr(),
            Arm::Original => self.gradients.ptr(),
        };
        self.mm(
            self.dhidden.ptr(),
            self.dlogits.ptr(),
            self.readout_table(),
            n,
            W,
            P,
        )?;
        self.mm(
            du,
            self.transpose(self.dlogits.ptr(), n, P)?,
            self.hidden.ptr(),
            P,
            W,
            n,
        )?;
        self.rms_back(self.dresidual.ptr(), self.residual.ptr(), &self.dhidden, n)?;
        let dact = match self.arm {
            Arm::Peri | Arm::PeriGain | Arm::Input { .. } => {
                let dwrite = if self.arm == Arm::PeriGain {
                    // The upstream cross-entropy gradient already includes 1 / batch size.
                    unsafe {
                        self.dense.gain_backward(
                            warps(n),
                            self.draw.ptr(),
                            self.scratch.ptr(),
                            self.dresidual.ptr(),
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
                    &self.dresidual
                };
                self.rms_back(self.dact.ptr(), self.act.ptr(), dwrite, n)?;
                &self.dact
            }
            Arm::Original => &self.dresidual,
        };
        unsafe {
            self.dense.silu::<true>(
                grid(n * W),
                self.dpre.ptr(),
                self.pre.ptr(),
                dact.ptr(),
                (n * W) as u32,
            )?;
        }
        self.mm(
            self.gradients.at(E).unwrap(),
            self.transpose(self.ffn_input().ptr(), n, W)?,
            self.dpre.ptr(),
            W,
            W,
            n,
        )?;
        self.mm(
            self.dinput.ptr(),
            self.dpre.ptr(),
            self.transpose(self.params.at(E).unwrap(), W, W)?,
            n,
            W,
            W,
        )?;
        if self.arm.normalizes_sum() {
            let dstate_from_ffn = if self.arm.has_second_input_norm() {
                self.rms_back(self.dact.ptr(), self.input.ptr(), &self.dinput, n)?;
                &self.dact
            } else {
                &self.dinput
            };
            self.add(&self.dinput, dstate_from_ffn, &self.dresidual, n * W)?;
            self.rms_back(self.draw.ptr(), self.raw.ptr(), &self.dinput, n)?;
        } else {
            self.rms_back(self.draw.ptr(), self.raw.ptr(), &self.dinput, n)?;
            self.add(&self.draw, &self.draw, &self.dresidual, n * W)?;
        }
        // Raw lookups contribute directly to E. Normalized lookups contribute to U = N(E).
        let lookup_grad = if self.arm != Arm::Original && !self.arm.normalizes_operands() {
            self.embedding_norm_backward()?;
            self.gradients.ptr()
        } else {
            du
        };
        unsafe {
            self.rotate.embed_bwd(
                grid(E),
                lookup_grad,
                self.draw.ptr(),
                self.tokens.ptr(),
                n as u32,
            )?;
        }
        if self.arm.normalizes_operands() {
            self.embedding_norm_backward()?;
        }
        Ok(())
    }

    pub fn update(&self, step: u32) -> Result<()> {
        let rate = 0.01 * (f64::from(step) / 10.0).min(1.0);
        let b1 = 1.0 - 0.9f64.powi(step as i32);
        let b2root = (1.0 - 0.98f64.powi(step as i32)).sqrt();
        unsafe {
            self.ops.adamw(
                grid(self.params.len()),
                self.params.ptr(),
                self.moments.ptr(),
                self.variances.ptr(),
                self.gradients.ptr(),
                self.params.len() as u32,
                rate as f32,
                1.0,
                b1 as f32,
                b2root as f32,
            )?;
        }
        Ok(())
    }

    pub fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        Ok(self.logits.part(..rows * P).unwrap().read()?)
    }

    pub fn branch_gain(&self) -> Result<f32> {
        Ok(self.params.part(PARAMETERS..=PARAMETERS).unwrap().read()?[0])
    }

    pub fn score(&mut self, rows: &[Row]) -> Result<(usize, f64)> {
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
        if !total_loss.is_finite() {
            return Err("nonfinite evaluation loss".into());
        }
        Ok((correct, total_loss / rows.len() as f64))
    }
}
