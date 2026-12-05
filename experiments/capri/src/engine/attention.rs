//! The pinned real causal attention, Q/K normalization and learned RoPE.
use crate::{
    attention as qk, ordinary_attention, ordinary_forward, ordinary_masked_backward,
    ordinary_masked_forward, ordinary_relative_forward, ordinary_score_backward,
    ordinary_score_forward, rotary,
};
use kernite_cuda::{Buffer, Cuda, Grid};

use super::{
    Batch, F, P, Point, Position, Result, ScoreNormOrder, Shape, axial, grid, kernels, relative,
    ssmax, warps,
};

pub(super) struct HeadScales {
    pub values: P,
    pub gradients: P,
}

pub(super) struct Trace {
    pub qkv: F,
    // Holds the Q/K normalization during rotation, then the scaled QKV.
    attention_input: F,
    rotated: F,
    probabilities: F,
    pub output: F,
}

impl Trace {
    pub fn new(cuda: &Cuda, shape: &Shape) -> Result<Self> {
        let plane = shape.rows() * shape.width;
        Ok(Self {
            qkv: cuda.alloc(3 * plane)?,
            attention_input: cuda.alloc(3 * plane)?,
            rotated: cuda.alloc(3 * plane)?,
            probabilities: cuda.alloc(shape.attention_size())?,
            output: cuda.alloc(plane)?,
        })
    }
}

pub(super) struct Attention {
    qk: qk::kernels::Kernels,
    forward: ordinary_forward::kernels::Kernels,
    relative_forward: Option<ordinary_relative_forward::kernels::Kernels>,
    masked: Option<MaskedAttention>,
    score_norm: Option<ScoreNorm>,
    joint_qk: Option<kernels::device::Kernels>,
    backward: ordinary_attention::kernels::Kernels,
    rotary: rotary::kernels::Kernels,
    scaling: ssmax::device::Kernels,
    base: F,
    base_rope: F,
    angles: F,
    rope: F,
    score_grad: F,
    value_grad: F,
    anchor_grad: F,
    rotated_grad: F,
    normalized_grad: F,
    table_length: usize,
    logit_gain: f32,
    heads: usize,
    head_width: usize,
    position: Position,
    pub(super) projected_norm: [bool; 3],
    pub(super) ssmax: bool,
}

struct ScoreNorm {
    forward: ordinary_score_forward::kernels::Kernels,
    backward: ordinary_score_backward::kernels::Kernels,
    scores: F,
    inverse: F,
    order: ScoreNormOrder,
    scale_gradient: F,
    rows: kernels::device::Kernels,
}

struct MaskedAttention {
    forward: ordinary_masked_forward::kernels::Kernels,
    backward: ordinary_masked_backward::kernels::Kernels,
    entries: Buffer<u32>,
    counts: Buffer<u32>,
}

impl MaskedAttention {
    fn new(cuda: &Cuda, length: usize, rows: &[Vec<usize>]) -> Result<Self> {
        if rows.len() != length {
            return Err("expected one visibility row per context position".into());
        }
        let mut entries = vec![0; length * length];
        let mut counts = Vec::with_capacity(length);
        for (query, keys) in rows.iter().enumerate() {
            if keys.is_empty() {
                return Err("every masked attention query needs a visible key".into());
            }
            for &key in keys {
                if key > query || entries[query * length + key] != 0 {
                    return Err("attention visibility must contain distinct causal keys".into());
                }
                entries[query * length + key] = 1;
            }
            counts.push(keys.len() as u32);
        }
        Ok(Self {
            forward: ordinary_masked_forward::kernels::Kernels::load(cuda)?,
            backward: ordinary_masked_backward::kernels::Kernels::load(cuda)?,
            entries: cuda.upload(&entries)?,
            counts: cuda.upload(&counts)?,
        })
    }
}

impl Attention {
    pub fn new(
        cuda: &Cuda,
        shape: &Shape,
        position: Position,
        visible: Option<&[Vec<usize>]>,
        qk_norm: [bool; 2],
        ssmax: bool,
    ) -> Result<Self> {
        if visible.is_some() && position == Position::InklingBias {
            return Err(
                "custom visibility is supported by the content-only attention kernels".into(),
            );
        }
        let plane = shape.rows() * shape.width;
        let bands = shape.max_length * (shape.head_width() / 2);
        Ok(Self {
            qk: qk::kernels::Kernels::load(cuda)?,
            forward: ordinary_forward::kernels::Kernels::load(cuda)?,
            relative_forward: (position == Position::InklingBias)
                .then(|| ordinary_relative_forward::kernels::Kernels::load(cuda))
                .transpose()?,
            masked: visible
                .map(|rows| MaskedAttention::new(cuda, shape.max_length, rows))
                .transpose()?,
            score_norm: None,
            joint_qk: None,
            backward: ordinary_attention::kernels::Kernels::load(cuda)?,
            rotary: rotary::kernels::Kernels::load(cuda)?,
            scaling: ssmax::device::Kernels::load(cuda)?,
            base: cuda.alloc(bands)?,
            base_rope: cuda.alloc(2 * bands)?,
            angles: cuda.alloc(bands)?,
            rope: cuda.alloc(2 * bands)?,
            score_grad: cuda.alloc(shape.attention_size())?,
            value_grad: cuda.alloc(plane)?,
            anchor_grad: cuda.alloc(plane)?,
            rotated_grad: cuda.alloc(3 * plane)?,
            normalized_grad: cuda.alloc(3 * plane)?,
            table_length: 0,
            logit_gain: 1.0,
            heads: shape.heads,
            head_width: shape.head_width(),
            position,
            projected_norm: [qk_norm[0], qk_norm[1], false],
            ssmax,
        })
    }

    pub fn enable_joint_qk(&mut self, cuda: &Cuda) -> Result<()> {
        self.joint_qk = Some(kernels::device::Kernels::load(cuda)?);
        Ok(())
    }

    pub fn enable_score_norm(
        &mut self,
        cuda: &Cuda,
        shape: Shape,
        order: ScoreNormOrder,
    ) -> Result<()> {
        if self.masked.is_some() || self.relative_forward.is_some() {
            return Err(
                "score RMSNorm requires ordinary causal attention without relative bias".into(),
            );
        }
        self.score_norm = Some(ScoreNorm {
            forward: ordinary_score_forward::kernels::Kernels::load(cuda)?,
            backward: ordinary_score_backward::kernels::Kernels::load(cuda)?,
            scores: cuda.alloc(shape.attention_size())?,
            inverse: cuda.alloc(
                shape.rows() * shape.heads * if order == ScoreNormOrder::Both { 2 } else { 1 },
            )?,
            order,
            scale_gradient: cuda.alloc(shape.rows() * shape.heads)?,
            rows: kernels::device::Kernels::load(cuda)?,
        });
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn has_joint_qk(&self) -> bool {
        self.joint_qk.is_some()
    }

    pub(super) fn score_norm_before_scale(&self) -> bool {
        self.score_norm
            .as_ref()
            .is_some_and(|norm| norm.order.before_scale())
    }

    #[cfg(test)]
    pub(super) fn has_score_norm(&self) -> bool {
        self.score_norm.is_some()
    }

    #[cfg(test)]
    pub(super) fn score_norm_on_both_sides(&self) -> bool {
        self.score_norm
            .as_ref()
            .is_some_and(|norm| norm.order == ScoreNormOrder::Both)
    }

    fn norm_parts(&self) -> u32 {
        let [query, key, value] = self.projected_norm;
        u32::from(query) | (u32::from(key) << 1) | (u32::from(value) << 2)
    }

    fn check_visibility(&self, length: usize) -> Result<()> {
        if self
            .masked
            .as_ref()
            .is_some_and(|mask| mask.counts.len() != length)
        {
            return Err("the input must use the context length of its visibility mask".into());
        }
        Ok(())
    }

    pub fn prepare_scaled(&mut self, length: usize, table: &[f32], logit_gain: f32) -> Result<()> {
        self.check_visibility(length)?;
        self.rope.part_mut(..table.len()).unwrap().write(table)?;
        self.logit_gain = logit_gain;
        Ok(())
    }

    pub fn prepare<const D: usize>(
        &mut self,
        length: usize,
        frequencies: P,
        points: Option<&[Point<D>]>,
    ) -> Result<()> {
        self.logit_gain = 1.0;
        self.check_visibility(length)?;
        if self.position == Position::InklingBias {
            return Ok(());
        }
        let bands = self.head_width / 2;
        let count = length * bands;
        if points.is_some() || self.table_length != length {
            let (mut base, mut rope) = match points {
                Some(points) => axial::base_tables(points, self.head_width),
                None => rotary::base_tables(length, self.head_width, false),
            };
            let active_bands = match self.position {
                Position::NoPe | Position::Absolute => 0,
                Position::PartialRope => 3 * bands / 4,
                _ => bands,
            };
            if active_bands < bands {
                for pos in 0..length {
                    let slow = (pos * bands + active_bands)..(pos + 1) * bands;
                    base[slow.clone()].fill(0.0);
                    rope[slow.clone()].fill(1.0);
                    rope[count + slow.start..count + slow.end].fill(0.0);
                }
            }
            self.base.part_mut(..count).unwrap().write(&base)?;
            self.base_rope.part_mut(..2 * count).unwrap().write(&rope)?;
            // Only the linear table can be reused by another batch of this length.
            self.table_length = if points.is_none() { length } else { 0 };
        }
        // SAFETY: all tables contain count entries per angle or trigonometric component.
        unsafe {
            self.rotary.table(
                grid(count),
                self.rope.ptr(),
                self.angles.ptr(),
                self.base.ptr(),
                self.base_rope.ptr(),
                frequencies,
                bands as u32,
                count as u32,
            )?;
        }
        Ok(())
    }

    pub fn forward(
        &self,
        trace: &Trace,
        batch: Batch,
        scales: P,
        bias: Option<relative::Scores>,
    ) -> Result<()> {
        let heads = self.heads;
        let width = self.head_width;
        let total_heads = batch.rows * heads;
        let packed = if width == 16 { 8 } else { 4 };
        let count = batch.rows * 3 * heads * width;
        let row_width = (heads * width) as u32;
        // SSMax scales Q only, so this multiplies the pre-softmax logits by YaRN's gain.
        let root_d = (width as f32).sqrt() * self.logit_gain;
        let launch = |n: usize| Grid::new(n.div_ceil(packed) as u32, 128);
        let run = launch(total_heads);
        let h = heads as u32;
        let length = batch.length as u32;
        let relative = self.relative_forward.as_ref().zip(bias);
        let norm_parts = self.norm_parts();
        let projected = norm_parts != 0 || self.joint_qk.is_some();
        let before_scale = self.score_norm_before_scale();
        let normalized = if !projected {
            trace.qkv.ptr()
        } else if relative.is_some() {
            trace.rotated.ptr()
        } else {
            trace.attention_input.ptr()
        };
        // SAFETY: every trace uses the packed Q,K,V layout of the pinned kernels.
        macro_rules! compute {
            ($d:literal) => {
                unsafe {
                    if projected {
                        self.qk.norm::<$d>(
                            launch(3 * total_heads),
                            normalized,
                            trace.qkv.ptr(),
                            h,
                            (3 * total_heads) as u32,
                            norm_parts,
                        )?;
                    }
                    if let Some(joint) = &self.joint_qk {
                        joint.joint_qk::<false>(
                            warps(total_heads),
                            normalized,
                            trace.qkv.ptr(),
                            trace.qkv.ptr(),
                            h,
                            $d,
                            (2.0 * $d as f32).recip(),
                        )?;
                    }
                    if relative.is_none() {
                        self.qk.rotate::<false>(
                            grid(count),
                            trace.rotated.ptr(),
                            normalized,
                            self.rope.ptr(),
                            $d,
                            h,
                            length,
                            count as u32,
                        )?;
                    }
                    let score_input = if before_scale {
                        trace.rotated.ptr()
                    } else {
                        self.scaling.forward(
                            grid(count),
                            trace.attention_input.ptr(),
                            trace.rotated.ptr(),
                            scales,
                            row_width,
                            $d,
                            root_d,
                            count as u32,
                        )?;
                        trace.attention_input.ptr()
                    };
                    if let Some(score_norm) = &self.score_norm {
                        score_norm.forward.forward::<$d>(
                            run,
                            trace.output.ptr(),
                            trace.probabilities.ptr(),
                            score_norm.scores.ptr(),
                            score_norm.inverse.ptr(),
                            score_norm.order as u32,
                            scales,
                            self.logit_gain,
                            score_input,
                            h,
                            length,
                            total_heads as u32,
                            u32::from(!self.ssmax),
                        )?;
                    } else if let Some((kernel, bias)) = relative {
                        kernel.forward::<$d>(
                            run,
                            trace.output.ptr(),
                            trace.probabilities.ptr(),
                            trace.attention_input.ptr(),
                            h,
                            length,
                            total_heads as u32,
                            bias.values,
                            bias.extent,
                        )?;
                    } else if let Some(mask) = &self.masked {
                        mask.forward.forward::<$d>(
                            run,
                            trace.output.ptr(),
                            trace.probabilities.ptr(),
                            trace.attention_input.ptr(),
                            h,
                            length,
                            total_heads as u32,
                            u32::from(!self.ssmax),
                            mask.entries.ptr(),
                            mask.counts.ptr(),
                        )?;
                    } else {
                        self.forward.forward::<$d>(
                            run,
                            trace.output.ptr(),
                            trace.probabilities.ptr(),
                            trace.attention_input.ptr(),
                            h,
                            length,
                            total_heads as u32,
                            u32::from(!self.ssmax),
                        )?;
                    }
                }
            };
        }
        match width {
            16 => compute!(16),
            32 => compute!(32),
            128 => compute!(128),
            _ => unreachable!("validated head width"),
        }
        Ok(())
    }

    pub fn content_score_gradient(&self) -> P {
        self.score_grad.ptr()
    }

    pub fn backward(
        &self,
        trace: &Trace,
        batch: Batch,
        dy: P,
        dx: P,
        frequency_gradient: Option<(P, bool)>,
        scales: HeadScales,
    ) -> Result<()> {
        let heads = self.heads;
        let width = self.head_width;
        let total_heads = batch.rows * heads;
        let count = batch.rows * 3 * heads * width;
        let row_width = (heads * width) as u32;
        let root_d = (width as f32).sqrt();
        let packed = if width == 16 { 8 } else { 4 };
        let h = heads as u32;
        let length = batch.length as u32;
        let run = Grid::new(total_heads.div_ceil(packed) as u32, 128);
        let norm = Grid::new((total_heads * 3 / (packed / 4)) as u32, 32);
        let norm_parts = self.norm_parts();
        let projected = norm_parts != 0 || self.joint_qk.is_some();
        let before_scale = self.score_norm_before_scale();
        let score_input = if before_scale {
            trace.rotated.ptr()
        } else {
            trace.attention_input.ptr()
        };
        // SAFETY: backward uses the same launch layout and buffers as forward, and
        // the shared alpha gradient is initialized by the first reverse layer.
        macro_rules! compute {
            ($d:literal) => {
                unsafe {
                    if let Some(score_norm) = &self.score_norm {
                        score_norm.backward.query_backward::<$d>(
                            run,
                            self.rotated_grad.ptr(),
                            self.score_grad.ptr(),
                            score_norm.scores.ptr(),
                            score_norm.inverse.ptr(),
                            score_norm.order as u32,
                            scales.values,
                            score_norm.scale_gradient.ptr(),
                            self.logit_gain,
                            self.anchor_grad.ptr(),
                            self.value_grad.ptr(),
                            dy,
                            trace.probabilities.ptr(),
                            score_input,
                            h,
                            length,
                            total_heads as u32,
                            u32::from(!self.ssmax),
                        )?;
                    } else if let Some(mask) = &self.masked {
                        mask.backward.query_backward::<$d>(
                            run,
                            self.rotated_grad.ptr(),
                            self.score_grad.ptr(),
                            self.anchor_grad.ptr(),
                            self.value_grad.ptr(),
                            dy,
                            trace.probabilities.ptr(),
                            trace.attention_input.ptr(),
                            h,
                            length,
                            total_heads as u32,
                            u32::from(!self.ssmax),
                            mask.counts.ptr(),
                        )?;
                    } else {
                        self.backward.query_backward::<$d>(
                            run,
                            self.rotated_grad.ptr(),
                            self.score_grad.ptr(),
                            self.anchor_grad.ptr(),
                            self.value_grad.ptr(),
                            dy,
                            trace.probabilities.ptr(),
                            trace.attention_input.ptr(),
                            h,
                            length,
                            total_heads as u32,
                            u32::from(!self.ssmax),
                        )?;
                    }
                    self.qk.key_backward::<$d>(
                        run,
                        self.rotated_grad.ptr(),
                        self.score_grad.ptr(),
                        self.anchor_grad.ptr(),
                        self.value_grad.ptr(),
                        trace.probabilities.ptr(),
                        score_input,
                        h,
                        length,
                        total_heads as u32,
                    )?;
                    if let Some(score_norm) = self
                        .score_norm
                        .as_ref()
                        .filter(|norm| norm.order.before_scale())
                    {
                        score_norm.rows.position_backward(
                            grid(heads),
                            scales.gradients,
                            score_norm.scale_gradient.ptr(),
                            h,
                            total_heads as u32,
                            h,
                        )?;
                    } else {
                        self.scaling.backward::<$d>(
                            Grid::new(h, ssmax::device::THREADS as u32),
                            scales.gradients,
                            self.rotated_grad.ptr(),
                            trace.rotated.ptr(),
                            scales.values,
                            row_width,
                            root_d,
                            (batch.rows * width) as u32,
                        )?;
                    }
                    if let Some((alpha_grad, reset)) = frequency_gradient {
                        self.rotary.frequency_backward(
                            Grid::new($d / 2, 32),
                            alpha_grad,
                            trace.rotated.ptr(),
                            self.rotated_grad.ptr(),
                            self.angles.ptr(),
                            $d / 2,
                            h,
                            length,
                            batch.rows as u32,
                            u32::from(reset),
                        )?;
                    }
                    let rotate_output = if projected {
                        self.normalized_grad.ptr()
                    } else {
                        dx
                    };
                    let normalized = if self.relative_forward.is_some() {
                        self.rotated_grad.ptr()
                    } else {
                        self.qk.rotate::<true>(
                            grid(count),
                            rotate_output,
                            self.rotated_grad.ptr(),
                            self.rope.ptr(),
                            $d,
                            h,
                            length,
                            count as u32,
                        )?;
                        rotate_output
                    };
                    if projected {
                        self.qk.norm_backward::<$d>(
                            norm,
                            dx,
                            trace.qkv.ptr(),
                            normalized,
                            h,
                            norm_parts,
                        )?;
                    }
                    if let Some(joint) = &self.joint_qk {
                        joint.joint_qk::<true>(
                            warps(total_heads),
                            dx,
                            trace.qkv.ptr(),
                            normalized,
                            h,
                            $d,
                            (2.0 * $d as f32).recip(),
                        )?;
                    }
                }
            };
        }
        match width {
            16 => compute!(16),
            32 => compute!(32),
            128 => compute!(128),
            _ => unreachable!("validated head width"),
        }
        Ok(())
    }
}
