//! A token-local Inkling-style message gate on Capri's shared residual stream.
use super::{Batch, Cuda, Engine, F, Grid, P, Result, Shape, grid};

pub(super) fn rank(width: usize) -> usize {
    (width / 16).max(1)
}

#[derive(Clone, Copy)]
pub(super) struct GateWeights {
    pub down: usize,
    pub up: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Message {
    pub input: P,
    pub previous: P,
    pub weights: GateWeights,
}

pub(super) struct Replay {
    kernels: device::Kernels,
    message: F,
    normalized_input: F,
    normalized_message: F,
    features: F,
    bottleneck: F,
    logits: F,
    output: F,
    input_grad: F,
    message_grad: F,
    feature_grad: F,
    bottleneck_grad: F,
    logit_grad: F,
}

impl Replay {
    pub fn new(cuda: &Cuda, shape: Shape) -> Result<Self> {
        let plane = shape.rows() * shape.width;
        let reduced = shape.rows() * rank(shape.width);
        Ok(Self {
            kernels: device::Kernels::load(cuda)?,
            message: cuda.alloc(plane)?,
            normalized_input: cuda.alloc(plane)?,
            normalized_message: cuda.alloc(plane)?,
            features: cuda.alloc(2 * plane)?,
            bottleneck: cuda.alloc(reduced)?,
            logits: cuda.alloc(2 * plane)?,
            output: cuda.alloc(plane)?,
            input_grad: cuda.alloc(plane)?,
            message_grad: cuda.alloc(plane)?,
            feature_grad: cuda.alloc(2 * plane)?,
            bottleneck_grad: cuda.alloc(reduced)?,
            logit_grad: cuda.alloc(2 * plane)?,
        })
    }

    pub fn forward(&self, engine: &Engine, m: Message, batch: Batch) -> Result<P> {
        let rows = batch.rows;
        let w = engine.config.width;
        let r = rank(w);
        let warp = Grid::new(rows as u32, 32);
        let count = (rows * w) as u32;
        let width = w as u32;
        let inverse = (w as f32).recip();
        let normalize = |out, input| {
            // SAFETY: each pointer covers all rows of width w.
            unsafe {
                engine
                    .norm
                    .rms::<false, false>(warp, out, input, input, width, inverse)
            }
        };
        normalize(self.message.ptr(), m.previous)?;
        normalize(self.normalized_message.ptr(), self.message.ptr())?;
        normalize(self.normalized_input.ptr(), m.input)?;
        unsafe {
            self.kernels.pack::<false>(
                grid(rows * w),
                self.features.ptr(),
                self.normalized_input.ptr(),
                self.normalized_message.ptr(),
                width,
                count,
            )?;
        }
        engine.mm(
            self.bottleneck.ptr(),
            self.features.ptr(),
            engine.parameters.value(m.weights.down),
            (rows, 2 * w, r),
        )?;
        engine.mm(
            self.logits.ptr(),
            self.bottleneck.ptr(),
            engine.parameters.value(m.weights.up),
            (rows, r, 2 * w),
        )?;
        unsafe {
            self.kernels.mix::<false>(
                grid(rows * w),
                self.output.ptr(),
                self.message_grad.ptr(),
                self.logit_grad.ptr(),
                m.input,
                self.message.ptr(),
                self.logits.ptr(),
                self.output.ptr(),
                width,
                count,
            )?;
        }
        Ok(self.output.ptr())
    }

    pub fn backward(
        &self,
        engine: &Engine,
        m: Message,
        dy: P,
        batch: Batch,
        accumulate: bool,
    ) -> Result<(P, P)> {
        let rows = batch.rows;
        let w = engine.config.width;
        let r = rank(w);
        let warp = Grid::new(rows as u32, 32);
        let elements = grid(rows * w);
        let width = w as u32;
        let count = (rows * w) as u32;
        let inverse = (w as f32).recip();
        let scratch = engine.work.branch.ptr();
        let nx = self.normalized_input.ptr();
        let nm = self.normalized_message.ptr();
        let dx = self.input_grad.ptr();
        let dm = self.message_grad.ptr();
        // SAFETY: this reverses the gate last prepared for this application.
        unsafe {
            self.kernels.mix::<true>(
                elements,
                dx,
                dm,
                self.logit_grad.ptr(),
                m.input,
                self.message.ptr(),
                self.logits.ptr(),
                dy,
                width,
                count,
            )?;
        }
        engine.linear_backward(
            self.bottleneck_grad.ptr(),
            self.logit_grad.ptr(),
            self.bottleneck.ptr(),
            (m.weights.up, accumulate),
            (rows, r, 2 * w),
        )?;
        engine.linear_backward(
            self.feature_grad.ptr(),
            self.bottleneck_grad.ptr(),
            self.features.ptr(),
            (m.weights.down, accumulate),
            (rows, 2 * w, r),
        )?;
        unsafe {
            self.kernels
                .pack::<true>(elements, self.feature_grad.ptr(), nx, nm, width, count)?;
            engine
                .norm
                .rms::<true, false>(warp, scratch, m.input, nx, width, inverse)?;
            engine.ops.add(elements, dx, dx, scratch, count)?;
            engine.norm.rms::<true, false>(
                warp,
                scratch,
                self.message.ptr(),
                nm,
                width,
                inverse,
            )?;
            engine.ops.add(elements, dm, dm, scratch, count)?;
            engine
                .norm
                .rms::<true, false>(warp, nm, m.previous, dm, width, inverse)?;
        }
        Ok((dx, nm))
    }
}

#[kernite_macros::kernels]
mod device {
    fn load(value: f32, base: u64, i: u32) {
        let address: u64;
        mad.wide.u32(address, i, 4, base);
        ld.global.f32(value, [address]);
    }

    fn store(base: u64, i: u32, value: f32) {
        let address: u64;
        mad.wide.u32(address, i, 4, base);
        st.global.f32([address], value);
    }

    fn index(i: u32) {
        let (block, lane, threads): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(threads, ntid.x);
        mad.lo.u32(i, block, threads, lane);
    }

    fn pair_at(at: u32, i: u32, width: u32) {
        let row: u32;
        div.u32(row, i, width);
        mad.lo.u32(at, row, width, i);
    }

    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn pack<const BACK: bool>(
        pair: *mut f32,
        left: *mut f32,
        right: *mut f32,
        width: u32,
        count: u32,
    ) {
        let (i, at, next): (u32, u32, u32);
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        pair_at(at, i, width);
        add.u32(next, at, width);
        let (a, b): (f32, f32);
        if BACK {
            load(a, pair, at);
            load(b, pair, next);
            store(left, i, a);
            store(right, i, b);
        } else {
            load(a, left, i);
            load(b, right, i);
            store(pair, at, a);
            store(pair, next, b);
        }
    }

    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn mix<const BACK: bool>(
        out: *mut f32,
        dm: *mut f32,
        dlogits: *mut f32,
        input: *const f32,
        message: *const f32,
        logits: *const f32,
        dy: *const f32,
        width: u32,
        count: u32,
    ) {
        let (i, at, next): (u32, u32, u32);
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        pair_at(at, i, width);
        add.u32(next, at, width);
        let (x, m, forget, admit, keep, value): (f32, f32, f32, f32, f32, f32);
        load(x, input, i);
        load(m, message, i);
        load(forget, logits, at);
        load(admit, logits, next);
        tanh.approx.f32(forget, forget);
        tanh.approx.f32(admit, admit);
        sub.rn.f32(keep, 1.0, forget);
        if BACK {
            let (g, slope, neg): (f32, f32, f32);
            load(g, dy, i);
            mul.rn.f32(value, keep, g);
            store(out, i, value);
            mul.rn.f32(value, admit, g);
            store(dm, i, value);
            neg.f32(neg, forget);
            fma.rn.f32(slope, neg, forget, 1.0);
            mul.rn.f32(value, x, g);
            mul.rn.f32(value, value, slope);
            neg.f32(value, value);
            store(dlogits, at, value);
            neg.f32(neg, admit);
            fma.rn.f32(slope, neg, admit, 1.0);
            mul.rn.f32(value, m, g);
            mul.rn.f32(value, value, slope);
            store(dlogits, next, value);
        } else {
            mul.rn.f32(value, x, keep);
            fma.rn.f32(value, admit, m, value);
            store(out, i, value);
        }
    }
}
