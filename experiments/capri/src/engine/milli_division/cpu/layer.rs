//! One block of the attention-norm model on a sub-tile of 16 examples: the forward pass of
//! `Engine::activate` and `forward_staged`, and the reverse pass of `backward_from`, for one head of width 32, two
//! tokens, LeRoPE and SSMax. Lanes 0..16 hold the first token of each example and 16..32 its second, so the second
//! token's keys are lane `e` and lane `16 + e`.

use super::kernels::{Product, product, transpose};
use super::ops::{
    HALF, LANES, Lanes, NO_NORM, Norm, Plane, ZERO, axpy, exp, relu_rms, relu_rms_back, rms,
    rms_back, rms_back_scaled, scale,
};
use super::{Flags, ResidualGains, ScoreNormOrder};
use std::ops::Range;

/// The epsilon of the residual RMS norms, and that of the per-head Q, K and V norms.
const EPS: f32 = 1e-5;
const EPS_HEAD: f32 = 1.0 / 8_388_608.0;
/// `ln(2) / 32`: the SSMax gain of the second token, `ln(t + 1) / d`.
const GAIN: f32 = std::f32::consts::LN_2 / 32.0;

/// `sqrt(32)`, by which SSMax scales Q with its learned scale.
fn root_d() -> f32 {
    32f32.sqrt()
}

/// The weights of a block, each matrix as its output rows of 32 inputs.
pub(super) struct Weights<'a> {
    pub qkv: &'a [f32],
    pub output: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
    pub scale: f32,
}

/// Where a block's gradients add up, in the layout of `Weights`.
pub(super) struct Gradients<'a> {
    pub qkv: &'a mut [f32],
    pub output: &'a mut [f32],
    pub up: &'a mut [f32],
    pub down: &'a mut [f32],
    pub scale: &'a mut f32,
    pub alpha: &'a mut [f32; HALF],
}

/// The rotation of the second position, band by band: `theta = base e^alpha`, and its cosine and sine.
#[derive(Clone, Copy)]
pub(super) struct Rope {
    pub theta: [f32; HALF],
    pub cos: [f32; HALF],
    pub sin: [f32; HALF],
}

/// A run of Q, K and V parts that one input feeds, over some groups of 16 lanes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Run {
    pub parts: Range<usize>,
    pub normalized: bool,
    pub group: usize,
}

/// The runs of the packed QKV product: each part from the raw or the normalized input, as `flags` says. The query
/// of the first token is computed only where the joint Q/K norm reads it.
pub(super) fn runs(flags: &Flags) -> Vec<Run> {
    let mut runs: Vec<Run> = vec![];
    for group in 0..2 {
        let first = if group == 0 && !flags.joint { 1 } else { 0 };
        for part in first..3 {
            let normalized = flags.parts >> part & 1 != 0;
            match runs.last_mut() {
                Some(run)
                    if run.group == group
                        && run.normalized == normalized
                        && run.parts.end == part =>
                {
                    run.parts.end += 1
                }
                _ => runs.push(Run {
                    parts: part..part + 1,
                    normalized,
                    group,
                }),
            }
        }
    }
    runs
}

/// What every block of a pass shares: the mask's sites, the QKV runs, the rotation and the residual gains.
pub(super) struct Context<'a> {
    pub flags: &'a Flags,
    pub runs: &'a [Run],
    pub rope: &'a Rope,
    pub gains: ResidualGains,
}

/// What the forward pass leaves for the reverse pass, and the reverse pass's own planes.
pub(super) struct Scratch {
    n: Plane,
    n_norm: Norm,
    qkv: [Lanes; 96],
    att: [Lanes; 96],
    part_norm: [Norm; 3],
    joint: Norm,
    rq: Plane,
    rk: Plane,
    /// The second token's score query: rotated, and scaled by SSMax unless the score norm comes first.
    qs: [[f32; HALF]; 32],
    p: [[f32; HALF]; 2],
    score: [[f32; HALF]; 2],
    post_score_inv: [f32; HALF],
    score_inv: [f32; HALF],
    out: Plane,
    out_norm: Norm,
    ctx: Plane,
    write: Plane,
    write_norm: Norm,
    branch: Plane,
    scaled: Plane,
    scaled_norm: Norm,
    branch2: Plane,
    sum: Plane,
    sum_norm: Norm,
    mid: Plane,
    pre: Plane,
    act: Plane,
    act_norm: Norm,
    down: Plane,
    down_norm: Norm,
    dn: Plane,
    // The reverse pass.
    rows: Plane,
    t1: Plane,
    t2: Plane,
    t3: Plane,
    dsum: Plane,
    dn_input: Plane,
    datt: [Lanes; 96],
    dqkv: [Lanes; 96],
}

impl Scratch {
    pub fn new() -> Box<Self> {
        Box::new(Scratch {
            n: ZERO,
            n_norm: NO_NORM,
            qkv: [[0.0; LANES]; 96],
            att: [[0.0; LANES]; 96],
            part_norm: [NO_NORM; 3],
            joint: NO_NORM,
            rq: ZERO,
            rk: ZERO,
            qs: [[0.0; HALF]; 32],
            p: [[0.0; HALF]; 2],
            score: [[0.0; HALF]; 2],
            post_score_inv: [1.0; HALF],
            score_inv: [1.0; HALF],
            out: ZERO,
            out_norm: NO_NORM,
            ctx: ZERO,
            write: ZERO,
            write_norm: NO_NORM,
            branch: ZERO,
            scaled: ZERO,
            scaled_norm: NO_NORM,
            branch2: ZERO,
            sum: ZERO,
            sum_norm: NO_NORM,
            mid: ZERO,
            pre: ZERO,
            act: ZERO,
            act_norm: NO_NORM,
            down: ZERO,
            down_norm: NO_NORM,
            dn: ZERO,
            rows: ZERO,
            t1: ZERO,
            t2: ZERO,
            t3: ZERO,
            dsum: ZERO,
            dn_input: ZERO,
            datt: [[0.0; LANES]; 96],
            dqkv: [[0.0; LANES]; 96],
        })
    }
}

fn flat(x: &[Lanes]) -> &[f32] {
    x.as_flattened()
}

fn flat_mut(x: &mut [Lanes]) -> &mut [f32] {
    x.as_flattened_mut()
}

/// `out = w x` for a matrix `w` of `n` output rows of 32 inputs, on both groups of lanes.
fn forward_product(out: &mut [Lanes], w: &[f32], x: &[Lanes]) {
    let n = out.len();
    for g in 0..2 {
        let p = Product {
            count: 32,
            si: 1,
            sj: 32,
            xs: LANES,
            os: LANES,
            n,
        };
        product(
            &mut flat_mut(out)[HALF * g..],
            w,
            &flat(x)[HALF * g..],
            p,
            false,
        );
    }
}

/// `out (+)= w^T dy` for `w` of `dy.len()` output rows of 32 inputs, over the lanes of `groups`.
fn input_product(out: &mut Plane, w: &[f32], dy: &[Lanes], groups: Range<usize>, accumulate: bool) {
    for g in groups {
        let p = Product {
            count: dy.len(),
            si: 32,
            sj: 1,
            xs: LANES,
            os: LANES,
            n: 32,
        };
        product(
            &mut flat_mut(out)[HALF * g..],
            w,
            &flat(dy)[HALF * g..],
            p,
            accumulate,
        );
    }
}

/// `dw += dy x^T` over the lanes of `lanes`, a multiple of 16: `rows` holds the transpose of `x`.
fn weight_product(dw: &mut [f32], dy: &[Lanes], rows: &Plane, lanes: Range<usize>) {
    for g in 0..2 {
        let p = Product {
            count: lanes.len(),
            si: 1,
            sj: 32,
            xs: 32,
            os: 32,
            n: dy.len(),
        };
        let x = &flat(rows)[32 * lanes.start + HALF * g..];
        product(&mut dw[HALF * g..], &flat(dy)[lanes.start..], x, p, true);
    }
}

fn copy(out: &mut [Lanes], x: &[Lanes]) {
    out.copy_from_slice(x);
}

/// The second position's rotation of the 32 rows of `x` into `out`; the first position's angle is zero.
fn rotate(out: &mut Plane, x: &[Lanes], r: &Rope) {
    for (o, x) in out.iter_mut().zip(x) {
        o[..HALF].copy_from_slice(&x[..HALF]);
    }
    for b in 0..HALF {
        let (c, s) = (r.cos[b], r.sin[b]);
        for l in HALF..LANES {
            let (lo, hi) = (x[b][l], x[b + HALF][l]);
            out[b][l] = lo * c - hi * s;
            out[b + HALF][l] = hi * c + lo * s;
        }
    }
}

/// The forward pass of a block from `x`, keeping in `s` what the reverse pass reads, and the next residual state
/// in `next` where one is given.
pub(super) fn forward(
    c: &Context,
    w: &Weights,
    x: &Plane,
    s: &mut Scratch,
    next: Option<&mut Plane>,
) {
    let (f, r) = (c.flags, c.rope);
    if f.input_norm {
        s.n_norm = rms(&mut s.n, x, EPS);
    }
    for run in c.runs {
        let src = if run.normalized { &s.n } else { x };
        let rows = 32 * run.parts.start..32 * run.parts.end;
        let p = Product {
            count: 32,
            si: 1,
            sj: 32,
            xs: LANES,
            os: LANES,
            n: rows.len(),
        };
        let out = &mut flat_mut(&mut s.qkv[rows.clone()])[HALF * run.group..];
        product(
            out,
            &w.qkv[32 * rows.start..],
            &flat(src)[HALF * run.group..],
            p,
            false,
        );
    }
    attention_inputs(f, s);
    let [nq, nk, nv] = normalized(f);
    rotate(&mut s.rq, if nq { &s.att[..32] } else { &s.qkv[..32] }, r);
    rotate(
        &mut s.rk,
        if nk { &s.att[32..64] } else { &s.qkv[32..64] },
        r,
    );
    let query_scale = if f.score.is_some_and(ScoreNormOrder::before_scale) {
        1.0
    } else {
        w.scale * root_d()
    };
    for (q, rq) in s.qs.iter_mut().zip(&s.rq) {
        for e in 0..HALF {
            q[e] = rq[HALF + e] * query_scale;
        }
    }
    scores(f, w, s);
    for (o, v) in s
        .out
        .iter_mut()
        .zip(if nv { &s.att[64..] } else { &s.qkv[64..] })
    {
        for e in 0..HALF {
            o[e] = v[e];
            o[HALF + e] = v[e] + s.p[1][e] * (v[HALF + e] - v[e]);
        }
    }
    // A site whose norm is off passes on the plane before it, which the reverse pass reads in its place.
    if f.context {
        s.out_norm = rms(&mut s.ctx, &s.out, EPS);
    }
    let ctx = if f.context { &s.ctx } else { &s.out };
    forward_product(&mut s.write, w.output, ctx);
    if f.write {
        s.write_norm = rms(&mut s.branch, &s.write, EPS);
    }
    let branch = if f.write { &s.branch } else { &s.write };
    let mut residual = c.gains.attention;
    if f.scaled {
        scale(&mut s.scaled, branch, c.gains.attention);
        s.scaled_norm = rms(&mut s.branch2, &s.scaled, EPS);
        residual = 1.0;
    }
    let branch = if f.scaled { &s.branch2 } else { branch };
    let base = if f.skip { &s.n } else { x };
    axpy(&mut s.sum, residual, branch, base);
    if f.sum {
        s.sum_norm = rms(&mut s.mid, &s.sum, EPS);
    }
    let mid = if f.sum { &s.mid } else { &s.sum };
    forward_product(&mut s.pre, w.up, mid);
    s.act_norm = relu_rms(&mut s.act, &s.pre, EPS);
    forward_product(&mut s.down, w.down, &s.act);
    s.down_norm = rms(&mut s.dn, &s.down, EPS);
    if let Some(next) = next {
        axpy(next, c.gains.depth, &s.dn, mid);
    }
}

/// Whether Q, K and V are normalized after the product: a part that is not is read from the product itself.
fn normalized(f: &Flags) -> [bool; 3] {
    [f.joint || f.q, f.joint || f.k, f.v]
}

/// The projected Q, K and V norms that are on: each part on its own, or Q and K together.
fn attention_inputs(f: &Flags, s: &mut Scratch) {
    if f.joint {
        s.joint = rms(&mut s.att[..64], &s.qkv[..64], EPS_HEAD);
    }
    for (part, on) in [f.q, f.k, f.v].into_iter().enumerate() {
        let rows = 32 * part..32 * part + 32;
        if on {
            s.part_norm[part] = rms(&mut s.att[rows.clone()], &s.qkv[rows], EPS_HEAD);
        }
    }
}

/// The scores of the second token against both keys, their norm, and the softmax. The first token sees only its own
/// key, whose weight is one.
fn scores(f: &Flags, w: &Weights, s: &mut Scratch) {
    let (mut d0, mut d1) = ([0.0f32; HALF], [0.0f32; HALF]);
    for (q, k) in s.qs.iter().zip(&s.rk) {
        for e in 0..HALF {
            d0[e] = q[e].mul_add(k[e], d0[e]);
            d1[e] = q[e].mul_add(k[HALF + e], d1[e]);
        }
    }
    let (mut l0, mut l1) = (d0, d1);
    match f.score {
        None => {
            for e in 0..HALF {
                l0[e] = d0[e] * GAIN;
                l1[e] = d1[e] * GAIN;
            }
        }
        Some(order) => {
            let (gain, scale) = if order.before_scale() {
                (1.0 / root_d(), w.scale * GAIN * 32.0)
            } else {
                (GAIN, 1.0)
            };
            for e in 0..HALF {
                let (r0, r1) = (d0[e] * gain, d1[e] * gain);
                let sq = r1.mul_add(r1, r0 * r0) / 2.0 + 1e-5;
                let inv = 1.0 / sq.sqrt();
                s.score_inv[e] = inv;
                s.score[0][e] = r0 * inv;
                s.score[1][e] = r1 * inv;
                l0[e] = s.score[0][e] * scale;
                l1[e] = s.score[1][e] * scale;
                if order == ScoreNormOrder::Both {
                    let post_inv = (l1[e].mul_add(l1[e], l0[e] * l0[e]) * 0.5 + EPS)
                        .sqrt()
                        .recip();
                    s.post_score_inv[e] = post_inv;
                    l0[e] *= post_inv;
                    l1[e] *= post_inv;
                }
            }
        }
    }
    let (mut e0, mut e1) = ([0.0; HALF], [0.0; HALF]);
    for e in 0..HALF {
        let m = l0[e].max(l1[e]);
        e0[e] = l0[e] - m;
        e1[e] = l1[e] - m;
    }
    exp(&mut e0);
    exp(&mut e1);
    for e in 0..HALF {
        let total = e0[e] + e1[e];
        s.p[0][e] = e0[e] / total;
        s.p[1][e] = e1[e] / total;
    }
}

/// The reverse pass of a block from `x`, after its forward pass into `s`: `g` holds the gradient of the next
/// residual state and is left holding that of `x`; the weights' gradients add up in `dw`.
pub(super) fn backward(
    c: &Context,
    w: &Weights,
    x: &Plane,
    s: &mut Scratch,
    g: &mut Plane,
    dw: &mut Gradients,
) {
    let (f, r) = (c.flags, c.rope);
    // The FFN, from its normalized write. Each residual gain enters the RMS adjoint after it.
    rms_back_scaled(&mut s.t2, &s.down, &s.down_norm, g, c.gains.depth, false);
    transpose(flat_mut(&mut s.rows), flat(&s.act), 32);
    weight_product(dw.down, &s.t2, &s.rows, 0..LANES);
    input_product(&mut s.t3, w.down, &s.t2, 0..2, false);
    relu_rms_back(&mut s.t1, &s.pre, &s.act_norm, &s.t3);
    transpose(
        flat_mut(&mut s.rows),
        flat(if f.sum { &s.mid } else { &s.sum }),
        32,
    );
    weight_product(dw.up, &s.t1, &s.rows, 0..LANES);
    // `g` becomes the gradient of the midpoint: the residual's and the FFN input's.
    input_product(g, w.up, &s.t1, 0..2, true);
    if f.sum {
        rms_back(&mut s.dsum, &s.sum, &s.sum_norm, g, false);
    } else {
        copy(&mut s.dsum, g);
    }
    // The attention's write: `t2` takes the gradient of the output product.
    let gain = c.gains.attention;
    match (f.scaled, f.write) {
        (true, true) => {
            rms_back_scaled(&mut s.t3, &s.scaled, &s.scaled_norm, &s.dsum, gain, false);
            rms_back(&mut s.t2, &s.write, &s.write_norm, &s.t3, false);
        }
        (true, false) => {
            rms_back_scaled(&mut s.t2, &s.scaled, &s.scaled_norm, &s.dsum, gain, false)
        }
        (false, true) => rms_back_scaled(&mut s.t2, &s.write, &s.write_norm, &s.dsum, gain, false),
        (false, false) => scale(&mut s.t2, &s.dsum, gain),
    }
    transpose(
        flat_mut(&mut s.rows),
        flat(if f.context { &s.ctx } else { &s.out }),
        32,
    );
    weight_product(dw.output, &s.t2, &s.rows, 0..LANES);
    if f.context {
        input_product(&mut s.t3, w.output, &s.t2, 0..2, false);
        rms_back(&mut s.t1, &s.out, &s.out_norm, &s.t3, false);
    } else {
        input_product(&mut s.t1, w.output, &s.t2, 0..2, false);
    }
    attention_back(f, w, r, s, dw);
    // The packed QKV product, and its inputs.
    let (raw, normalized) = if f.skip {
        (&ZERO, &s.dsum)
    } else {
        (&s.dsum, &ZERO)
    };
    copy(g, raw);
    copy(&mut s.dn_input, normalized);
    let mut transposed = None;
    for run in c.runs {
        if transposed != Some(run.normalized) {
            let src = if run.normalized { &s.n } else { x };
            transpose(flat_mut(&mut s.rows), flat(src), 32);
            transposed = Some(run.normalized);
        }
        let rows = 32 * run.parts.start..32 * run.parts.end;
        let lanes = HALF * run.group..HALF * run.group + HALF;
        weight_product(
            &mut dw.qkv[32 * rows.start..],
            &s.dqkv[rows.clone()],
            &s.rows,
            lanes,
        );
        let out = if run.normalized {
            &mut s.dn_input
        } else {
            &mut *g
        };
        input_product(
            out,
            &w.qkv[32 * rows.start..],
            &s.dqkv[rows],
            run.group..run.group + 1,
            true,
        );
    }
    if f.input_norm {
        rms_back(g, x, &s.n_norm, &s.dn_input, true);
    }
}

/// The reverse pass of the attention, from the gradient of its output in `s.t1` to that of the packed QKV product
/// in `s.dqkv`, adding the gradients of the block's SSMax scale and of the shared frequencies.
fn attention_back(f: &Flags, w: &Weights, r: &Rope, s: &mut Scratch, dw: &mut Gradients) {
    // A part that is not normalized takes its gradient in the product's.
    let normed = normalized(f);
    let dy = &s.t1;
    let v = if f.v { &s.att[64..] } else { &s.qkv[64..] };
    let dv = if f.v {
        &mut s.datt[64..]
    } else {
        &mut s.dqkv[64..]
    };
    let (p0, p1) = (s.p[0], s.p[1]);
    let mut s1 = [0.0f32; HALF];
    for ((dv, dy), v) in dv.iter_mut().zip(dy).zip(v) {
        for e in 0..HALF {
            dv[e] = dy[e] + p0[e] * dy[HALF + e];
            dv[HALF + e] = p1[e] * dy[HALF + e];
            s1[e] = dy[HALF + e].mul_add(v[HALF + e] - v[e], s1[e]);
        }
    }
    // The softmax's adjoint, then the score norm's.
    let (mut ds0, mut ds1) = ([0.0f32; HALF], [0.0f32; HALF]);
    let mut projection_total = 0.0f32;
    for e in 0..HALF {
        let total = p1[e] * s1[e];
        let g0 = p0[e] * (0.0 - total);
        let g1 = p1[e] * (s1[e] - total);
        match f.score {
            None => {
                ds0[e] = g0 * GAIN;
                ds1[e] = g1 * GAIN;
            }
            Some(order) => {
                let before = order.before_scale();
                let (n0, n1) = (s.score[0][e], s.score[1][e]);
                let factor = GAIN * 32.0;
                let (g0, g1) = if order == ScoreNormOrder::Both {
                    let inv = s.post_score_inv[e];
                    let scale = w.scale * factor;
                    let (z0, z1) = (n0 * scale * inv, n1 * scale * inv);
                    let mean = g0.mul_add(z0, g1 * z1) * 0.5;
                    ((g0 - z0 * mean) * inv, (g1 - z1 * mean) * inv)
                } else {
                    (g0, g1)
                };
                let projection = g0.mul_add(n0, g1 * n1);
                let gain = if before {
                    w.scale * factor / root_d()
                } else {
                    GAIN
                };
                let mean = projection / 2.0;
                ds0[e] = (g0 - mean * n0) * s.score_inv[e] * gain;
                ds1[e] = (g1 - mean * n1) * s.score_inv[e] * gain;
                if before {
                    projection_total += projection * factor;
                }
            }
        }
    }
    // The score query's and the keys' gradients, in the rotated frame; `t2` holds Q's, `t3` K's.
    let before = f.score.is_some_and(ScoreNormOrder::before_scale);
    let query_scale = if before { 1.0 } else { w.scale * root_d() };
    // Sums over the features go lane by lane, which the compiler vectorizes, and over the lanes at the end.
    let mut scale_gradient = [0.0f32; HALF];
    for (((dq, dk), (q, k)), rq) in
        s.t2.iter_mut()
            .zip(s.t3.iter_mut())
            .zip(s.qs.iter().zip(&s.rk))
            .zip(&s.rq)
    {
        for e in 0..HALF {
            let g = ds0[e] * k[e] + ds1[e] * k[HALF + e];
            scale_gradient[e] = g.mul_add(rq[HALF + e], scale_gradient[e]);
            dq[e] = 0.0;
            dq[HALF + e] = g * query_scale;
            dk[e] = ds0[e] * q[e];
            dk[HALF + e] = ds1[e] * q[e];
        }
    }
    let scale_gradient: f32 = scale_gradient.iter().sum();
    *dw.scale += if before {
        projection_total
    } else {
        scale_gradient * root_d()
    };
    // The shared frequencies, then the rotation's adjoint.
    for b in 0..HALF {
        let mut sum = [0.0f32; HALF];
        for (d, rot) in [(&s.t2, &s.rq), (&s.t3, &s.rk)] {
            for (e, l) in (HALF..LANES).enumerate() {
                sum[e] += rot[b][l] * d[b + HALF][l] - rot[b + HALF][l] * d[b][l];
            }
        }
        let sum: f32 = sum.iter().sum();
        dw.alpha[b] = sum.mul_add(r.theta[b], dw.alpha[b]);
    }
    for (part, d) in [(0, &s.t2), (1, &s.t3)] {
        let rows = 32 * part..32 * part + 32;
        let out = if normed[part] {
            &mut s.datt[rows]
        } else {
            &mut s.dqkv[rows]
        };
        for (o, d) in out.iter_mut().zip(d.iter()) {
            o[..HALF].copy_from_slice(&d[..HALF]);
        }
        for b in 0..HALF {
            let (c, sn) = (r.cos[b], r.sin[b]);
            for l in HALF..LANES {
                let (lo, hi) = (d[b][l], d[b + HALF][l]);
                out[b][l] = lo * c + hi * sn;
                out[b + HALF][l] = hi * c - lo * sn;
            }
        }
    }
    // The projected norms' adjoints.
    if f.joint {
        rms_back(
            &mut s.dqkv[..64],
            &s.qkv[..64],
            &s.joint,
            &s.datt[..64],
            false,
        );
    }
    for (part, on) in [f.q, f.k, f.v].into_iter().enumerate() {
        let rows = 32 * part..32 * part + 32;
        if on {
            rms_back(
                &mut s.dqkv[rows.clone()],
                &s.qkv[rows.clone()],
                &s.part_norm[part],
                &s.datt[rows],
                false,
            );
        }
    }
}
